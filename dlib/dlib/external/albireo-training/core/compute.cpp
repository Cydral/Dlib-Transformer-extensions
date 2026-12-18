// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "compute.h"
#include "token_corpus.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <sstream>
#include <utility>

#include <dlib/cuda/cuda_errors.h>
#include <dlib/data_io/distillation_traces.h>
#include <dlib/general_hash/murmur_hash3.h>
#include <dlib/tokenizer/bpe_tokenizer.h>

#include "adapters.h"

#include "dialogue.h"
#include "schema.h"

namespace albireo
{
namespace training
{
    namespace
    {
        // Bounds of what a request may announce; the tokenizer has max_session_tokenizer_bytes of schema.h.
        const long long max_text_bytes = 256ll << 20;
        // The path of the container of a session of adapters, which the service names.
        const long long max_container_path_bytes = 4096;
        const long long max_parameters = 1ll << 30;
        const long long max_steps = 1000000;
        const long long max_identifier = 1ll << 53;
        const size_t max_blocks = 100000;

        // A failure of the worker that a later attempt may not meet, or one it would meet again.
        class failure : public worker_failure
        {
        public:
            failure(const std::string& what, bool transient) : worker_failure(what), transient_(transient) {}
            bool transient() const override { return transient_; }

        private:
            bool transient_;
        };

        std::string joined(const std::vector<frame_view>& data)
        {
            size_t n = 0;
            for (const frame_view& d : data)
                n += d.size;
            std::string out;
            out.reserve(n);
            for (const frame_view& d : data)
                out.append(d.data, d.size);
            return out;
        }

        // The floats of data frames, which must hold exactly count of them.
        bool read_floats(const std::vector<frame_view>& data, long long count, std::vector<float>& out)
        {
            size_t n = 0;
            for (const frame_view& d : data)
                n += d.size;
            if (n != static_cast<size_t>(count) * sizeof(float))
                return false;
            out.resize(static_cast<size_t>(count));
            char* at = reinterpret_cast<char*>(out.data());
            for (const frame_view& d : data)
            {
                if (d.size != 0)
                    std::memcpy(at, d.data, d.size);
                at += d.size;
            }
            return true;
        }

        // The data frames of an answer of the service end, read where the worker hands them over.
        std::vector<frame_view> views_of(const std::vector<std::string>& data)
        {
            std::vector<frame_view> out(data.size());
            for (size_t k = 0; k < data.size(); ++k)
            {
                out[k].data = data[k].data();
                out[k].size = data[k].size();
            }
            return out;
        }

        /*
            The words of an exception, in printable ASCII of 400 characters at most: those of the worker for an
            answer "failed", and those of the worker, a process the service does not trust, as they reach the journal
            and the window (0.12.0).
        */
        std::string printable(const std::string& text)
        {
            std::string out;
            for (char c : text)
            {
                if (out.size() >= 400)
                    break;
                out += (c >= 0x20 && c < 0x7f) ? c : '?';
            }
            return out.empty() ? "failure" : out;
        }
    }

    size_t frames_for(size_t n)
    {
        return (n + data_frame_bytes - 1) / data_frame_bytes;
    }

    std::vector<std::string> split_data(const char* data, size_t n)
    {
        std::vector<std::string> out;
        out.reserve(frames_for(n));
        for (size_t at = 0; at < n; at += data_frame_bytes)
            out.emplace_back(data + at, std::min(data_frame_bytes, n - at));
        return out;
    }

// ----------------------------------------------------------------------------------------

    worker_client::worker_client(sender send, sender try_send) : send_(std::move(send)), try_send_(std::move(try_send))
    {
    }

    bool worker_client::deliver(const json& answer, std::vector<std::string> data)
    {
        std::lock_guard<std::mutex> lock(m_);
        if (waiting_ == 0 || answered_ || answer["id"].as_int() != waiting_)
            return false;
        answer_ = answer;
        answer_data_ = std::move(data);
        answered_ = true;
        cv_.notify_all();
        return true;
    }

    void worker_client::abandon(const std::string& why)
    {
        long long id = 0;
        {
            std::lock_guard<std::mutex> lock(m_);
            abandoned_ = why.empty() ? std::string("abandoned") : why;
            last_abandon_ = abandoned_;
            // A request waiting now fails even if reset() comes before it wakes up.
            ++abandons_;
            id = answered_ ? 0 : waiting_;
            cv_.notify_all();
        }
        // A worker still running stops the request at its next step: no one waits for its answer.
        if (id != 0)
        {
            json m = json::object();
            m["type"] = "cancel";
            m["id"] = id;
            send_(std::vector<std::string>(1, m.dump()));
        }
    }

    void worker_client::reset()
    {
        std::lock_guard<std::mutex> lock(m_);
        abandoned_.clear();
    }

    void worker_client::cancel()
    {
        long long id = 0;
        {
            std::lock_guard<std::mutex> lock(m_);
            id = answered_ ? 0 : waiting_;
        }
        if (id == 0)
            return;
        json m = json::object();
        m["type"] = "cancel";
        m["id"] = id;
        const std::vector<std::string> frames(1, m.dump());
        if (!try_send_)
        {
            send_(frames);
            return;
        }
        /*
            A pipe another writer holds is the request of this client being written, or a control of the service: the
            cancellation waits for the end of that writing, and the thread of the request sends it, once its frames
            are written or from its wait for the answer (0.10.0).
        */
        if (try_send_(frames))
            return;
        std::lock_guard<std::mutex> lock(m_);
        if (!answered_ && waiting_ == id)
        {
            pending_cancel_ = id;
            cv_.notify_all();
        }
    }

    void worker_client::release(const std::string& why)
    {
        long long id = 0;
        {
            std::lock_guard<std::mutex> lock(m_);
            id = answered_ ? 0 : waiting_;
            if (id == 0)
                return;
            last_abandon_ = why.empty() ? std::string("released") : why;
            // The request waiting now fails; the next one waits for its own answer (abandoned_ unchanged).
            ++abandons_;
            cv_.notify_all();
        }
        json m = json::object();
        m["type"] = "cancel";
        m["id"] = id;
        send_(std::vector<std::string>(1, m.dump()));
    }

    long long worker_client::answer_frames(size_t frame_bytes)
    {
        std::lock_guard<std::mutex> lock(m_);
        return answer_bytes_ <= 0 ? 0 : (answer_bytes_ + static_cast<long long>(frame_bytes) - 1) /
            static_cast<long long>(frame_bytes);
    }

    json worker_client::request(json head, const std::vector<std::string>& data, std::vector<std::string>* answer_data,
        long long max_answer_bytes)
    {
        std::unique_lock<std::mutex> lock(m_);
        if (!abandoned_.empty())
            throw failure(abandoned_, true);
        if (waiting_ != 0)
            throw std::logic_error("worker_client: a request is in progress");
        const long long id = next_id_++;
        head["id"] = id;
        answer_bytes_ = max_answer_bytes;
        if (!data.empty())
            head["frames"] = static_cast<long long>(data.size());
        waiting_ = id;
        answered_ = false;
        const unsigned long abandons = abandons_;
        answer_ = json();
        answer_data_.clear();
        lock.unlock();
        std::vector<std::string> frames;
        frames.reserve(1 + data.size());
        frames.push_back(head.dump());
        frames.insert(frames.end(), data.begin(), data.end());
        const bool sent = send_(frames);
        frames.clear();
        lock.lock();
        if (!sent)
        {
            waiting_ = 0;
            pending_cancel_ = 0;
            throw failure("the pipe of the worker is closed", true);
        }
        // A cancellation that found the pipe taken (cancel()) leaves from this thread, which may wait for the pipe.
        const auto cancel_pending = [&] {
            if (pending_cancel_ != id)
                return;
            pending_cancel_ = 0;
            json m = json::object();
            m["type"] = "cancel";
            m["id"] = id;
            lock.unlock();
            send_(std::vector<std::string>(1, m.dump()));
            lock.lock();
        };
        // One asked while the frames were written leaves now, one asked during the wait for the answer at once.
        cancel_pending();
        while (!answered_ && abandons_ == abandons)
        {
            cv_.wait(lock, [this, abandons, id] {
                return answered_ || abandons_ != abandons || pending_cancel_ == id;
            });
            cancel_pending();
        }
        pending_cancel_ = 0;
        waiting_ = 0;
        if (!answered_)
            throw failure(last_abandon_, true);
        json answer = std::move(answer_);
        if (answer["type"].as_string() != "done")
        {
            // A request cancelled, or one the worker cannot serve before it receives the session again
            // (a worker started anew), may succeed later; the others would fail again.
            const std::string why = answer["error"].as_string();
            const bool again = why == "cancelled" || answer["retry"].as_bool();
            // A worker taken over can neither write what it likes into the journal nor fill the state the window
            // reads (printable(), 0.12.0).
            throw failure("the worker failed: " + printable(why), again);
        }
        if (answer_data)
            *answer_data = std::move(answer_data_);
        answer_data_.clear();
        return answer;
    }

    void send_tokenizer(worker_client& client, const std::string& kind, const std::string& serialized, bool examples,
        long long max_tokens)
    {
        json head = json::object();
        head["type"] = "tokenizer";
        head["kind"] = kind;
        // The dialogues of the session as examples (D30), which a container takes always.
        if (examples)
            head["examples"] = true;
        // The tokens the worker keeps at most (0.15.0).
        if (max_tokens > 0)
            head["max_tokens"] = max_tokens;
        // A tokenizer of the session, or the path of the container of a session of adapters.
        if (kind == "bpe" || kind == "model")
        {
            head["bytes"] = static_cast<long long>(serialized.size());
            client.request(head, split_data(serialized.data(), serialized.size()));
        }
        else
        {
            client.request(head);
        }
    }

    namespace
    {
        /*
            The chunks of an answer its teacher scored (0.17.0): scores as the dialogue carries them, ends the byte
            at which each token of the session that writes the answer ends, and offset the place of the first of
            those tokens in the text being added. None when the scores, or the tokens, do not write the answer back.
            The chunks end where words end (dlib::align_token_chunks()), and their log probabilities are the sums of
            those of the tokens of the teacher in each.
        */
        /*
            Whether the scores of an answer are worth aligning, read before any array the alignment builds is: an
            answer of 1 MiB at most, far beyond the bound of the tokens a teacher writes, whose scores decode and
            write its bytes (0.17.0).
        */
        const size_t max_scored_answer = 1u << 20;

        bool fitting_scores(const std::string& answer, const std::string& scores)
        {
            if (scores.empty() || answer.size() > max_scored_answer)
                return false;
            std::vector<int> bytes;
            std::vector<float> log_probs;
            if (!decode_teacher_scores(scores, bytes, log_probs))
                return false;
            size_t sum = 0;
            for (int b : bytes)
            {
                sum += static_cast<size_t>(b);
                if (sum > answer.size())
                    return false;
            }
            return sum == answer.size();
        }

        std::vector<text_chunk> answer_chunks(const std::string& answer, const std::string& scores,
            const std::vector<long>& ends, size_t offset)
        {
            std::vector<text_chunk> out;
            std::vector<int> bytes;
            std::vector<float> log_probs;
            if (scores.empty() || !decode_teacher_scores(scores, bytes, log_probs))
                return out;
            std::vector<long> teacher_ends;
            teacher_ends.reserve(bytes.size());
            // Summed in 64 bits, a long holding 32 on Windows, and given up once beyond the answer.
            const long long size = static_cast<long long>(answer.size());
            long long at = 0;
            for (int b : bytes)
            {
                at += b;
                if (at > size)
                    return out;
                teacher_ends.push_back(static_cast<long>(at));
            }
            if (at != size || ends.empty() || ends.back() != size)
                return out;
            std::vector<dlib::token_chunk> chunks;
            try
            {
                chunks = dlib::align_token_chunks(answer, teacher_ends, ends);
            }
            catch (const dlib::error&)
            {
                return out;
            }
            for (const dlib::token_chunk& c : chunks)
            {
                double sum = 0;
                for (long k = c.teacher_begin; k < c.teacher_end; ++k)
                    sum += log_probs[static_cast<size_t>(k)];
                if (static_cast<size_t>(c.student_end - c.student_begin) > max_chunk_tokens || !(sum > -1e30))
                    continue;
                text_chunk t;
                t.begin = offset + static_cast<size_t>(c.student_begin);
                t.end = offset + static_cast<size_t>(c.student_end);
                t.log_prob = static_cast<float>(sum);
                out.push_back(t);
            }
            return out;
        }

        // The byte at which each token of the session ends in the text they write, the first one starting at 0.
        std::vector<long> token_ends(const dlib::bpe_tokenizer& bpe, const std::vector<int>& tokens)
        {
            std::vector<long> ends;
            ends.reserve(tokens.size());
            long at = 0;
            for (int t : tokens)
            {
                at += static_cast<long>(bpe.decode(t, true).size());
                ends.push_back(at);
            }
            return ends;
        }
    }

    long long send_text(worker_client& client, const std::string& text, bool* full, long long* chunks)
    {
        json head = json::object();
        head["type"] = "text";
        head["bytes"] = static_cast<long long>(text.size());
        const json answer = client.request(head, split_data(text.data(), text.size()));
        try
        {
            strict_object a(answer, "answer");
            a.choice("type", {"done"});
            a.integer("id", 1, max_identifier);
            const long long tokens = a.integer("tokens", 0, std::numeric_limits<long long>::max());
            const bool kept_no_more = a.has("full") && a.boolean("full");
            const long long held = a.has("chunks") ? a.integer("chunks", 0, std::numeric_limits<long long>::max()) : 0;
            a.done();
            if (full)
                *full = kept_no_more;
            if (chunks)
                *chunks = held;
            return tokens;
        }
        catch (const schema_error& e)
        {
            throw failure("the worker answered out of the protocol: " + printable(e.what()), false);
        }
    }

// ----------------------------------------------------------------------------------------

    remote_trainable::remote_trainable(worker_client& client, const std::string& architecture_id,
        const training_options& options)
        : remote_trainable(client, architecture_id, nullptr, options)
    {
    }

    remote_trainable::remote_trainable(worker_client& client, const adapter_settings& adapters,
        const training_options& options)
        : remote_trainable(client, std::string(), &adapters, options)
    {
    }

    remote_trainable::remote_trainable(worker_client& client, const std::string& architecture_id,
        const adapter_settings* adapters, const training_options& options)
        : client_(client)
    {
        std::random_device device;
        seed_ = (static_cast<dlib::uint64>(device()) << 32) ^ device();
        json head = json::object();
        head["type"] = "load";
        if (adapters != nullptr)
        {
            json plan = json::object();
            plan["method"] = adapters->method;
            plan["rank"] = static_cast<long long>(adapters->rank);
            plan["alpha"] = adapters->alpha;
            plan["feed_forward"] = adapters->feed_forward;
            plan["max_width"] = static_cast<long long>(adapters->max_width);
            head["adapters"] = plan;
        }
        else
        {
            head["architecture"] = architecture_id;
        }
        head["batch"] = static_cast<long long>(options.batch);
        head["learning_rate"] = options.learning_rate;
        head["weight_decay"] = options.weight_decay;
        head["window"] = static_cast<long long>(options.window);
        head["held_out"] = options.held_out;
        head["max_evaluation_windows"] = static_cast<long long>(options.max_evaluation_windows);
        head["seed"] = static_cast<long long>(options.seed);
        const json answer = client_.request(head);
        try
        {
            strict_object a(answer, "answer");
            a.choice("type", {"done"});
            a.integer("id", 1, max_identifier);
            const json& blocks = a.array("blocks", max_blocks);
            tokens_per_step_ = a.number("tokens_per_step", 0, 1e12);
            a.done();
            long long total = 0;
            for (const json& b : blocks.elements())
            {
                if (b.elements().size() != 2 || !b[0].is_number() || !b[1].is_number())
                    throw schema_error("answer.blocks: a block that is not [rows, columns]");
                const long long rows = b[0].as_int(), cols = b[1].as_int();
                if (rows < 1 || cols < 1 || rows > max_parameters || cols > max_parameters ||
                    static_cast<double>(rows) != b[0].as_double() || static_cast<double>(cols) != b[1].as_double())
                    throw schema_error("answer.blocks: a shape out of bounds");
                total += rows * cols;
                if (total > max_parameters)
                    throw schema_error("answer.blocks: too many parameters");
                layout_.add_block(rows, cols);
            }
        }
        catch (const schema_error& e)
        {
            throw failure("the worker answered out of the protocol: " + printable(e.what()), false);
        }
    }

    std::vector<float> remote_trainable::read_vector(const json& answer, std::vector<std::string>& data) const
    {
        const long long count = answer["count"].as_int(-1);
        std::vector<float> v;
        if (count != static_cast<long long>(layout_.size()) || !read_floats(views_of(data), count, v))
            throw failure("the worker answered parameters of another size", false);
        data.clear();
        return v;
    }

    namespace
    {
        // 128 bits of murmur hash over the bytes, in slices that an int length addresses, each one
        // seeded with the digest of the bytes before it, the first with a seed drawn by the object.
        std::pair<dlib::uint64, dlib::uint64> held_digest(const std::vector<float>& v, dlib::uint64 seed)
        {
            const size_t slice = size_t(1) << 26;
            const char* p = reinterpret_cast<const char*>(v.data());
            const size_t n = v.size() * sizeof(float);
            std::pair<dlib::uint64, dlib::uint64> h(seed ^ static_cast<dlib::uint64>(v.size()), 0);
            for (size_t at = 0; at < n; at += slice)
            {
                const auto s = dlib::murmur_hash3_128bit(p + at, static_cast<int>(std::min(slice, n - at)), h.first);
                h = dlib::murmur_hash3_128bit_3(s.first, s.second, h.second);
            }
            return h;
        }
    }

    void remote_trainable::get_parameters(std::vector<float>& out)
    {
        json head = json::object();
        head["type"] = "get";
        std::vector<std::string> data;
        // After a failure, what the worker holds is unknown: a worker started anew holds nothing.
        known_ = false;
        const json answer = client_.request(head, std::vector<std::string>(), &data,
            static_cast<long long>(layout_.size() * sizeof(float)));
        out = read_vector(answer, data);
        held_ = held_digest(out, seed_);
        known_ = true;
    }

    void remote_trainable::set_parameters(const std::vector<float>& in)
    {
        if (in.size() != layout_.size())
            throw std::invalid_argument("remote_trainable: parameters of another size than the layout");
        const std::pair<dlib::uint64, dlib::uint64> digest = held_digest(in, seed_);
        if (known_ && held_ == digest)
            return;
        known_ = false;
        json head = json::object();
        head["type"] = "set";
        head["count"] = static_cast<long long>(in.size());
        client_.request(head, split_data(reinterpret_cast<const char*>(in.data()), in.size() * sizeof(float)));
        held_ = digest;
        known_ = true;
    }

    double remote_trainable::train_step(std::vector<float>* squares)
    {
        return train_steps(1, 1, squares);
    }

    void remote_trainable::select_blocks(const std::vector<bool>& trained)
    {
        if (!trained.empty() && trained.size() != layout_.num_blocks())
            throw std::invalid_argument("remote_trainable: a selection of another number of blocks than the layout");
        trained_ = trained;
    }

    double remote_trainable::train_steps(long long count, long long curvature_every, std::vector<float>* squares)
    {
        if (count < 1)
            return 0;
        if (squares && squares->size() != layout_.size())
            throw std::invalid_argument("remote_trainable: squares of another size than the layout");
        known_ = false;
        json head = json::object();
        head["type"] = "train";
        head["steps"] = count;
        head["curvature_every"] = curvature_every;
        head["squares"] = squares != nullptr;
        // The blocks trained, one bit each in hexadecimal, when a selection leaves some of them out.
        if (std::find(trained_.begin(), trained_.end(), false) != trained_.end())
        {
            std::string bits((trained_.size() + 7) / 8, '\0');
            for (size_t b = 0; b < trained_.size(); ++b)
                if (trained_[b])
                    bits[b / 8] = static_cast<char>(static_cast<unsigned char>(bits[b / 8]) | (1u << (b % 8)));
            head["trained"] = to_hex(bits);
        }
        std::vector<std::string> data;
        const json answer = client_.request(head, std::vector<std::string>(), &data,
            squares ? static_cast<long long>(layout_.size() * sizeof(float)) : 0);
        if (squares)
        {
            const std::vector<float> add = read_vector(answer, data);
            for (size_t i = 0; i < add.size(); ++i)
                (*squares)[i] += add[i];
        }
        return answer.contains("loss") ? answer["loss"].as_double() : std::numeric_limits<double>::infinity();
    }

    double remote_trainable::evaluation_loss()
    {
        json head = json::object();
        head["type"] = "evaluate";
        json answer;
        try
        {
            answer = client_.request(head);
        }
        catch (const std::exception&)
        {
            known_ = false;
            throw;
        }
        return answer.contains("loss") ? answer["loss"].as_double() : std::numeric_limits<double>::infinity();
    }

// ----------------------------------------------------------------------------------------

    struct compute_session::state
    {
        std::string kind;
        dlib::bpe_tokenizer bpe;
        // A session of adapters: the container of this computer the master named, and its tokenizer.
        std::unique_ptr<base_tokenizer> base;
        std::string base_path;
        // The special tokens of the turns of a dialogue: <question>, <answer>, <text> and </text>.
        int question = -1, answer = -1, text_open = -1, text_close = -1;
        /*
            The documents and the examples, packed in the streams of a token_corpus (0.15.0), which the model of
            the session reads as it builds its batches; at most max_tokens of them when the tokenizer gives a
            bound, 0 for none.
        */
        std::shared_ptr<token_corpus> corpus;
        long long max_tokens = 0;
        // The dialogues of one exchange as examples, their questions left out of the loss: always for a container,
        // and for an architecture when the tokenizer asks it (D30).
        bool as_examples = false;
        std::unique_ptr<trainable> model;
        dlib::parameter_layout layout;
        std::vector<float> buffer;
    };

    compute_session::compute_session() : s_(new state()), steps_(0)
    {
    }

    compute_session::~compute_session()
    {
    }

    size_t compute_session::announced_frames(const json& request)
    {
        const std::string type = request["type"].as_string();
        const json& frames = request["frames"];
        long long expected = 0;
        if (type == "tokenizer" && request["kind"].as_string() == "bpe")
        {
            const long long n = request["bytes"].as_int(-1);
            if (n < 1 || n > max_session_tokenizer_bytes)
                throw schema_error("request.bytes: a tokenizer of a size out of bounds");
            expected = static_cast<long long>(frames_for(static_cast<size_t>(n)));
        }
        else if (type == "tokenizer" && request["kind"].as_string() == "model")
        {
            const long long n = request["bytes"].as_int(-1);
            if (n < 1 || n > max_container_path_bytes)
                throw schema_error("request.bytes: a path of a size out of bounds");
            expected = static_cast<long long>(frames_for(static_cast<size_t>(n)));
        }
        else if (type == "text")
        {
            const long long n = request["bytes"].as_int(-1);
            if (n < 0 || n > max_text_bytes)
                throw schema_error("request.bytes: a text of a size out of bounds");
            expected = static_cast<long long>(frames_for(static_cast<size_t>(n)));
        }
        else if (type == "set")
        {
            const long long n = request["count"].as_int(-1);
            if (n < 0 || n > max_parameters)
                throw schema_error("request.count: parameters of a number out of bounds");
            expected = static_cast<long long>(frames_for(static_cast<size_t>(n) * sizeof(float)));
        }
        if (expected == 0 ? !frames.is_null() : (!frames.is_number() || frames.as_int(-1) != expected ||
                                                  frames.as_double() != static_cast<double>(expected)))
            throw schema_error("request.frames: another number of frames than its size gives");
        return static_cast<size_t>(expected);
    }

    std::vector<std::string> compute_session::busy(const json& request)
    {
        const json& id = request["id"];
        if (!id.is_number() || id.as_int() < 1 || id.as_int() > max_identifier ||
            static_cast<double>(id.as_int()) != id.as_double())
            throw schema_error("request.id: an identifier out of bounds");
        json a = json::object();
        a["type"] = "failed";
        a["id"] = id.as_int();
        a["error"] = "busy";
        a["retry"] = true;
        return std::vector<std::string>(1, a.dump());
    }

    std::vector<std::string> compute_session::handle(const json& request, const std::vector<frame_view>& data,
        const std::function<bool()>& may_compute)
    {
        announced_frames(request);
        strict_object r(request, "request", 16);
        const std::string type = r.choice("type",
            {"tokenizer", "text", "load", "set", "get", "train", "evaluate", "unload"});
        const long long id = r.integer("id", 1, max_identifier);
        json answer = json::object();
        answer["type"] = "done";
        answer["id"] = id;
        std::vector<std::string> frames;
        auto failed = [id](const std::string& why) {
            json a = json::object();
            a["type"] = "failed";
            a["id"] = id;
            a["error"] = printable(why);
            return std::vector<std::string>(1, a.dump());
        };
        // What a worker started anew cannot serve until it receives the session again.
        auto unloaded = [id](const std::string& why) {
            json a = json::object();
            a["type"] = "failed";
            a["id"] = id;
            a["error"] = why;
            a["retry"] = true;
            return std::vector<std::string>(1, a.dump());
        };
        state* s = s_.get();
        if (type == "tokenizer")
        {
            const std::string kind = r.choice("kind", {"bytes", "bpe", "model"});
            long long n = 0;
            if (kind == "bpe")
            {
                n = r.integer("bytes", 1, max_session_tokenizer_bytes);
                r.integer("frames", 1, max_session_tokenizer_bytes);
            }
            else if (kind == "model")
            {
                n = r.integer("bytes", 1, max_container_path_bytes);
                r.integer("frames", 1, max_container_path_bytes);
            }
            const bool as_examples = r.has("examples") && r.boolean("examples");
            // The tokens the worker keeps at most (0.15.0), which the service draws from the memory of the computer.
            const long long max_tokens = r.has("max_tokens") ? r.integer("max_tokens", 1, 1LL << 40) : 0;
            r.done();
            s_.reset(new state());
            s = s_.get();
            s->as_examples = as_examples || kind == "model";
            s->max_tokens = max_tokens;
            if (kind == "bpe")
            {
                const std::string bytes = joined(data);
                if (bytes.size() != static_cast<size_t>(n))
                    return failed("a tokenizer of another size than announced");
                // The tokenizer comes from the master: reading it is computation like any other.
                if (!may_compute())
                    return failed("cancelled");
                try
                {
                    std::istringstream in(bytes);
                    deserialize(s->bpe, in);
                    if (in.peek() != std::char_traits<char>::eof())
                        return failed("the tokenizer cannot be read: bytes after its end");
                }
                catch (const std::exception& e)
                {
                    return failed(std::string("the tokenizer cannot be read: ") + e.what());
                }
                // A tokenizer holds the 256 bytes, its merges and its marks, and no more tokens than the largest
                // architecture of this worker reads: one forged with more merges than its size claims would only
                // slow its encoding.
                long largest = 0;
                for (const architecture& arch : architectures())
                    largest = std::max(largest, arch.vocabulary);
                if (s->bpe.get_vocab_size() > static_cast<size_t>(largest))
                    return failed("a tokenizer of more tokens than the architectures of this worker read");
                if (s->bpe.get_vocab_size() != 256 + s->bpe.get_merges().size() + s->bpe.get_specials_size())
                    return failed("a tokenizer whose size differs from the tokens it holds");
                // The marks of the dialogues, which the tokenizers of the library all hold.
                try
                {
                    s->question = s->bpe.get_special_token_id("<question>");
                    s->answer = s->bpe.get_special_token_id("<answer>");
                    s->text_open = s->bpe.get_special_token_id("<text>");
                    s->text_close = s->bpe.get_special_token_id("</text>");
                }
                catch (const std::exception&)
                {
                    return failed("the tokenizer holds no marks of the dialogues");
                }
                answer["vocabulary"] = static_cast<long long>(s->bpe.get_vocab_size());
                s->corpus = std::make_shared<token_corpus>(static_cast<long>(s->bpe.get_vocab_size()));
            }
            else if (kind == "model")
            {
                /*
                    The tokenizer of a container of this computer, which the service found among the models
                    of Albireo and whose digest it checked: the worker holds it open for the documents to
                    come, and reads that file and no other.
                */
                const std::string path = joined(data);
                if (path.size() != static_cast<size_t>(n))
                    return failed("a path of another size than announced");
                if (path.find('\0') != std::string::npos)
                    return failed("a path that holds no name");
                if (!may_compute())
                    return failed("cancelled");
                try
                {
                    s->base.reset(new base_tokenizer(path));
                }
                catch (const std::exception& e)
                {
                    return failed(std::string("the model of the session cannot be read: ") + e.what());
                }
                s->base_path = path;
                answer["vocabulary"] = static_cast<long long>(s->base->vocabulary());
                s->corpus = std::make_shared<token_corpus>(static_cast<long>(s->base->vocabulary()));
            }
            else
            {
                answer["vocabulary"] = 256ll;
                s->corpus = std::make_shared<token_corpus>(256);
            }
            s->corpus->set_capacity_bound(max_tokens);
            s->kind = kind;
        }
        else if (type == "text")
        {
            const long long n = r.integer("bytes", 0, max_text_bytes);
            if (n > 0)
                r.integer("frames", 1, max_text_bytes);
            r.done();
            if (s->kind.empty())
                return unloaded("a text before the tokenizer");
            // After the load, a text grows the corpus of a model that reads it (0.15.0); any other one is built anew.
            if (s->model && !s->model->reads_corpus())
                return failed("a text after the load");
            const std::string received = joined(data);
            if (received.size() != static_cast<size_t>(n))
                return failed("a text of another size than announced");
            // A text of the corpus is text (utf8_text(), 0.19.0), as its host checked it.
            if (!utf8_text(received))
                return failed("a text that is no text: bytes outside UTF-8 or a NUL character");
            if (!may_compute())
                return failed("cancelled");
            /*
                The scores of the answers of a dialogue (0.17.0) give its chunks alone: the text every tokenizer
                reads is the dialogue without them, so that no score reaches what the model learns.
            */
            std::vector<dialogue_turn> scored;
            const bool any_dialogue = decode_dialogue(received, scored);
            bool has_scores = false;
            for (const dialogue_turn& t : scored)
                has_scores = has_scores || !t.scores.empty();
            std::string unscored;
            if (any_dialogue && has_scores)
            {
                // The scores are set aside while the dialogue is written without them, so that no text is copied.
                std::vector<std::string> aside(scored.size());
                for (size_t k = 0; k < scored.size(); ++k)
                    aside[k].swap(scored[k].scores);
                unscored = encode_dialogue(scored);
                for (size_t k = 0; k < scored.size(); ++k)
                    scored[k].scores.swap(aside[k]);
            }
            const std::string& text = unscored.empty() ? received : unscored;
            std::vector<int> tokens;
            std::vector<text_chunk> chunks;
            /*
                A dialogue of one question and its answer, in a session that learns examples (D30): the question
                in the template of the session, the chat template of a container or the marks of the Cygnus
                models, left out of the loss, and the answer with the mark that ends it. A conversation of several
                questions and answers (D18) is learned on its last answer, the turns before it in the prompt. Any
                other dialogue of such a session teaches nothing and is left out, never read as a plain text, its
                question included.
            */
            const std::vector<dialogue_turn>& turns = scored;
            const bool dialogue = s->as_examples && any_dialogue;
            if (dialogue)
            {
                supervised_tokens example;
                bool made = false;
                if (turns.size() >= 2 && turns.size() % 2 == 0)
                {
                    try
                    {
                        if (s->kind == "model")
                        {
                            std::vector<std::string> texts;
                            for (const dialogue_turn& t : turns)
                                texts.push_back(t.text);
                            made = s->base->example_of(texts, example);
                        }
                        else if (s->kind == "bpe")
                        {
                            // Each turn before the last behind its role, between the marks of a text, then the mark
                            // of the answer that the response follows.
                            for (size_t k = 0; k + 1 < turns.size(); ++k)
                            {
                                example.prompt.push_back(turns[k].role == "question" ? s->question : s->answer);
                                example.prompt.push_back(s->text_open);
                                const std::vector<int> part = s->bpe.encode(turns[k].text);
                                example.prompt.insert(example.prompt.end(), part.begin(), part.end());
                                example.prompt.push_back(s->text_close);
                            }
                            example.prompt.insert(example.prompt.end(), {s->answer, s->text_open});
                            example.response = s->bpe.encode(turns.back().text);
                            // The chunks of its teacher on the answer learned (0.17.0).
                            if (fitting_scores(turns.back().text, turns.back().scores))
                                chunks = answer_chunks(turns.back().text, turns.back().scores,
                                    token_ends(s->bpe, example.response), 0);
                            example.response.push_back(s->text_close);
                            made = true;
                        }
                        else
                        {
                            // Bytes: the turns before the last behind their marks, then the mark of the answer,
                            // which the record separator that opens the next turn ends.
                            std::string head;
                            for (size_t k = 0; k + 1 < turns.size(); ++k)
                                head += std::string(1, dialogue_record) + turns[k].role + dialogue_unit +
                                    turns[k].text;
                            head += std::string(1, dialogue_record) + "answer" + dialogue_unit;
                            for (char c : head)
                                example.prompt.push_back(static_cast<int>(static_cast<unsigned char>(c)));
                            for (char c : turns.back().text)
                                example.response.push_back(static_cast<int>(static_cast<unsigned char>(c)));
                            if (fitting_scores(turns.back().text, turns.back().scores))
                            {
                                std::vector<long> ends(turns.back().text.size());
                                for (size_t k = 0; k < ends.size(); ++k)
                                    ends[k] = static_cast<long>(k + 1);
                                chunks = answer_chunks(turns.back().text, turns.back().scores, ends, 0);
                            }
                            example.response.push_back(static_cast<int>(static_cast<unsigned char>(dialogue_record)));
                            made = true;
                        }
                    }
                    catch (const std::exception& e)
                    {
                        return failed(std::string("the document cannot be split: ") + e.what());
                    }
                }
                if (made)
                {
                    /*
                        The chunks count against the bound for the five bytes a token they take (0.17.0): a text that
                        fits without them, in a stream that holds none yet, is kept without them.
                    */
                    const size_t more = example.prompt.size() + example.response.size();
                    if (s->max_tokens > 0 && !chunks.empty() &&
                            s->corpus->bound_tokens(true, more, true) > s->max_tokens &&
                            s->corpus->bound_tokens(true, more, false) <= s->max_tokens)
                        chunks.clear();
                    if (s->max_tokens > 0 && s->corpus->bound_tokens(true, more, !chunks.empty()) > s->max_tokens)
                        answer["full"] = true;
                    else
                    {
                        try
                        {
                            s->corpus->add_example(example.prompt, example.response, chunks);
                        }
                        catch (const std::exception& e)
                        {
                            return failed(std::string("the document cannot be kept: ") + e.what());
                        }
                        if (s->model)
                            s->model->corpus_grew();
                    }
                }
            }
            else if (s->kind == "model")
            {
                // The tokenizer of the container of the session, which a document reaches as it reads.
                try
                {
                    tokens = s->base->tokens_of(text);
                }
                catch (const std::exception& e)
                {
                    return failed(std::string("the document cannot be split: ") + e.what());
                }
            }
            else if (s->kind == "bytes")
            {
                tokens.reserve(text.size());
                for (char c : text)
                    tokens.push_back(static_cast<int>(static_cast<unsigned char>(c)));
                // The chunks of the answers of a dialogue, whose bytes the document holds after their mark (0.17.0).
                if (has_scores)
                {
                    size_t at = 0;
                    for (const dialogue_turn& turn : scored)
                    {
                        at += 1 + turn.role.size() + 1;
                        if (fitting_scores(turn.text, turn.scores))
                        {
                            std::vector<long> ends(turn.text.size());
                            for (size_t k = 0; k < ends.size(); ++k)
                                ends[k] = static_cast<long>(k + 1);
                            const std::vector<text_chunk> more = answer_chunks(turn.text, turn.scores, ends, at);
                            chunks.insert(chunks.end(), more.begin(), more.end());
                        }
                        at += turn.text.size();
                    }
                }
            }
            else
            {
                // A dialogue in the template of the Cygnus models: each turn behind its role, its text between
                // the marks of a text; any other document as it reads. The chunks of the teachers on the answers
                // (0.17.0).
                if (any_dialogue)
                {
                    for (const dialogue_turn& turn : scored)
                    {
                        tokens.push_back(turn.role == "question" ? s->question : s->answer);
                        tokens.push_back(s->text_open);
                        const std::vector<int> part = s->bpe.encode(turn.text);
                        if (fitting_scores(turn.text, turn.scores))
                        {
                            const std::vector<text_chunk> more = answer_chunks(turn.text, turn.scores,
                                token_ends(s->bpe, part), tokens.size());
                            chunks.insert(chunks.end(), more.begin(), more.end());
                        }
                        tokens.insert(tokens.end(), part.begin(), part.end());
                        tokens.push_back(s->text_close);
                    }
                }
                else
                {
                    tokens = s->bpe.encode(text);
                }
            }
            /*
                A text beyond the bound of the tokenizer is not kept, the answer saying "full": the service gives
                the others at a later feed, so that the memory of the worker stays bounded whatever the corpus.
            */
            if (!tokens.empty())
            {
                if (s->max_tokens > 0 && !chunks.empty() &&
                        s->corpus->bound_tokens(false, tokens.size(), true) > s->max_tokens &&
                        s->corpus->bound_tokens(false, tokens.size(), false) <= s->max_tokens)
                    chunks.clear();
                if (s->max_tokens > 0 && s->corpus->bound_tokens(false, tokens.size(), !chunks.empty()) >
                        s->max_tokens)
                    answer["full"] = true;
                else
                {
                    try
                    {
                        s->corpus->add_document(tokens, chunks);
                    }
                    catch (const std::exception& e)
                    {
                        return failed(std::string("the document cannot be kept: ") + e.what());
                    }
                    if (s->model)
                        s->model->corpus_grew();
                }
            }
            answer["tokens"] = s->corpus->tokens();
            // The chunks of the teachers the corpus holds (0.17.0), told once there are some.
            if (s->corpus->chunks() > 0)
                answer["chunks"] = static_cast<long long>(s->corpus->chunks());
        }
        else if (type == "load")
        {
            // A session of adapters names no architecture: its plan is that of the container it took up.
            adapter_settings adapters;
            const bool low_rank = r.has("adapters");
            const std::string architecture_id = low_rank ? std::string() : r.token("architecture", 64);
            if (low_rank)
            {
                strict_object a = r.object("adapters");
                adapters.method = a.choice("method", {"lora", "dora"});
                adapters.rank = static_cast<long>(a.integer("rank", 1, 256));
                adapters.alpha = a.number("alpha", 0, 4096, 0);
                adapters.feed_forward = a.boolean("feed_forward", false);
                adapters.max_width = static_cast<long>(a.integer("max_width", 0, 1 << 20, 0));
                a.done();
            }
            training_options o;
            o.batch = static_cast<long>(r.integer("batch", 1, 4096));
            o.learning_rate = r.number("learning_rate", 1e-9, 1);
            o.weight_decay = r.number("weight_decay", 0, 1);
            o.window = static_cast<long>(r.integer("window", 0, 1 << 16));
            o.held_out = r.number("held_out", 1e-6, 0.5);
            o.max_evaluation_windows = static_cast<size_t>(r.integer("max_evaluation_windows", 1, 1 << 20));
            o.seed = static_cast<unsigned long>(r.integer("seed", 0, 0xffffffffll));
            r.done();
            if (s->kind.empty())
                return unloaded("a load before the tokenizer");
            if (s->model)
                return failed("a second load");
            if (low_rank != (s->kind == "model"))
                return failed("a plan of adapters without the model of the session, or the opposite");
            if (!low_rank)
            {
                const architecture* a = find_architecture(architecture_id);
                if (!a)
                    return failed("an architecture this worker does not hold");
                const long vocabulary = s->kind == "bpe" ? static_cast<long>(s->bpe.get_vocab_size()) : 256;
                if (vocabulary > a->vocabulary)
                    return failed("a tokenizer of more tokens than the architecture");
            }
            if (!may_compute())
                return failed("cancelled");
            try
            {
                s->model = low_rank ? make_adapter_trainable(s->base_path, adapters, *s->corpus, o)
                                    : make_trainable(architecture_id, s->corpus, o);
            }
            catch (const dlib::cuda_error&)
            {
                // A device that fails is the engine's to report (engine_api.h), not an answer of the request.
                throw;
            }
            catch (const std::exception& e)
            {
                return failed(e.what());
            }
            // A model that copied its windows reads the corpus no more.
            if (!s->model->reads_corpus())
                s->corpus->clear();
            s->layout = s->model->layout();
            json blocks = json::array();
            for (size_t b = 0; b < s->layout.num_blocks(); ++b)
            {
                json shape = json::array();
                shape.push_back(static_cast<long long>(s->layout.block(b).rows));
                shape.push_back(static_cast<long long>(s->layout.block(b).cols));
                blocks.push_back(shape);
            }
            answer["blocks"] = blocks;
            answer["tokens_per_step"] = s->model->tokens_per_step();
        }
        else if (type == "set")
        {
            const long long n = r.integer("count", 0, max_parameters);
            if (n > 0)
                r.integer("frames", 1, max_parameters);
            r.done();
            if (!s->model)
                return unloaded("parameters before the load");
            if (n != static_cast<long long>(s->layout.size()) || !read_floats(data, n, s->buffer))
                return failed("parameters of another size than the layout");
            s->model->set_parameters(s->buffer);
        }
        else if (type == "get")
        {
            r.done();
            if (!s->model)
                return unloaded("parameters before the load");
            s->model->get_parameters(s->buffer);
            answer["count"] = static_cast<long long>(s->buffer.size());
            frames = split_data(reinterpret_cast<const char*>(s->buffer.data()), s->buffer.size() * sizeof(float));
            if (!frames.empty())
                answer["frames"] = static_cast<long long>(frames.size());
        }
        else if (type == "train")
        {
            const long long count = r.integer("steps", 1, max_steps);
            const long long every = r.integer("curvature_every", 1, max_steps);
            const bool with_squares = r.boolean("squares");
            // The blocks the steps train, one bit each in lower case hexadecimal, when some of them stay as they are.
            const bool selects = r.has("trained");
            const std::string selection = selects ? r.token("trained", 2 * (max_blocks + 7) / 8, "") : std::string();
            r.done();
            if (!s->model)
                return unloaded("a training before the load");
            std::vector<bool> trained;
            if (selects)
            {
                const size_t blocks = s->layout.num_blocks();
                bool canonical = selection.size() == 2 * ((blocks + 7) / 8);
                for (char d : selection)
                    canonical = canonical && ((d >= '0' && d <= '9') || (d >= 'a' && d <= 'f'));
                const std::string bits = canonical ? from_hex(selection) : std::string();
                if (!canonical || (blocks % 8 && (static_cast<unsigned char>(bits.back()) >> (blocks % 8)) != 0))
                    return failed("request.trained: one bit per block of the layout expected, in lower case "
                        "hexadecimal");
                trained.assign(blocks, false);
                for (size_t b = 0; b < blocks; ++b)
                    trained[b] = (static_cast<unsigned char>(bits[b / 8]) >> (b % 8)) & 1;
            }
            try
            {
                s->model->select_blocks(trained);
            }
            catch (const dlib::cuda_error&)
            {
                throw;
            }
            catch (const std::exception& e)
            {
                return failed(e.what());
            }
            std::vector<float> squares(with_squares ? s->layout.size() : 0, 0.0f);
            double loss = 0;
            try
            {
                for (long long k = 0; k < count; ++k)
                {
                    if (!may_compute())
                        return failed("cancelled");
                    loss = s->model->train_step(with_squares && k % every == 0 ? &squares : nullptr);
                    ++steps_;
                }
            }
            catch (const dlib::cuda_error&)
            {
                throw;
            }
            catch (const std::exception& e)
            {
                return failed(e.what());
            }
            if (std::isfinite(loss))
                answer["loss"] = loss;
            if (with_squares)
            {
                answer["count"] = static_cast<long long>(squares.size());
                frames = split_data(reinterpret_cast<const char*>(squares.data()), squares.size() * sizeof(float));
                if (!frames.empty())
                    answer["frames"] = static_cast<long long>(frames.size());
            }
        }
        else if (type == "evaluate")
        {
            r.done();
            if (!s->model)
                return unloaded("an evaluation before the load");
            if (!may_compute())
                return failed("cancelled");
            double loss = 0;
            try
            {
                loss = s->model->evaluation_loss();
            }
            catch (const dlib::cuda_error&)
            {
                throw;
            }
            catch (const std::exception& e)
            {
                return failed(e.what());
            }
            if (std::isfinite(loss))
                answer["loss"] = loss;
        }
        else
        {
            r.done();
            s_.reset(new state());
        }
        frames.insert(frames.begin(), answer.dump());
        return frames;
    }
}
}
