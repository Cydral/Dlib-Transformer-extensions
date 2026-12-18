// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "training_host.h"
#include "grant.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <dlib/serialize.h>
#include <dlib/tokenizer/bpe_tokenizer.h>

#include "../common/version.h"
#include "../../albireo/common/log.h"
#include "../../albireo/common/platform.h"
#include "../../albireo/host/certificates.h"
#include "../../albireo/host/crypto.h"
#include "datasets.h"
#include "dialogue.h"
#include "keys.h"
#include "model.h"
#include "schema.h"
#include "wire.h"

namespace albireo
{
namespace training
{
    namespace
    {
        // The sessions of the pool of a master at most, its schemas and their versions, as many as a grant of the
        // operator of the relay opens for one installation by default.
        const size_t max_pool_sessions = 8;

        /*
            The root of a path, which read_file_link_free() opens before it walks the names below it, so
            that every folder of the way is checked and not the last name alone. Empty for a path this
            service does not read: a relative one, and a share of the network, which can block on open.
        */
        std::string path_root(const std::string& path)
        {
#if defined(_WIN32)
            if (path.size() >= 3 && path[1] == ':' && (path[2] == '\\' || path[2] == '/'))
                return path.substr(0, 3);
            return std::string();
#else
            return path.empty() || path[0] != '/' ? std::string() : std::string("/");
#endif
        }

        /*
            Whether a file of the folder of the state is gone: the folder lists its files, the record of the host among
            them, and not that one. A folder that cannot be listed, or a file there that cannot be read now, is no file
            gone (0.9.0).
        */
        bool gone_from(const std::string& folder, const std::string& name)
        {
            const std::vector<std::string> names = list_dir(folder);
            return std::find(names.begin(), names.end(), "host.record") != names.end() &&
                std::find(names.begin(), names.end(), name) == names.end();
        }

        // An area of the workspace that the host purges: 32 hexadecimal digits in lower case, never empty, which the
        // journal would read as every area (0.2.0).
        bool area_name(const std::string& area)
        {
            if (area.size() != 32)
                return false;
            for (char c : area)
                if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')))
                    return false;
            return true;
        }

        // The plan of the adapters of a session, as its record and its description keep it.
        json adapters_json(const adapter_settings& a)
        {
            json o = json::object();
            o["method"] = a.method;
            o["rank"] = static_cast<long long>(a.rank);
            o["alpha"] = a.alpha;
            o["feed_forward"] = a.feed_forward;
            o["max_width"] = static_cast<long long>(a.max_width);
            // Written only when set: a plan without it trains both factors every round, as a peer of an
            // earlier version reads it.
            if (a.alternate)
                o["alternate"] = true;
            return o;
        }

        // The generation a student reads from the description of the session, as the wire checked it.
        distillation_settings generation_settings(const json& d)
        {
            distillation_settings g;
            g.dialogues = d["dialogues"].as_int(g.dialogues);
            g.languages.clear();
            for (const json& l : d["languages"].elements())
                g.languages.push_back(l.as_string());
            if (g.languages.empty())
                throw schema_error("the description of the distillation gives no language");
            g.max_answer_tokens = d["max_answer_tokens"].as_int(g.max_answer_tokens);
            g.temperature = d["temperature"].as_double(g.temperature);
            // The examples on the documents of the students, their tasks and the length of their passages (D30).
            g.documents = d["documents"].as_bool(false);
            /*
                The answers of each question a judge chooses among, the pairs of preference, and the texts of a
                foundation with their share, a paraphrase when the description gives no task (D18).
            */
            g.samples = d["samples"].as_int(1);
            g.preferences = d["preferences"].as_bool(false);
            // The probabilities the teachers give their answers (0.17.0).
            g.probabilities = d["probabilities"].as_bool(false);
            g.texts = d["texts"].as_bool(false);
            if (g.texts)
            {
                g.share = d["share"].as_double(g.share);
                g.tasks = {"paraphrase"};
            }
            if (d.contains("tasks"))
            {
                g.tasks.clear();
                for (const json& t : d["tasks"].elements())
                    g.tasks.push_back(t.as_string());
            }
            g.passage_chars = d["passage_chars"].as_int(g.passage_chars);
            return g;
        }

        // What the description of a distillation whose students write their dialogues gives of their generation.
        json generation_json(const distillation_settings& g)
        {
            json o = json::object();
            o["dialogues"] = g.dialogues;
            json languages = json::array();
            for (const std::string& l : g.languages)
                languages.push_back(l);
            o["languages"] = languages;
            o["max_answer_tokens"] = g.max_answer_tokens;
            o["temperature"] = g.temperature;
            // The tasks and the passages matter on the documents of the students alone, which they then name.
            if (g.documents)
            {
                json tasks = json::array();
                for (const std::string& t : g.tasks)
                    tasks.push_back(t);
                o["tasks"] = tasks;
                o["passage_chars"] = g.passage_chars;
                o["documents"] = true;
            }
            // The answers a judge chooses among, the pairs of preference, and the texts of a foundation (D18).
            if (g.samples > 1)
                o["samples"] = g.samples;
            if (g.preferences)
                o["preferences"] = true;
            if (g.probabilities)
                o["probabilities"] = true;
            if (g.texts)
            {
                o["texts"] = true;
                o["share"] = g.share;
            }
            return o;
        }

        /*
            The room the checkpoints of a subscription take at most in the workspace: its parts, the state, the
            direction and the update of four bytes a parameter, twice while a checkpoint replaces the former,
            and 64 MiB beside them.
        */
        long long checkpoint_reserve(size_t parameters)
        {
            return 32LL * static_cast<long long>(parameters) + (64LL << 20);
        }

        // The layout of a plan of adapters, as its description gives it: the rows and the columns of each block.
        json blocks_json(const dlib::parameter_layout& layout)
        {
            json blocks = json::array();
            for (size_t b = 0; b < layout.num_blocks(); ++b)
            {
                json shape = json::array();
                shape.push_back(static_cast<long long>(layout.block(b).rows));
                shape.push_back(static_cast<long long>(layout.block(b).cols));
                blocks.push_back(shape);
            }
            return blocks;
        }

        adapter_settings adapters_of(const json& o)
        {
            adapter_settings a;
            a.method = o["method"].str(a.method);
            a.rank = static_cast<long>(o["rank"].as_int(a.rank));
            a.alpha = o["alpha"].as_double(a.alpha);
            a.feed_forward = o["feed_forward"].as_bool(a.feed_forward);
            a.max_width = static_cast<long>(o["max_width"].as_int(a.max_width));
            // A plan written without it trains both factors every round.
            a.alternate = o["alternate"].as_bool(false);
            return a;
        }

        // The container a description names, by the digest of its bytes and their count.
        base_model named_model(const json& o)
        {
            base_model b;
            b.name = o["name"].as_string();
            b.digest = o["digest"].as_string();
            b.bytes = o["bytes"].as_int(0);
            b.vocabulary = static_cast<long>(o["vocabulary"].as_int(0));
            return b;
        }

        std::string readable(const std::string& text, size_t most)
        {
            std::string out;
            for (char c : text)
            {
                if (out.size() >= most)
                {
                    out += "...";
                    break;
                }
                const unsigned char u = static_cast<unsigned char>(c);
                out += (u >= 0x20 && u < 0x7f && c != '"') ? c : '?';
            }
            return out;
        }

        // The tokenizer of a session: a dlib::bpe_tokenizer that the master trains on the texts of its data, the
        // marks of the dialogues set aside, on 64 MiB of them at most, serialized as the worker reads it.
        std::string train_session_tokenizer(const std::vector<std::string>& common,
            const std::vector<std::string>& documents, long vocabulary)
        {
            /*
                The text of the dialogues written beforehand, then of the documents, up to 64 MiB, in one buffer sized
                once, so that no growth leaves a copy behind, each piece and the buffer wiped on every way out (0.11.0).
                The copies the training of the tokenizer makes are its own, and so are those plain_text() makes to
                decode a dialogue, which no reading of the dialogues wipes either.
            */
            const size_t most = 64u << 20;
            /*
                The room of every append: the texts whole, or 64 MiB and the longest text, the one appended last
                starting below 64 MiB. A dialogue that plain_text() shortens leaves room for texts beyond those whose
                own sizes reach 64 MiB, so that no bound in their order holds them all.
            */
            size_t room = 0, longest = 0;
            for (const std::vector<std::string>* part : {&common, &documents})
                for (const std::string& d : *part)
                {
                    longest = std::max(longest, d.size() + 1);
                    room += d.size() + 1;
                }
            std::string text;
            struct wiped
            {
                std::string& t;
                ~wiped() { wipe_secret(t); }
            } wipe_text{text};
            text.reserve(std::min(room, most + longest));
            for (const std::vector<std::string>* part : {&common, &documents})
                for (const std::string& d : *part)
                {
                    if (text.size() >= most)
                        break;
                    std::string piece = plain_text(d);
                    text += piece;
                    text += '\n';
                    wipe_secret(piece);
                }
            dlib::bpe_tokenizer t;
            t.train(text, static_cast<size_t>(vocabulary), most, false);
            std::ostringstream out;
            serialize(t, out);   // found by argument-dependent lookup: a friend of the tokenizer
            return out.str();
        }
    }

    // ---------------------------------------------------------------------------------------

    std::string registering_relay::ensure_registered()
    {
        unsigned long long seen = 0;
        {
            std::lock_guard<std::mutex> lock(m_);
            if (registered_ && !registering_)
                return installation_;
            seen = ended_;
        }
        register_since(seen);
        std::lock_guard<std::mutex> lock(m_);
        return installation_;
    }

    unsigned long long registering_relay::registrations() const
    {
        std::lock_guard<std::mutex> lock(m_);
        return ended_;
    }

    void registering_relay::register_since(unsigned long long seen)
    {
        std::unique_lock<std::mutex> lock(m_);
        while (true)
        {
            // A registration that ended since the request left answers its refusal, its failure as well.
            if (ended_ > seen)
            {
                if (failure_)
                    std::rethrow_exception(failure_);
                return;
            }
            if (!registering_)
                break;
            registered_cv_.wait_for(lock, std::chrono::milliseconds(200));
            if (thread_stopped() || inner_->cancelled())
                throw relay_failure(0, "network", "the registration of the installation was not waited for");
        }
        registering_ = true;
        lock.unlock();
        std::string id;
        std::exception_ptr failed;
        try
        {
            id = inner_->register_installation();
        }
        catch (...)
        {
            failed = std::current_exception();
        }
        lock.lock();
        registering_ = false;
        // A registration that the stop of the scope of this thread ended tells the others nothing: one of them,
        // whose scope runs, registers itself (0.10.0).
        if (!(failed && thread_stopped()))
        {
            ++ended_;
            failure_ = failed;
            if (!failed)
            {
                installation_ = id;
                registered_ = true;
            }
        }
        lock.unlock();
        registered_cv_.notify_all();
        if (failed)
            std::rethrow_exception(failed);
    }

    long long registering_relay::deposit(const std::string& session, const std::string& box, const std::string& blob)
    {
        return with_registration([&] { return inner_->deposit(session, box, blob); });
    }

    std::vector<std::pair<long long, std::string>> registering_relay::collect(const std::string& session,
        const std::string& box, long long after)
    {
        return with_registration([&] { return inner_->collect(session, box, after); });
    }

    void registering_relay::put_chunk(const std::string& session, const std::string& object_id, size_t index,
        const std::string& bytes)
    {
        with_registration([&] { inner_->put_chunk(session, object_id, index, bytes); });
    }

    bool registering_relay::get_chunk(const std::string& session, const std::string& object_id, size_t index,
        std::string& bytes)
    {
        return with_registration([&] { return inner_->get_chunk(session, object_id, index, bytes); });
    }

    void registering_relay::drop_object(const std::string& session, const std::string& object_id)
    {
        with_registration([&] { inner_->drop_object(session, object_id); });
    }

    void registering_relay::join(const std::string& session, const std::string& key_id)
    {
        with_registration([&] { inner_->join(session, key_id); });
    }

    void registering_relay::leave(const std::string& session, const std::string& key_id)
    {
        with_registration([&] { inner_->leave(session, key_id); });
    }

    relay_space registering_relay::space(const std::string& session)
    {
        return with_registration([&] { return inner_->space(session); });
    }

    void registering_relay::acknowledge(const std::string& session, const std::string& box, long long through)
    {
        with_registration([&] { inner_->acknowledge(session, box, through); });
    }

    void registering_relay::deposit_many(const std::string& session,
        const std::vector<std::pair<std::string, std::string>>& records)
    {
        with_registration([&] { inner_->deposit_many(session, records); });
    }

    relay_poll_answer registering_relay::poll(const std::string& session, const relay_poll_request& q)
    {
        return with_registration([&] { return inner_->poll(session, q); });
    }

    void registering_relay::leave_many(const std::string& session, const std::vector<std::string>& key_ids)
    {
        with_registration([&] { inner_->leave_many(session, key_ids); });
    }

    void registering_relay::drop_objects(const std::string& session, const std::vector<std::string>& object_ids)
    {
        with_registration([&] { inner_->drop_objects(session, object_ids); });
    }

    // ---------------------------------------------------------------------------------------

    void metered_relay::set_used(long long day, long long bytes)
    {
        std::lock_guard<std::mutex> lock(m_);
        day_ = day;
        used_ = std::max(0LL, bytes);
    }

    void metered_relay::set_quota(long long bytes)
    {
        std::lock_guard<std::mutex> lock(m_);
        quota_ = std::max(0LL, bytes);
    }

    long long metered_relay::quota() const
    {
        std::lock_guard<std::mutex> lock(m_);
        return quota_;
    }

    long long metered_relay::day() const
    {
        const long long now = clock_();
        return now >= 0 ? now / 86400 : -1;
    }

    long long metered_relay::used() const
    {
        std::lock_guard<std::mutex> lock(m_);
        return day_ == day() ? used_ : 0;
    }

    void metered_relay::admit_object(const std::string& session, long long bytes)
    {
        (void)session;
        const long long now = clock_(), today = now / 86400;
        std::lock_guard<std::mutex> lock(m_);
        if (day_ != today)
        {
            day_ = today;
            used_ = 0;
        }
        if (quota_ <= 0)
            return;
        if (bytes > quota_)
            throw quota_refusal("an object of " + std::to_string(bytes) + " bytes passes what the policy of this "
                "computer lets it exchange with the relay in a whole day", 0, true);
        if (used_ + std::max(0LL, bytes) > quota_)
            throw quota_refusal("this computer exchanged with the relay the bytes its policy allows in a day: the "
                "next day takes this object", (today + 1) * 86400 - now, false);
    }

    void metered_relay::count(long long bytes)
    {
        const long long today = clock_() / 86400;
        std::lock_guard<std::mutex> lock(m_);
        if (day_ != today)
        {
            day_ = today;
            used_ = 0;
        }
        used_ += std::max(0LL, bytes);
    }

    long long metered_relay::deposit(const std::string& session, const std::string& box, const std::string& blob)
    {
        // The messages pass, counted: a departure, a report or an answer of a member never waits for the next day.
        const long long position = inner_.deposit(session, box, blob);
        count(static_cast<long long>(blob.size()));
        return position;
    }

    std::vector<std::pair<long long, std::string>> metered_relay::collect(const std::string& session,
        const std::string& box, long long after)
    {
        std::vector<std::pair<long long, std::string>> got = inner_.collect(session, box, after);
        long long bytes = 0;
        for (const auto& b : got)
            bytes += static_cast<long long>(b.second.size());
        count(bytes);
        return got;
    }

    relay_poll_answer metered_relay::poll(const std::string& session, const relay_poll_request& q)
    {
        relay_poll_answer got = inner_.poll(session, q);
        long long bytes = 0;
        for (const auto& box : got.messages)
            for (const auto& b : box)
                bytes += static_cast<long long>(b.second.size());
        count(bytes);
        return got;
    }

    void metered_relay::leave_many(const std::string& session, const std::vector<std::string>& key_ids)
    {
        inner_.leave_many(session, key_ids);
    }

    // The chunks of an object admitted whole pass, counted: refusing one in the middle would lose the others.
    void metered_relay::put_chunk(const std::string& session, const std::string& object_id, size_t index,
        const std::string& bytes)
    {
        inner_.put_chunk(session, object_id, index, bytes);
        count(static_cast<long long>(bytes.size()));
    }

    bool metered_relay::get_chunk(const std::string& session, const std::string& object_id, size_t index,
        std::string& bytes)
    {
        const bool found = inner_.get_chunk(session, object_id, index, bytes);
        count(found ? static_cast<long long>(bytes.size()) : 0);
        return found;
    }

    void metered_relay::drop_object(const std::string& session, const std::string& object_id)
    {
        inner_.drop_object(session, object_id);
    }

    void metered_relay::join(const std::string& session, const std::string& key_id)
    {
        inner_.join(session, key_id);
    }

    void metered_relay::leave(const std::string& session, const std::string& key_id)
    {
        // A departure leaves whatever the day spent: the master is told, and no round waits for the member.
        inner_.leave(session, key_id);
    }

    relay_space metered_relay::space(const std::string& session)
    {
        return inner_.space(session);
    }

    void metered_relay::acknowledge(const std::string& session, const std::string& box, long long through)
    {
        inner_.acknowledge(session, box, through);
    }

    void metered_relay::deposit_many(const std::string& session,
        const std::vector<std::pair<std::string, std::string>>& records)
    {
        long long bytes = 0;
        for (const auto& r : records)
            bytes += static_cast<long long>(r.second.size());
        inner_.deposit_many(session, records);
        count(bytes);
    }

    void metered_relay::drop_objects(const std::string& session, const std::vector<std::string>& object_ids)
    {
        inner_.drop_objects(session, object_ids);
    }

    // ---------------------------------------------------------------------------------------

    master_request master_request::from_json(const json& value)
    {
        master_request r;
        strict_object o(value, "master", 28);
        r.title = o.text("title", 200, r.title);
        if (o.has("architecture"))
            r.architecture = o.token("architecture", 32, "-");
        r.grant = o.text("grant", 4096, r.grant);
        r.terms = o.text("terms", 4000, r.terms);
        r.rounds = o.integer("rounds", 1, 1000000, r.rounds);
        r.inner_steps = o.integer("inner_steps", 1, 1000000, r.inner_steps);
        r.round_seconds = o.integer("round_seconds", 60, 30 * 86400, r.round_seconds);
        r.min_students = o.integer("min_students", 1, 100000, r.min_students);
        r.automatic = o.boolean("automatic", r.automatic);
        r.seed = static_cast<unsigned long>(o.integer("seed", 0, 4294967295LL, static_cast<long long>(r.seed)));
        if (o.has("data_folder"))
        {
            r.data_folder = o.text("data_folder", 1024, std::string());
            if (r.data_folder.empty() || r.data_folder.find('\0') != std::string::npos)
                throw schema_error("master.data_folder: a folder is expected");
        }
        if (o.has("tokenizer_folder"))
        {
            r.tokenizer_folder = o.text("tokenizer_folder", 1024, std::string());
            if (r.tokenizer_folder.empty() || r.tokenizer_folder.find('\0') != std::string::npos)
                throw schema_error("master.tokenizer_folder: a folder is expected");
        }
        r.data_shares = o.integer("data_shares", 0, 100000, r.data_shares);
        r.objective = o.choice("objective", {"foundation", "distillation", "fine_tuning"}, r.objective);
        if (o.has("start_from"))
        {
            r.start_from = o.text("start_from", 1024, std::string());
            if (r.start_from.empty() || r.start_from.find('\0') != std::string::npos)
                throw schema_error("master.start_from: a file is expected");
        }
        if (o.has("base_model"))
            r.base_model = o.token("base_model", 128, "-_.");
        if (o.has("adapters"))
        {
            strict_object a = o.object("adapters", 4);
            r.adapters.method = a.choice("method", {"lora", "dora"}, r.adapters.method);
            r.adapters.rank = static_cast<long>(a.integer("rank", 1, 256, r.adapters.rank));
            r.adapters.feed_forward = a.boolean("feed_forward", r.adapters.feed_forward);
            r.adapters.alternate = a.boolean("alternate", r.adapters.alternate);
            a.done();
            if (r.base_model.empty())
                throw schema_error("master.adapters: a plan of adapters goes with the model of Albireo they adapt");
        }
        r.adaptive_clipping = o.boolean("adaptive_clipping", r.adaptive_clipping);
        r.secure_aggregation = o.boolean("secure_aggregation", r.secure_aggregation);
        r.secure_noise_limit = o.number("secure_noise_limit", 0, 100, r.secure_noise_limit);
        r.fragments = o.integer("fragments", 1, 64, r.fragments);
        r.fragment_mixing = o.number("fragment_mixing", 0, 1, r.fragment_mixing);
        r.min_contribution = o.number("min_contribution", 0, 0.9, r.min_contribution);
        r.schema = o.text("schema", 120, r.schema);
        // The teachers of a distillation whose students write their dialogues (D25), their rule and what each
        // student writes with each of them.
        if (o.has("teachers"))
        {
            const json& teachers = o.array("teachers", 8);
            if (teachers.size() == 0)
                throw schema_error("master.teachers: one to eight teachers are expected");
            for (size_t i = 0; i < teachers.size(); ++i)
            {
                strict_object t(teachers[i], "master.teachers[" + std::to_string(i) + "]", 2);
                teacher_entry e;
                e.model = t.token("model", 128, "-_.");
                e.weight = t.number("weight", 0.01, 100, 1);
                t.done();
                if (e.model.empty() || e.model[0] == '-' || e.model[0] == '_' || e.model[0] == '.')
                    throw schema_error("master.teachers: the identifier of a model of Albireo is expected");
                for (const teacher_entry& other : r.teachers)
                    if (other.model == e.model)
                        throw schema_error("master.teachers: a model of Albireo given once each is expected");
                r.teachers.push_back(e);
            }
        }
        if (o.has("teacher_rule"))
            r.teacher_rule = o.choice("teacher_rule", {"draw", "assigned"});
        if (o.has("generation"))
        {
            r.generation = distillation_settings::from_json(o.raw("generation"));
            if (r.generation.dialogues < 10 || r.generation.dialogues > 100000)
                throw schema_error("master.generation.dialogues: from 10 to 100000 dialogues a student and a teacher "
                    "are expected");
        }
        o.done();
        if ((o.has("teacher_rule") || o.has("generation")) && r.teachers.empty())
            throw schema_error("master.teachers: the rule and the generation of the students go with their teachers");
        // A foundation has its students write texts on their documents with its teachers (D18), and only such texts.
        if (!r.teachers.empty() && r.objective != "distillation" && r.objective != "fine_tuning" &&
                !(r.objective == "foundation" && r.generation.texts))
            throw schema_error("master.teachers: the teachers of the students serve a distillation, a fine tuning, or "
                "a foundation whose students write texts on their documents");
        if (r.generation.texts && r.objective != "foundation")
            throw schema_error("master.generation.texts: the texts of the students serve a foundation");
        /*
            The adapters of a model of Albireo learn on its own tokenizer, out of the chunks the probabilities of the
            teachers give (0.17.0): their students would ask for them in vain.
        */
        if (!r.base_model.empty() && r.generation.probabilities)
            throw schema_error("master.generation.probabilities: the adapters of a model of Albireo learn without the "
                "probabilities of the teachers");
        // An example of a session of adapters takes 1024 tokens at most (D30): a passage, its task and its answer
        // within these bounds fit in it.
        if (!r.base_model.empty() && !r.teachers.empty() &&
                (r.generation.passage_chars > 1200 || r.generation.max_answer_tokens > 512))
            throw schema_error("master.generation: the examples of a session of adapters take passages of 1200 bytes "
                "and answers of 512 tokens at most");
        return r;
    }

    student_request student_request::from_json(const json& value)
    {
        student_request r;
        strict_object o(value, "student", 12);
        if (o.has("session"))
            r.session = o.token("session", 32, "");
        r.offer.memory_mb = o.integer("memory_mb", 0, 1LL << 30, r.offer.memory_mb);
        r.offer.gpu_mb = o.integer("gpu_mb", 0, 1LL << 30, r.offer.gpu_mb);
        r.offer.tokens_per_second = o.number("tokens_per_second", 0, 1e9, r.offer.tokens_per_second);
        r.training.batch = static_cast<long>(o.integer("batch", 1, 4096, r.training.batch));
        r.training.learning_rate = o.number("learning_rate", 1e-7, 1, r.training.learning_rate);
        o.done();
        return r;
    }

    // ---------------------------------------------------------------------------------------

    struct training_host::installation
    {
        std::string name;
        std::string id;   // the identifier the relay derives from the token: SHA-256 of "installation|" and its hash
        std::unique_ptr<registering_relay> relay;
    };

    training_host::training_host(const host_services& services, const std::string& state_folder)
        : services_(services), folder_(state_folder)
    {
        if (!services_.seal || !services_.open || !services_.connect || !services_.clock || !services_.ws ||
                !services_.j)
            throw std::invalid_argument("training_host: services missing");
        if (!dir_exists(folder_) && !make_dirs(folder_))
            throw std::runtime_error("training_host: the folder of the state cannot be created");
        load_record();
        // The last events of the former runs, which the window shows again (0.10.0); a journal that cannot be read
        // leaves the list empty.
        try
        {
            const std::vector<journal_event> last = services_.j->events(0, 50, std::string(), std::string());
            // An event written before 0.19.0 gets its escapes here; log_text() leaves the others as they are.
            for (auto it = last.rbegin(); it != last.rend(); ++it)
                events_.push_back(iso_time(it->at) + " " + log_text(it->text));
        }
        catch (const std::exception&)
        {
        }
    }

    training_host::~training_host()
    {
        stop();
    }

    void training_host::event(const std::string& told)
    {
        /*
            An event names what came from elsewhere at times (the answer of a relay, the name of a session): it is kept
            as one line of text, its control characters, its bytes outside UTF-8 and its marks of direction written as
            escapes, as the log writes them (0.19.0).
        */
        std::string what = log_text(told);
        // 2 KiB at most, cut where a character starts, so that the events stay bounded in bytes as in number.
        if (what.size() > 2048)
        {
            size_t cut = 2045;
            while (cut > 0 && (static_cast<unsigned char>(what[cut]) & 0xC0) == 0x80)
                --cut;
            what.resize(cut);
            what += "...";
        }
        // The same event in a row of this host is told once: a relay that keeps failing does not fill the list. The
        // events of a former run, which the list shows again, are no event of this one (0.10.0).
        if (what == last_told_)
            return;
        last_told_ = what;
        const long long at = services_.clock();
        events_.push_back(iso_time(at) + " " + what);
        if (events_.size() > 50)
            events_.erase(events_.begin());
        ++events_told_;
        // A journal that refuses its writings keeps the last thousand events waiting, no more; a host whose stop
        // wrote its last events keeps the others for its window alone, the journal perhaps gone.
        if (events_closed_)
            return;
        unsaved_events_.emplace_back(at, what);
        if (unsaved_events_.size() > 1000)
            unsaved_events_.erase(unsaved_events_.begin());
    }

    void training_host::flush_events()
    {
        std::lock_guard<std::mutex> writing(events_flush_m_);
        std::vector<std::pair<long long, std::string>> batch;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            batch.swap(unsaved_events_);
        }
        if (batch.empty())
            return;
        try
        {
            services_.j->add_events(batch, events_kept);
        }
        catch (const std::exception&)
        {
            // Written at the next call, before the events told meanwhile.
            std::lock_guard<std::recursive_mutex> lock(m_);
            batch.insert(batch.end(), unsaved_events_.begin(), unsaved_events_.end());
            unsaved_events_.swap(batch);
            if (unsaved_events_.size() > 1000)
                unsaved_events_.erase(unsaved_events_.begin(),
                    unsaved_events_.begin() + static_cast<std::ptrdiff_t>(unsaved_events_.size() - 1000));
        }
    }

    void training_host::clear_events(const std::string& who)
    {
        std::lock_guard<std::mutex> writing(events_flush_m_);
        /*
            The journal first, and the list it emptied written at once with the event that tells who emptied it: a
            journal that refuses keeps the events as they were, those waiting included (0.10.0). Under m_ throughout,
            so that an event told meanwhile comes after the purge, in the journal and in the list; the lock of the
            journal takes no other.
        */
        std::lock_guard<std::recursive_mutex> lock(m_);
        const long long at = services_.clock();
        const std::string said = "the list of events was emptied by " + who;
        services_.j->transaction([&] {
            services_.j->clear_events();
            services_.j->add_events({{at, said}}, events_kept);
        });
        events_.clear();
        unsaved_events_.clear();
        events_.push_back(iso_time(at) + " " + said);
        last_told_ = said;
        ++events_told_;
    }

    void training_host::check_running() const
    {
        if (stopped_)
            throw std::runtime_error("the roles are stopping: try again in a moment");
    }

    training_host::installation& training_host::role(const std::string& name)
    {
        std::unique_ptr<installation>& slot = name == "master" ? master_role_ : student_role_;
        if (slot)
            return *slot;
        /*
            The token of an installation is drawn once and kept sealed: the relay knows the installation by it. A file
            the disk does not give now is never taken for an absent one (0.9.0): drawn again, the token would make the
            relay forget the installation and its sessions. What needs the role waits, and reads the file again at its
            next attempt.
        */
        const std::string path = join_path(folder_, "installation-" + name + ".token");
        std::string token;
        std::string sealed;
        if (file_exists(path))
        {
            if (!read_file(path, sealed, 1 << 16))
                throw std::runtime_error("the token of the installation cannot be read now");
            token = services_.open(sealed);
        }
        if (token.size() != 64)
        {
            token = to_hex(random_bytes(32));
            if (!write_file_atomic(path, services_.seal(token)))
                throw std::runtime_error("the token of the installation cannot be kept");
        }
        slot.reset(new installation());
        slot->name = name;
        slot->id = to_hex(sha256("installation|" + to_hex(sha256(token)))).substr(0, 32);
        slot->relay.reset(new registering_relay(services_.connect(token)));
        wipe_secret(token);
        // A host that stopped asks the relay nothing more (0.10.0).
        if (stopped_)
            slot->relay->http().cancel();
        return *slot;
    }

    /*
        The identity of the master of this infrastructure. The computer that leads holds its private
        half, drawn once and never sent anywhere; every other computer holds the fingerprint it pinned
        when it was installed and the acts published for it. The record keeps both outside the session,
        so that purging a session leaves the identity of the infrastructure where it was.
    */
    bool training_host::is_master() const
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        return record_["identity"]["private"].as_string().size() > 0;
    }

    std::string training_host::installation_id(const std::string& role_name)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        if (role_name != "master" && role_name != "student")
            throw std::invalid_argument("a role is master or student");
        return role(role_name).id;
    }

    std::string training_host::master_fingerprint() const
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        return record_["identity"]["fingerprint"].as_string();
    }

    identity_state training_host::identity_in_force() const
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        const std::string pinned = record_["identity"]["fingerprint"].as_string();
        if (pinned.empty())
            throw std::runtime_error("this computer holds no master of an infrastructure");
        std::vector<std::string> acts;
        if (record_["identity"]["acts"].is_array())
            for (const json& a : record_["identity"]["acts"].elements())
                acts.push_back(a.as_string());
        return follow_acts(pinned, acts);
    }

    std::string training_host::become_master()
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        const json& kept = record_;
        if (!kept["identity"]["fingerprint"].as_string().empty())
            throw std::runtime_error(is_master() ? "this computer already leads this infrastructure"
                : "this computer follows a master already: it cannot lead one");
        // The identity this computer set aside when it stopped leading comes back (0.9.0): the students that pinned
        // it, and the relay that names it, need nothing. A copy first: the record may grow under a reference to it.
        if (!kept["retired_identity"]["private"].as_string().empty())
        {
            const json before = record_, retired = kept["retired_identity"];
            record_["identity"] = retired;
            record_.erase("retired_identity");
            try
            {
                save_record();
            }
            catch (...)
            {
                record_ = before;
                throw;
            }
            event("this computer leads its infrastructure again (" + record_["identity"]["fingerprint"].as_string() +
                ")");
            return record_["identity"]["fingerprint"].as_string();
        }
        const key_pair identity = key_pair::generate();
        json held = json::object();
        held["private"] = identity.private_pem();
        held["fingerprint"] = fingerprint_of(identity.public_der());
        held["acts"] = json::array();
        record_["identity"] = held;
        save_record();
        event("the identity of the master of this infrastructure is drawn on this computer (" +
            held["fingerprint"].as_string() + ")");
        return held["fingerprint"].as_string();
    }

    void training_host::relinquish_master()
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        if (!is_master())
            throw std::runtime_error("this computer leads no infrastructure");
        const json& held = record_;
        if (held["masters"].size() > 0)
            throw std::runtime_error("the pool of this master holds sessions: purge them before it stops leading");
        // A copy first: the record may grow under a reference to it. A record that cannot be written changes nothing.
        const json before = record_, identity = static_cast<const json&>(record_)["identity"];
        const std::string fingerprint = identity["fingerprint"].as_string();
        record_["retired_identity"] = identity;
        record_.erase("identity");
        // A lead taken again joins its sessions on request first, as a new one does (0.10.0).
        if (static_cast<const json&>(record_)["computer"].is_object())
            record_["computer"].erase("self_student");
        try
        {
            save_record();
        }
        catch (...)
        {
            record_ = before;
            throw;
        }
        event("this computer no longer leads its infrastructure (" + fingerprint + "): its identity stays on it, "
            "for a lead taken again");
    }

    void training_host::pin_master(const std::string& fingerprint, const std::vector<std::string>& acts)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        if (is_master())
            throw std::runtime_error("this computer leads this infrastructure: it follows no master");
        if (fingerprint.size() != 64 ||
                fingerprint.find_first_not_of("0123456789abcdef") != std::string::npos)
            throw std::runtime_error("an identity is named by 64 hexadecimal digits");
        if (acts.size() > 64)
            throw std::runtime_error("more acts than an infrastructure publishes");
        // Read before it is kept: an act out of its form is left out, and a revocation is told now.
        std::vector<std::string> keep;
        for (const std::string& a : acts)
            if (a.size() <= 4096)
                keep.push_back(a);
        const identity_state state = follow_acts(fingerprint, keep);
        json held = json::object();
        held["private"] = std::string();
        held["fingerprint"] = fingerprint;
        json list = json::array();
        for (const std::string& a : keep)
            list.push_back(a);
        held["acts"] = list;
        // What this computer told of the configuration of its master belongs to that master (0.14.0).
        if (record_["identity"]["fingerprint"].as_string() != fingerprint)
            record_.erase("managed_state");
        record_["identity"] = held;
        save_record();
        ensure_computer();
        event(std::string("this computer follows the master ") + state.fingerprint +
            (state.revoked ? ", whose identity is revoked" : "") +
            (state.successions > 0 ? ", after " + std::to_string(state.successions) + " succession(s)" : ""));
    }

    void training_host::save_record()
    {
        std::string plain = record_.dump();
        const bool written = write_file_atomic(join_path(folder_, "host.record"), services_.seal(plain));
        wipe_secret(plain);
        if (!written)
            throw std::runtime_error("the record of the roles cannot be written");
    }

    namespace
    {
        // A name for the window of a master: at most 64 bytes of UTF-8, without control characters.
        std::string computer_label(const std::string& given)
        {
            std::string out;
            for (const char c : given)
                if (static_cast<unsigned char>(c) >= 0x20 && c != 0x7f)
                    out += c;
            if (out.size() > 64)
            {
                size_t end = 64;
                while (end > 0 && (static_cast<unsigned char>(out[end]) & 0xC0) == 0x80)
                    --end;
                out.resize(end);
            }
            return clean_text(out, false) ? out : std::string();
        }

        bool is_fingerprint(const std::string& text)
        {
            return text.size() == 64 && text.find_first_not_of("0123456789abcdef") == std::string::npos;
        }
    }

    void training_host::ensure_computer()
    {
        // The caller holds m_. Drawn once, its private half kept in the record alone: the master of this
        // computer knows it by its fingerprint, whatever the keys of its subscriptions.
        if (!record_["computer"]["private"].as_string().empty())
            return;
        const key_pair identity = key_pair::generate();
        json c = json::object();
        c["private"] = identity.private_pem();
        c["fingerprint"] = fingerprint_of(identity.public_der());
        c["name"] = computer_label(services_.computer_name ? services_.computer_name() : std::string());
        c["available"] = true;
        record_["computer"] = c;
        save_record();
    }

    bool training_host::set_computer(const std::string& name, bool available, bool may_widen)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        const std::string label = computer_label(name);
        if (label != name)
            throw std::runtime_error("a name holds 64 bytes at most, without control characters");
        ensure_computer();
        if (available && !may_widen && !static_cast<const json&>(record_)["computer"]["available"].as_bool(true))
            return false;
        record_["computer"]["name"] = label;
        record_["computer"]["available"] = available;
        // A computer kept out follows no move of its master either.
        if (!available)
        {
            record_.erase("next_session");
            record_.erase("next_session_tries");
        }
        save_record();
        // A computer that takes part again looks for its session at once.
        next_look_at_ = 0;
        event(std::string("this computer is named \"") + label + "\" and " +
            (available ? "takes part on its own in the sessions of its master" : "waits to be asked to join"));
        return true;
    }

    bool training_host::set_available(bool available, bool may_widen)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        ensure_computer();
        const json& kept = record_;
        return set_computer(kept["computer"]["name"].as_string(), available, may_widen);
    }

    void training_host::note_end(const std::string& session, const std::string& reason, bool left)
    {
        /*
            The caller holds m_. Every end of a subscription is noted for the looks of this computer on its
            own. A session that turned it away, or that it left on a failure that may pass (its training
            failing, a checkpoint it could not read, a state it lost, a master silent), is looked at again
            later, less and less often, so that a readmission by its master brings the computer back within
            hours, and a day later for one that let it go for its absences (inactive, D31), whose state a new
            membership downloads again; it is given up after eight times. Every other end sets the session aside
            for good: the administrator left it, the subscription spent its privacy budget or its days, the relay
            or the worker refused it, or the session itself ended. Such a session is joined again on request
            only, so that no look starts a new budget on the same documents.
        */
        static const std::set<std::string> passing = {"excluded", "abandoned", "restore_failed", "out_of_sync",
            "lease_expired", "inactive"};
        // A move of its master sets nothing aside: the master may send the computer back to that session later.
        if (reason == "moved")
            return;
        json& ends = record_["ends"];
        if (!ends.is_object())
            ends = json::object();
        json& e = ends[session];
        const long long count = e["count"].as_int(0) + 1;
        e["count"] = count;
        e["left"] = left || !passing.count(reason) || count >= 8;
        e["until"] = services_.clock() + (reason == "inactive" ? 86400 :
            std::min<long long>(8 * 3600, 900LL << std::min<long long>(count - 1, 5)));
        while (ends.size() > 32)
            ends.items().erase(ends.items().begin());
    }

    void training_host::load_record()
    {
        const std::string path = join_path(folder_, "host.record");
        std::string sealed;
        /*
            The registry of the datasets is always in the record (0.10.0): the members of an object are held in a
            vector, so that a key added at the top of the record later would move the subscription that a caller
            holds a reference to (assign_dataset() from start() or restart_student()).
        */
        record_ = json::object();
        record_["datasets"] = json::object();
        if (!file_exists(path))
            return;
        /*
            A record the disk does not give now, or out of its form, is never taken for an absent one: written over,
            it would lose the identity of the master, the spending of the privacy budgets and the subscription. The
            roles stay off and the service tries again.
        */
        if (!read_file(path, sealed, 1 << 28))
            throw std::runtime_error("the record of the roles cannot be read now");
        std::string plain = services_.open(sealed);
        const json j = json::parse_or_null(plain);
        wipe_secret(plain);
        if (!j.is_object())
            throw schema_error("the record of the roles is out of its form");
        record_ = j;
        if (!static_cast<const json&>(record_)["datasets"].is_object())
            record_["datasets"] = json::object();
        /*
            The single session of a master of a former version becomes the default schema of its pool, under the
            names of its checkpoint and of its orders, which stay; a session ending and purged as before.
        */
        if (record_.contains("master"))
        {
            json m = record_["master"];
            const std::string session = m["session"].as_string();
            record_.erase("master");
            if (!session.empty())
            {
                m["schema"] = m["title"].as_string();
                m["default"] = true;
                m["version"] = 1LL;
                m["lineage"] = session;
                m["checkpoint"] = "master.checkpoint";
                m["orders"] = "master.orders";
                masters()[session] = m;
            }
            try { save_record(); }
            catch (const std::exception&) {}   // written again with the next change
        }
    }

    std::string training_host::secret()
    {
        // The secret of the computer from which the keys of the corpora derive, drawn once and kept sealed; a file the
        // disk does not give now is never taken for an absent one (0.9.0), which would lose every corpus.
        const std::string path = join_path(folder_, "corpus.secret");
        std::string sealed, value;
        if (file_exists(path))
        {
            if (!read_file(path, sealed, 1 << 16))
                throw std::runtime_error("the secret of the corpora cannot be read now");
            value = services_.open(sealed);
        }
        if (value.size() != 32)
        {
            value = random_bytes(32);
            if (!write_file_atomic(path, services_.seal(value)))
                throw std::runtime_error("the secret of the corpora cannot be kept");
        }
        return value;
    }

    std::unique_ptr<workspace_checkpoint_store> training_host::store_for(const std::string& role_name,
        const std::string& session)
    {
        // The master keeps its parts in an area of its own: a student of the same session keeps its own. Each
        // session of the pool of a master has its own record of checkpoint; the one a former version of this
        // component kept for its single session keeps its name.
        const bool master = role_name == "master";
        const std::string area = master ? master_area(session) : session;
        const json& record = record_;   // read only: nothing is added to the record
        const std::string file = master ? record["masters"][session]["checkpoint"].str("master-" + session +
            ".checkpoint") : role_name + ".checkpoint";
        return std::unique_ptr<workspace_checkpoint_store>(new workspace_checkpoint_store(*services_.ws,
            *services_.j, area, join_path(folder_, file), services_.seal, services_.open));
    }

    // ---------------------------------------------------------------------------------------

    std::string training_host::processing() const
    {
        return corpus_processing(services_.pseudalis_version ? services_.pseudalis_version() : std::string());
    }

    void training_host::start()
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        stopped_ = false;
        // The installations a stop cancelled ask nothing more: a start that follows takes new ones (0.10.0).
        for (std::unique_ptr<installation>* r : {&master_role_, &student_role_})
            if (*r && (*r)->relay->http().cancelled())
            {
                if (r == &student_role_ && student_meter_)
                    cancelled_meters_.push_back(std::move(student_meter_));
                // The engines of the sessions not created yet hold the installation retired: their checkpoints give
                // them back on the new one (publish_master()).
                if (r == &master_role_)
                    for (auto& entry : slots_)
                        entry.second->pending.reset();
                cancelled_roles_.push_back(std::move(*r));
            }
        // A removal of everything that a stop or a power loss cut (uninstall()) goes to its end: no role starts over
        // what it removed.
        const json& marked = record_;
        if (marked["uninstalling"].as_bool(false))
        {
            event("uninstall: a removal that a stop cut short goes to its end; no role starts");
            if (!remove_everything())
            {
                // No role runs over a record that still holds what the removal takes away.
                stopped_ = true;
                event("uninstall: the removal stays unfinished until the next start of the service");
            }
            return;
        }
        /*
            The datasets kept between sessions (D15) that a change made while the roles were off reaches: another
            processing, a local policy that would read their documents otherwise, a hold no subscription takes.
        */
        {
            const json& kept = record_;
            if (kept["datasets"].is_object())
            {
                const std::string before = kept["datasets"].dump();
                dataset_registry sets(record_["datasets"]);
                sets.hold_only(kept.contains("student") ? kept["student"]["session"].as_string() : std::string());
                sets.processing(processing());
                sets.purge_unless([&](const json& d) {
                    try
                    {
                        return intersect(services_.policy, master_rules::from_json(d["rules"])).corpus_fingerprint() ==
                            d["corpus"].as_string();
                    }
                    catch (const std::exception&)
                    {
                        return false;
                    }
                });
                if (kept["datasets"].dump() != before)
                    save_record();
            }
        }
        for (const auto& entry : masters().items())
        {
            const std::string& session = entry.first;
            // A session whose purge stopped before its end is purged again by tick(), never restored.
            if (slot(session).runner || entry.second["purging"].as_bool(false))
                continue;
            try
            {
                if (entry.second["created"].as_bool(false) && orphan_master(session))
                    continue;
                if (entry.second["created"].as_bool(false))
                    start_master_runner(session, true);
                else
                    slot(session).publish_retry_at = 0;   // tick() creates the session on the relay
                // A version that a stop left unrecorded: the former version it paused goes on.
                if (entry.second["paused_for_version"].as_bool(false) && !entry.second.contains("superseded"))
                {
                    masters()[session].erase("paused_for_version");
                    if (slot(session).runner)
                        slot(session).runner->resume();
                    save_record();
                }
            }
            catch (const std::exception& e)
            {
                // A restore that fails (a disk or a seal not ready yet) is taken again by tick() a while later.
                if (entry.second["created"].as_bool(false) && !slot(session).runner)
                    slot(session).restore_retry_at = services_.clock() + std::max<long long>(1,
                        services_.restart_seconds);
                event(std::string("master: ") + e.what());
            }
        }
        if (record_.contains("student") && !student_runner_ && !record_["student"].contains("ended"))
        {
            try
            {
                /*
                    A change of the policy that a stop came before (0.10.0): nothing runs yet, so the subscription
                    starts at once under that policy, its corpus read anew from a dataset of it when its documents
                    changed, as restart_student() does.
                */
                json& s = record_["student"];
                const json& held = s;
                /*
                    A policy the service saved that the record does not hold yet, a stop or a power loss between the
                    settings and this record (0.10.0): the subscription takes it now, as apply_policy() does.
                */
                if (held.contains("policy") && !held.contains("leaving") &&
                        local_policy::from_json(held["policy"]).to_json().dump() != services_.policy.to_json().dump())
                    fit_subscription(services_.policy);
                if (held.contains("policy_restart") && !held.contains("leaving"))
                {
                    const json before = record_;
                    const bool reread = held["policy_restart"].as_string() == "corpus";
                    s.erase("policy_restart");
                    try
                    {
                        if (reread)
                        {
                            release_dataset(s);
                            for (const char* name : {"area", "taken_back", "corpus_documents", "corpus_at",
                                    "documents_base"})
                                s.erase(name);
                            assign_dataset(s, local_policy::from_json(s["policy"]));
                        }
                        save_record();
                    }
                    catch (const std::exception&)
                    {
                        record_ = before;
                        throw;
                    }
                }
                start_student(true);
            }
            catch (const std::exception& e)
            {
                // Taken again by tick() a while later.
                restart_student_at_ = services_.clock() + services_.restart_seconds;
                event(std::string("student: ") + e.what());
            }
        }
    }

    void training_host::stop()
    {
        std::vector<std::unique_ptr<master_runner>> masters_stopping;
        std::unique_ptr<student_runner> student;
        std::unique_ptr<student_generation> generation;
        std::shared_ptr<student_corpus> corpus;
        bool first = false;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            first = !stopped_;
            stopped_ = true;
            /*
                The requests of both installations end first, whatever their thread (0.10.0): those of the runners,
                which take them again from their checkpoints at the next start, and those of the ticks and of the
                window. The host never asks the relay again; the other requests of the process go on.
            */
            for (installation* i : {master_role_.get(), student_role_.get()})
                if (i && i->relay)
                    i->relay->http().cancel();
            for (auto& entry : slots_)
                if (entry.second->runner)
                    masters_stopping.push_back(std::move(entry.second->runner));
            student.swap(student_runner_);
            generation.swap(generation_);
            corpus = corpus_;
        }
        // The generation ends at its next question, its teacher given back; an inventory under way ends at its next
        // document, and a feed with it: a host started later makes a corpus of its own. The runners stop outside the
        // lock: a request of the window does not wait for their threads.
        if (generation)
            generation->stop();
        generation.reset();
        if (corpus)
            corpus->cancel();
        // The runners are told to stop together, then waited for one by one (0.10.0).
        for (std::unique_ptr<master_runner>& master : masters_stopping)
            master->request_stop();
        for (std::unique_ptr<master_runner>& master : masters_stopping)
            master->stop();
        if (student)
            student->stop();
        // The work under way outside the lock ends before the host is left, writing nothing once it sees the stop.
        while (true)
        {
            {
                std::lock_guard<std::recursive_mutex> lock(m_);
                bool busy = finishing_;
                for (const auto& entry : slots_)
                    busy = busy || entry.second->publishing || entry.second->closing;
                if (!busy)
                {
                    // The last update the runner sealed before it stopped reaches the journal with the events of
                    // the stop (0.12.0).
                    if (student)
                    {
                        try
                        {
                            tell_upload(*student);
                        }
                        catch (const std::exception&)
                        {
                        }
                    }
                    // The count of the day of the student, its runner stopped, reaches the record whole at the
                    // first stop, an uninstallation removing the record after it; a record that cannot be written
                    // keeps the count of its last writing, and the stop goes on.
                    if (first)
                    {
                        try
                        {
                            meter_transfer(true);
                        }
                        catch (const std::exception&)
                        {
                        }
                    }
                    break;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        // The events of the first stop reach the journal, and no later event does: the destructor of a host that
        // outlives its journal writes nothing (0.10.0).
        if (first)
        {
            flush_events();
            std::lock_guard<std::recursive_mutex> lock(m_);
            events_closed_ = true;
            unsaved_events_.clear();
        }
    }

    training_host::master_slot& training_host::slot(const std::string& session)
    {
        std::unique_ptr<master_slot>& s = slots_[session];
        if (!s)
            s.reset(new master_slot());
        return *s;
    }

    json& training_host::masters()
    {
        json& m = record_["masters"];
        if (!m.is_object())
            m = json::object();
        return m;
    }

    std::string training_host::current_of(const std::string& lineage)
    {
        // The version of the schema that runs: created on the relay and not ended, as the last tick read it,
        // neither replaced nor destroyed. A computer is sent to no session that cannot take it.
        const json& record = record_;
        for (const auto& entry : record["masters"].items())
        {
            const json& m = entry.second;
            if (m["lineage"].str(entry.first) != lineage || m.contains("superseded") || m["destroyed"].as_bool(false) ||
                    !m["created"].as_bool(false) || m["closed"].as_bool(false))
                continue;
            const auto s = slots_.find(entry.first);
            if (s != slots_.end() && s->second->runner && !s->second->ended)
                return entry.first;
        }
        return std::string();
    }

    bool training_host::lineage_alive(const std::string& lineage)
    {
        // A schema remains while one of its versions does, ended or not: its master may open the next one from it.
        const json& record = record_;
        for (const auto& entry : record["masters"].items())
            if (entry.second["lineage"].str(entry.first) == lineage && !entry.second["destroyed"].as_bool(false))
                return true;
        return false;
    }

    std::string training_host::session_named(const std::string& named)
    {
        if (!named.empty())
        {
            if (!masters().contains(named))
                throw std::runtime_error("this master holds no session " + readable(named, 32));
            return named;
        }
        // The current session of the default schema, or else the one session this master holds.
        for (const auto& entry : masters().items())
            if (entry.second["default"].as_bool(false) && !entry.second.contains("superseded"))
                return entry.first;
        if (masters().size() == 1)
            return masters().items().begin()->first;
        throw std::runtime_error("no session of a master runs here");
    }

    bool training_host::orphan_master(const std::string& session)
    {
        master_slot& s = slot(session);
        const json& kept = record_;
        if (s.runner || s.pending ||
                !gone_from(folder_, kept["masters"][session]["checkpoint"].str("master-" + session + ".checkpoint")))
            return false;
        json& m = masters()[session];
        m["purging"] = true;
        m["purge_alone"] = false;
        save_record();
        event("master: session " + session + " has no checkpoint left; it is closed on the relay and purged");
        return true;
    }

    void training_host::start_master_runner(const std::string& session, bool resume)
    {
        const json& m = masters()[session];
        installation& r = role("master");
        master_slot& s = slot(session);
        if (!s.store)
            s.store = store_for("master", session);
        std::unique_ptr<master_engine> engine;
        if (s.pending)
            engine.swap(s.pending);
        else
            engine = master_engine::restore(*r.relay, *s.store);
        /*
            A session of a form of its architecture that this release builds otherwise (a master of an earlier
            release, 0.13.0): the shapes of the parameters of its checkpoint, or the fingerprint its record kept,
            differ from those of this release. Its state fits no network of this program, nor of a student of this
            release: the session is dissolved, its students told, and its administrator opens a new one.
        */
        const std::string architecture = m["architecture"].as_string();
        bool other_form = false;
        if (architecture != "adapters" && find_architecture(architecture) && !engine->finished() &&
                m["release"].as_string() != ALBIREO_TRAINING_VERSION)
        {
            /*
                Once per release: a session the record marks checked under this release builds no network for it.
                A check that fails, its network not built for lack of memory for instance, leaves the session as it
                is and comes back at the next start.
            */
            try
            {
                // A record without a fingerprint published a description that no student of this release takes.
                const dlib::parameter_layout current = layout_of(architecture);
                other_form = !(engine->layout() == current) || !m.contains("fingerprint") ||
                    m["fingerprint"].as_string() != local_architecture_fingerprint(architecture);
                if (!other_form)
                {
                    masters()[session]["release"] = std::string(ALBIREO_TRAINING_VERSION);
                    try { save_record(); }
                    catch (const std::exception&) {}
                }
            }
            catch (const std::exception& e)
            {
                event("master: the form of session " + session + " cannot be checked now (" + e.what() +
                    "); it is checked again at the next start");
            }
        }
        // The computers its administrator turned away, as the record of this master holds them, with those the
        // engine turned away for harmful updates (D31) before a stop kept them from the record.
        if (keep_contribution_bars(session, engine->contribution_bars()))
        {
            // A record that cannot be written now is written at its next change; the checkpoint keeps the bars.
            try
            {
                save_record();
            }
            catch (const std::exception&)
            {
            }
        }
        const json& students = record_["students"];
        const std::set<std::string> barred = engine->barred();
        for (const std::string& identity : barred)
            if (!students[identity]["excluded"].as_bool(false))
                engine->unbar(identity);
        for (const auto& known : students.items())
            if (known.second["excluded"].as_bool(false))
                engine->bar(known.first);
        master_session ms;
        ms.seed = static_cast<unsigned long>(services_.clock());
        ms.poll_seconds = services_.master_poll_seconds;
        ms.retry_seconds = services_.retry_seconds;
        ms.orders_path = join_path(folder_, m["orders"].str("master-" + session + ".orders"));
        // The configuration of the students the engine holds, below the one of the record when a change reached
        // the record and not this session (0.14.0).
        const long long managed_held = engine->managed()["revision"].as_int(0);
        s.runner.reset(new master_runner(std::move(engine), *s.store, ms, services_.clock));
        {
            const json& kept = record_;
            if (!other_form && kept["managed"].is_object() && kept["managed"]["revision"].as_int() > managed_held)
            {
                try
                {
                    s.runner->set_managed(kept["managed"]);
                }
                catch (const std::exception& e)
                {
                    event("master: session " + session + " does not take the configuration of the students now (" +
                        e.what() + "); it receives it at its next start");
                }
            }
        }
        if (other_form)
        {
            // An order the disk does not take leaves no runner, so that the restore is taken again later.
            try
            {
                s.runner->dissolve("master_stopped");
            }
            catch (const std::exception&)
            {
                s.runner.reset();
                throw;
            }
            s.dissolving = true;
            event("master: session " + session + " trains a form of " + architecture + " that this release builds "
                "otherwise; it is dissolved, its students told, and its administrator opens a new session");
        }
        s.runner->start();
        if (resume && !other_form)
            event("master: session " + session + " resumed from its checkpoint");
    }

    void training_host::publish_master(const std::string& session)
    {
        std::string lookup, description, join_key, grant, published_fingerprint;
        bool sent_before = false;
        installation* r = nullptr;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            if (stopped_ || !masters().contains(session))
                return;
            master_slot& s = slot(session);
            const json& m = masters()[session];
            // A schema destroyed before its session reached the relay is purged, never created.
            if (s.publishing || m["created"].as_bool(false) || m.contains("create_error") ||
                    m["destroyed"].as_bool(false))
                return;
            try
            {
                r = &role("master");
            }
            catch (const std::exception& e)
            {
                // The installation that the disk does not give now: the creation waits a minute, told once a try.
                s.publish_retry_at = services_.clock() + 60;
                event("master: session " + session + " waits for the installation of the master (" + e.what() + ")");
                throw;
            }
            if (!s.store)
                s.store = store_for("master", session);
            if (!s.pending)
            {
                if (!s.store->exists())
                {
                    /*
                        The creation stopped before the first checkpoint: nothing of it reached the relay. The parts
                        its checkpoint may have written before the stop go with the next purge of the leftovers
                        (0.9.0), rather than holding room of the workspace for good.
                    */
                    event("master: the creation of session " + session + " stopped before its checkpoint; nothing "
                        "to resume");
                    release_former(session);
                    masters().erase(session);
                    const std::string area = master_area(session);
                    json& leftovers = record_["leftover_areas"];
                    if (!leftovers.is_array())
                        leftovers = json::array();
                    bool listed = false;
                    for (const json& a : leftovers.elements())
                        listed = listed || a.as_string() == area;
                    if (!listed && area_name(area))
                        leftovers.push_back(area);
                    leftovers_retry_at_ = services_.clock();
                    save_record();
                    slots_.erase(session);
                    return;
                }
                try
                {
                    s.pending = master_engine::restore(*r->relay, *s.store);
                }
                catch (const schema_error& e)
                {
                    // A checkpoint out of its form never reaches the relay: refused as the relay would refuse it,
                    // and a version gives its schema back.
                    masters()[session]["create_error"] = std::string("the checkpoint of the session cannot be "
                        "read: ") + e.what();
                    release_former(session);
                    save_record();
                    event("master: the checkpoint of session " + session + " cannot be read (" + e.what() +
                        "); purge it");
                    return;
                }
                catch (const std::exception& e)
                {
                    s.publish_retry_at = services_.clock() + 60;
                    event("master: session " + session + " waits for its checkpoint (" + e.what() + ")");
                    return;
                }
            }
            // A creation cut short is made again under the same name; a name the relay holds already is ours.
            const infrastructure_keys keys =
                derive_infrastructure_keys(record_["identity"]["fingerprint"].as_string());
            // A master taken up from its checkpoint describes its session with the identity of the
            // infrastructure, which the record holds and a checkpoint never carries.
            s.pending->set_identity(record_["identity"]["private"].as_string());
            session_description d;
            d.title = m["title"].as_string();
            d.objective = m["objective"].str("foundation");
            d.architecture = m["architecture"].as_string();
            if (m.contains("base_model"))
            {
                d.base_model = m["base_model"];
                d.adapters = m["adapters"];
            }
            else if (find_architecture(d.architecture))
            {
                // The fingerprint of the architecture on the layout of the engine, which a student compares with
                // its own before it subscribes, and the record keeps for the restores of the session (0.13.0). An
                // architecture this build lacks keeps the fingerprint of the layout alone, which no student of
                // this release takes.
                d.fingerprint = architecture_fingerprint(d.architecture, s.pending->layout());
            }
            published_fingerprint = d.fingerprint;
            json schema = json::object();
            schema["name"] = m["schema"].str(m["title"].as_string());
            schema["default"] = m["default"].as_bool(false);
            schema["version"] = m["version"].as_int(1);
            schema["lineage"] = m["lineage"].str(session);
            // The reset of the datasets its students keep (D15), written only once one was asked.
            if (m["data_epoch"].as_int(0) > 0)
                schema["data_epoch"] = m["data_epoch"].as_int(0);
            d.schema = schema;
            if (m.contains("distillation"))
                d.distillation = m["distillation"];
            description = s.pending->description(d);
            lookup = keys.lookup_id;
            join_key = keys.join_key;
            grant = m["grant"].as_string();
            /*
                Whether a request of creation left already (0.9.0), marked on the disk before the first one: the relay
                checks the grant before the name, so that a refusal of a later request does not tell that the session
                was never created, its answer lost on the way.
            */
            sent_before = m["create_sent"].as_bool(false);
            if (!sent_before)
            {
                // The mark is held only once on the disk: a record that cannot be written sends nothing, and the
                // creation waits a minute, told once a try.
                masters()[session]["create_sent"] = true;
                if (!d.fingerprint.empty())
                {
                    masters()[session]["fingerprint"] = d.fingerprint;
                    masters()[session]["release"] = std::string(ALBIREO_TRAINING_VERSION);
                }
                try
                {
                    save_record();
                }
                catch (const std::exception& e)
                {
                    masters()[session].erase("create_sent");
                    masters()[session].erase("fingerprint");
                    masters()[session].erase("release");
                    s.publish_retry_at = services_.clock() + 60;
                    event("master: session " + session + " waits for its record (" + e.what() + ")");
                    throw;
                }
            }
            s.publishing = true;
        }
        // Whether the relay holds the session from an earlier request already, whose description it keeps.
        bool held_already = false;
        try
        {
            r->relay->with_registration([&] {
                return r->relay->http().create_session(lookup, description, session, join_key, grant);
            });
        }
        catch (const relay_failure& f)
        {
            held_already = f.status() == 409 && f.code() == "id";
            if (!held_already)
            {
                {
                    std::lock_guard<std::recursive_mutex> lock(m_);
                    slot(session).publishing = false;
                    if (stopped_ || !masters().contains(session))
                        throw std::runtime_error("the roles are stopping: try again in a moment");
                    /*
                        The relay refuses a grant, or an infrastructure its line masters does not name, before it writes
                        anything: a session whose first request is so refused goes whole, and the administrator creates
                        it again once the grant or the settings of the relay serve, with no purge (0.9.0). A later
                        request may follow one that the relay took, its answer lost: that session waits for its purge,
                        which closes it on the relay. Its files go outside the lock, the slot marked meanwhile
                        (withdraw_master(), 0.10.0).
                    */
                    const bool withdrawn = !sent_before && f.status() == 403 &&
                        (f.code() == "grant" || f.code() == "infrastructure");
                    if (withdrawn)
                        slot(session).publishing = true;
                    else if (!f.transient() && !f.full())
                    {
                        // Another refusal stays: the administrator purges the session, then creates another; a version
                        // refused gives its schema back to the version it was to replace.
                        masters()[session]["create_error"] = std::string(f.what());
                        release_former(session);
                        save_record();
                        event(std::string("master: the relay refused the session (") + f.what() + "); purge it");
                        throw std::runtime_error(std::string("the relay refused the session (") + f.what() +
                            "): purge it, then create another");
                    }
                    else
                    {
                        slot(session).publish_retry_at = services_.clock() + 60;
                        event(std::string("master: the relay did not create the session yet (") + f.what() + ")");
                        throw std::runtime_error(std::string("the relay did not answer (") + f.what() +
                            "): the session is created as soon as it does");
                    }
                }
                withdraw_master(session);
                std::lock_guard<std::recursive_mutex> lock(m_);
                event(std::string("master: the relay refused the session (") + f.what() + "); it is withdrawn");
                throw std::runtime_error(std::string("the relay refused the session (") + f.what() + ")");
            }
        }
        catch (const std::exception& e)
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            slot(session).publishing = false;
            slot(session).publish_retry_at = services_.clock() + 60;
            event(std::string("master: the relay did not create the session yet (") + e.what() + ")");
            throw std::runtime_error(std::string("the relay did not answer (") + e.what() +
                "): the session is created as soon as it does");
        }
        std::lock_guard<std::recursive_mutex> lock(m_);
        slot(session).publishing = false;
        if (stopped_ || !masters().contains(session))
            return;
        masters()[session]["created"] = true;
        masters()[session].erase("grant");
        masters()[session].erase("create_sent");
        /*
            The description the relay took now, which a release changed since an earlier request may have changed:
            the record keeps its fingerprint, a session the relay held already keeping the one of its first request.
            The release of the record stays the one of that first request, so that a checkpoint written under an
            earlier release is checked once by start_master_runner().
        */
        if (!held_already && !published_fingerprint.empty())
            masters()[session]["fingerprint"] = published_fingerprint;
        // The version runs: the former one it paused stays paused, its members moving to the version.
        for (auto& entry : masters().items())
        {
            const json& former = entry.second;
            if (former["superseded"].as_string() == session)
                entry.second.erase("paused_for_version");
        }
        save_record();
        event("master: session " + session + " created on the relay");
        try
        {
            start_master_runner(session, false);
        }
        catch (const std::exception& e)
        {
            // Taken again by tick_master() a while later, as a restore that failed at the start of the roles.
            if (!slot(session).runner)
                slot(session).restore_retry_at = services_.clock() + std::max<long long>(1, services_.restart_seconds);
            event(std::string("master: ") + e.what());
            return;
        }
        // A schema destroyed while its session was being created ends at once.
        const json& record = record_;
        if (record["masters"][session]["destroyed"].as_bool(false) && slot(session).runner)
        {
            slot(session).runner->dissolve("master_stopped");
            slot(session).dissolving = true;
        }
    }

    void training_host::withdraw_master(const std::string& session)
    {
        /*
            The caller holds no lock and marked the slot publishing, so that no tick, purge, version or restore takes
            it meanwhile (0.10.0). The files go before the record, outside the lock as purge_master() purges, the
            corpora of Pseudalis with them: a stop between them leaves a session whose checkpoint is gone and that
            publish_master() drops at the next start, never files that no record names.
        */
        std::string area, orders;
        std::unique_ptr<workspace_checkpoint_store> store;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            master_slot& s = slot(session);
            try
            {
                area = master_area(session);
                const json& record = record_;
                orders = record["masters"][session]["orders"].str("master-" + session + ".orders");
                s.pending.reset();
                store = s.store ? std::move(s.store) : store_for("master", session);
            }
            catch (...)
            {
                s.publishing = false;
                throw;
            }
        }
        bool left = false;
        std::string kept;
        try
        {
            store->erase();
            remove_file(join_path(folder_, orders));
            if (services_.purge)
                services_.purge(area);
            left = services_.j != nullptr && !services_.j->files(area).empty();
        }
        catch (const std::exception& e)
        {
            left = true;
            kept = e.what();
        }
        store.reset();
        std::lock_guard<std::recursive_mutex> lock(m_);
        if (left && !kept.empty())
            event(std::string("master: files of session ") + session + " stay to purge (" + kept + ")");
        release_former(session);
        masters().erase(session);
        slots_.erase(session);
        if (left)
            leave_for_later(area);
        save_record();
    }

    void training_host::clear_version_mark(const std::string& session)
    {
        /*
            The caller holds m_. The mark of a pause a version under way asked, which start() and release_former()
            would undo: gone from the disk before the decision that replaces it, and kept when the record cannot be
            written, so that nothing is decided that the record does not hold.
        */
        // Written in any case: a mark a failed write left on the disk goes with this write too.
        const bool held = masters()[session].erase("paused_for_version");
        try
        {
            save_record();
        }
        catch (...)
        {
            if (held)
                masters()[session]["paused_for_version"] = true;
            throw;
        }
    }

    void training_host::release_former(const std::string& version)
    {
        /*
            The caller holds m_. A version that never ran, refused by the relay or purged before it reached it,
            gives its schema back to the version it was to replace: that one goes on, resumed when the version
            paused it, and the pool never holds a schema without a version that may run.
        */
        for (auto& entry : masters().items())
        {
            const json& former = entry.second;
            if (former["superseded"].as_string() != version)
                continue;
            const bool paused_here = former["paused_for_version"].as_bool(false);
            entry.second.erase("superseded");
            entry.second.erase("paused_for_version");
            master_slot& s = slot(entry.first);
            s.dissolving = false;
            if (paused_here && s.runner)
            {
                try
                {
                    s.runner->resume();
                }
                catch (const std::exception& e)
                {
                    event(std::string("master: the former version stays paused (") + e.what() + "): resume it");
                }
            }
            event("master: version " + version + " did not reach the relay; session " + entry.first +
                " is the current version of its schema again" + (paused_here ? ", resumed" : ""));
        }
    }

    void training_host::check_generated_bytes()
    {
        // The sealed bytes of the batches, a little above their texts: a sixteenth more is taken.
        if (!services_.generated_bytes)
            return;
        const long long held = services_.generated_bytes();
        if (held > max_master_data_bytes + (max_master_data_bytes >> 4))
            throw std::runtime_error("the dialogues of this computer hold " + std::to_string(held >> 20) +
                " MiB, beyond the " + std::to_string(max_master_data_bytes >> 20) + " MiB a session carries");
    }

    json training_host::create_session(const master_request& req)
    {
        json schema = json::object();
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            check_running();
            if (!is_master())
                throw std::runtime_error("this computer holds no identity of a master: it joins sessions, it leads "
                    "none");
            /*
                The first session of the pool opens its default schema, which the computers of the pool join
                unless their master assigns them elsewhere; every other session opens a schema of its own name
                beside it. The default schema pauses and ends, and never goes but purged.
            */
            bool has_default = false;
            const std::string name = req.schema.empty() ? req.title : req.schema;
            for (const auto& entry : masters().items())
            {
                if (entry.second["destroyed"].as_bool(false) || entry.second.contains("superseded"))
                    continue;
                if (entry.second["default"].as_bool(false))
                    has_default = true;
                if (entry.second["schema"].as_string() == name)
                    throw std::runtime_error("the pool holds a schema of that name already: give the new one "
                        "another name, or open a version of it");
            }
            if (has_default && req.schema.empty())
                throw std::runtime_error("the pool has its default schema: name the schema this session opens");
            schema["name"] = name;
            schema["default"] = !has_default;
            schema["version"] = 1LL;
        }
        return open_session(req, schema, nullptr, nullptr);
    }

    json training_host::new_version(const std::string& named, const master_request& req, bool reset_data)
    {
        std::vector<float> state;
        std::string tokenizer, session, base_digest;
        json schema = json::object();
        bool paused_here = false;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            check_running();
            session = session_named(named);
            const json& m = masters()[session];
            if (m.contains("superseded"))
                throw std::runtime_error("a later version of this schema runs already: open the next one from it");
            if (m["destroyed"].as_bool(false))
                throw std::runtime_error("this schema is destroyed");
            if (!req.start_from.empty())
                throw std::runtime_error("a version starts from the state its schema reached, and takes up no export");
            // Refused before the former version pauses: a version keeps the tokenizer of its schema (0.11.0).
            if (!req.tokenizer_folder.empty())
                throw std::runtime_error("a version of a schema keeps the tokenizer of its schema: no folder trains "
                    "another one");
            // The architecture, or the model of a session of adapters, stays that of the schema: the state goes on.
            if (m.contains("base_model"))
            {
                if (req.base_model != m["base_model"]["id"].as_string())
                    throw std::runtime_error("a version of a schema of adapters fine-tunes the same model of Albireo");
            }
            else if (!req.base_model.empty() || req.architecture != m["architecture"].as_string())
                throw std::runtime_error("a version of a schema keeps its architecture, " +
                    m["architecture"].as_string());
            master_slot& s = slot(session);
            if (!s.runner)
                throw std::runtime_error("the session of this schema has not reached the relay yet");
            state = s.runner->state();
            tokenizer = s.runner->tokenizer();
            if (state.empty())
                throw std::runtime_error("the state of this schema is not known yet");
            schema["name"] = m["schema"].as_string();
            schema["default"] = m["default"].as_bool(false);
            schema["version"] = m["version"].as_int(1) + 1;
            schema["lineage"] = m["lineage"].str(session);
            /*
                The reset of the datasets the students keep for the schema (D15): a version that asks for it has
                them read their documents anew. Written only once one was asked, so that the students of an earlier
                release still take a description that asks none.
            */
            const long long epoch = m["data_epoch"].as_int(0) + (reset_data ? 1 : 0);
            if (epoch > 0)
                schema["data_epoch"] = epoch;
            base_digest = m["base_model"]["digest"].as_string();
            /*
                The version starts from the state the schema accepted last: the round under way of the former
                version, which pauses once that round ends, is not handed on. The pause keeps a later round of the
                former version from being lost, and the former version goes on if the version does not open or
                the relay refuses it (release_former()).
            */
            if (!s.runner->pause_asked())
            {
                // Recorded before the pause, so that a stop meanwhile leaves the former version to start() to resume.
                masters()[session]["paused_for_version"] = true;
                try
                {
                    save_record();
                }
                catch (...)
                {
                    // Not on the disk: the mark goes from memory alone.
                    masters()[session].erase("paused_for_version");
                    throw;
                }
                try
                {
                    s.runner->pause();
                }
                catch (...)
                {
                    // The error of the orders is the one told. A mark that cannot be cleared now goes with the next
                    // pause or resume of the administrator, or at the next start().
                    try { clear_version_mark(session); }
                    catch (const std::exception&) {}
                    throw;
                }
                paused_here = true;
            }
        }
        json out;
        try
        {
            out = open_session(req, schema, &state, &tokenizer, session, base_digest);
        }
        catch (...)
        {
            // A version recorded, which the relay has not created yet, keeps the former one paused.
            std::lock_guard<std::recursive_mutex> lock(m_);
            const json& record = record_;
            // The version never recorded, or released since: the former goes on once, unless release_former()
            // resumed it already, which cleared the mark.
            if (paused_here && !stopped_ && masters().contains(session) &&
                    !record["masters"][session].contains("superseded") &&
                    record["masters"][session]["paused_for_version"].as_bool(false))
            {
                masters()[session].erase("paused_for_version");
                try { save_record(); }
                catch (const std::exception&) {}   // written again with the next change
                try
                {
                    if (slot(session).runner)
                        slot(session).runner->resume();
                }
                catch (const std::exception& e)
                {
                    event(std::string("master: the former version stays paused (") + e.what() + "): resume it");
                }
            }
            throw;
        }
        std::lock_guard<std::recursive_mutex> lock(m_);
        // The members of the version it replaces move to it once it runs (reconcile_pool()), then the former
        // version ends, its state going on in the new one.
        event("master: version " + std::to_string(schema["version"].as_int(2)) + " of the schema \"" +
            schema["name"].as_string() + "\" opened; its members move to it once it runs");
        return out;
    }

    void training_host::assign(const std::string& identity, const std::string& named)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        if (!is_fingerprint(identity))
            throw std::runtime_error("a computer is named by the fingerprint of its identity");
        const std::string session = session_named(named);
        // Copies: the record grows below.
        const std::string lineage = masters()[session]["lineage"].str(session);
        const std::string schema_name = masters()[session]["schema"].as_string();
        if (masters()[session]["destroyed"].as_bool(false))
            throw std::runtime_error("this schema is destroyed");
        // A computer of the pool, or one whose request waits in a session of this master, and its keys there.
        std::string name;
        std::vector<std::string> keys;
        bool known = record_["students"].contains(identity);
        for (const auto& entry : slots_)
            if (entry.second->runner)
            {
                const master_runner::status st = entry.second->runner->snapshot();
                for (const subscription_request& q : st.pending)
                    if (q.identity == identity)
                    {
                        known = true;
                        name = q.name;
                        keys.push_back(q.key_id);
                    }
                for (const master_engine::member_state& m : st.pool)
                    if (m.identity == identity)
                        keys.push_back(m.key_id);
            }
        if (!known)
            throw std::runtime_error("this master knows no computer of that fingerprint");
        // An assignment of the administrator moves the computer at once, whatever moves the pool asked lately.
        for (auto it = moved_at_.begin(); it != moved_at_.end();)
            it = it->first.compare(0, identity.size() + 1, identity + "|") == 0 ? moved_at_.erase(it) : std::next(it);
        for (const std::string& key : keys)
        {
            moved_at_.erase("move|" + key);
            moved_at_.erase("accept|" + key);
        }
        json& student = record_["students"][identity];
        if (student["excluded"].as_bool(false))
            throw std::runtime_error("this computer is excluded: readmit it first");
        if (!student.contains("first"))
        {
            student["first"] = services_.clock();
            student["excluded"] = false;
            student["name"] = name;
        }
        student["assigned"] = true;
        student["schema"] = lineage;
        student["schema_since"] = services_.clock();
        save_record();
        reconcile_pool();
        event("master: computer " + identity.substr(0, 16) + " assigned to the schema \"" + schema_name + "\"");
    }

    void training_host::destroy_schema(const std::string& named)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        const std::string session = session_named(named);
        if (masters()[session]["default"].as_bool(false))
            throw std::runtime_error("the default schema of the pool pauses, and is never destroyed");
        if (masters()[session]["destroyed"].as_bool(false))
            throw std::runtime_error("this schema is destroyed already");
        // Copies: the record changes below, and comes back as it was when it cannot be written.
        const std::string lineage = masters()[session]["lineage"].str(session);
        const std::string schema_name = masters()[session]["schema"].as_string();
        const json before = record_;
        json& students = record_["students"];
        if (!students.is_object())
            students = json::object();
        // Its computers join the default schema a day later, unless their master assigns them elsewhere first.
        std::string fallback;
        for (const auto& entry : masters().items())
            if (entry.second["default"].as_bool(false) && !entry.second.contains("superseded"))
                fallback = entry.second["lineage"].str(entry.first);
        for (auto& known : students.items())
            if (known.second["schema"].as_string() == lineage)
            {
                if (fallback.empty())
                    known.second.erase("schema");
                else
                    known.second["schema"] = fallback;
                known.second["schema_since"] = services_.clock() + 86400;
            }
        /*
            Every version of the schema ends: its members stop and purge what they produced for it. The record says so
            before any runner is told (0.9.0): a cut of the power between the two leaves a schema destroyed whose
            sessions end at the next start, never sessions ended under a schema that is not.
        */
        std::vector<std::string> ending;
        for (auto& entry : masters().items())
            if (entry.second["lineage"].str(entry.first) == lineage)
            {
                entry.second["destroyed"] = true;
                ending.push_back(entry.first);
            }
        try
        {
            save_record();
        }
        catch (...)
        {
            record_ = before;
            throw;
        }
        for (const std::string& version : ending)
        {
            master_slot& s = slot(version);
            if (s.runner && !s.runner->snapshot().ended)
            {
                s.runner->dissolve("master_stopped");
                s.dissolving = true;
            }
        }
        event("master: the schema \"" + schema_name + "\" is destroyed; its computers join the default schema in a "
            "day");
    }

    void training_host::reconcile_pool(const std::map<std::string, master_runner::status>* snapshots)
    {
        /*
            The caller holds m_. The assignments of the pool decide each request and each member: a request of a
            computer assigned to a schema that runs is accepted there, or moved there from another session; a
            computer its master admitted before and that no running schema takes, its schema left, destroyed or
            ended, is accepted by the default schema after a day of waiting; a computer its master never admitted
            waits for its decision, whatever the time, since anyone holding the published fingerprint may ask. A
            member assigned to another schema, or to a later version of its own, is moved there. A move asked is
            not asked again for a day: a computer whose policy refuses the version it was sent to comes back to
            the default schema and waits there for its master. A request waiting in a version replaced since is
            sent to the version that runs.
        */
        const json& record = record_;
        if (record["masters"].size() == 0)
            return;
        const long long now = services_.clock();
        // What the record says of each computer, copied once: the requests and members of every session are
        // looked up there without walking the record for each of them.
        struct known_computer
        {
            bool excluded = false, admitted = false;
            std::string schema;
            long long since = 0;
        };
        std::map<std::string, known_computer> known;
        for (const auto& k : record["students"].items())
        {
            known_computer c;
            c.excluded = k.second["excluded"].as_bool(false);
            c.admitted = k.second["assigned"].as_bool(false);
            c.schema = k.second["schema"].as_string();
            c.since = k.second["schema_since"].as_int(0);
            known.emplace(k.first, c);
        }
        const auto recently = [&](const std::string& what) {
            const auto it = moved_at_.find(what);
            return it != moved_at_.end() && now - it->second < 86400;
        };
        // An order the runner cannot keep (its file of orders cannot be written) is asked again at the next tick;
        // the rest of the pool goes on.
        bool told = false;
        const auto order = [&](const std::function<void()>& f) {
            try
            {
                f();
                return true;
            }
            catch (const std::exception& e)
            {
                if (!told)
                    event(std::string("master: an assignment of the pool waits (") + e.what() + ")");
                told = true;
                return false;
            }
        };
        std::set<std::string> waiting;
        for (auto& entry : slots_)
        {
            const std::string session = entry.first;
            master_slot& s = *entry.second;
            // The orders of a tick for one session, each written to its file of orders: the rest come next ticks.
            int orders_left = 32;
            if (!s.runner || !record["masters"].contains(session))
                continue;
            master_runner::status taken;
            const master_runner::status* st = nullptr;
            if (snapshots)
            {
                const auto found = snapshots->find(session);
                if (found != snapshots->end())
                    st = &found->second;
            }
            if (!st)
            {
                taken = s.runner->snapshot();
                st = &taken;
            }
            if (st->ended)
                continue;
            const json& m = record["masters"][session];
            const std::string lineage = m["lineage"].str(session);
            const bool superseded = m.contains("superseded");
            const bool is_default = m["default"].as_bool(false) && !superseded && !m["destroyed"].as_bool(false);
            for (const subscription_request& q : st->pending)
            {
                waiting.insert(q.key_id);
                const long long first = waiting_since_.emplace(q.key_id, now).first->second;
                const auto c = known.find(q.identity);
                const bool admitted = c != known.end() && c->second.admitted && !c->second.excluded;
                if (c != known.end() && c->second.excluded)
                    continue;
                const std::string target = admitted && !c->second.schema.empty() ? current_of(c->second.schema) :
                    std::string();
                if (orders_left <= 0)
                    continue;
                if (!target.empty())
                {
                    if (c->second.since > now)
                        continue;
                    if (target == session)
                    {
                        if (!recently("accept|" + q.key_id) && --orders_left >= 0 &&
                                order([&] { s.runner->accept(q.key_id); }))
                            moved_at_["accept|" + q.key_id] = now;
                    }
                    else if (!recently(q.identity + "|" + target) && --orders_left >= 0 &&
                             order([&] { s.runner->move(q.key_id, target); }))
                        moved_at_[q.identity + "|" + target] = now;
                }
                else if (admitted && is_default && now - first >= 86400 && c->second.since <= now)
                {
                    if (!recently("accept|" + q.key_id) && --orders_left >= 0 &&
                            order([&] { s.runner->accept(q.key_id); }))
                    {
                        moved_at_["accept|" + q.key_id] = now;
                        event("master: computer " + q.identity.substr(0, 16) + " joins the default schema after a "
                            "day without a schema that takes it");
                    }
                }
                else if (superseded)
                {
                    // The request asked the schema: the version that runs takes it, admitted or not by its master.
                    const std::string next = current_of(lineage);
                    if (!next.empty() && next != session && !recently(q.identity + "|" + next) &&
                            --orders_left >= 0 && order([&] { s.runner->move(q.key_id, next); }))
                        moved_at_[q.identity + "|" + next] = now;
                }
            }
            for (const master_engine::member_state& member : st->pool)
            {
                if (member.leaving || !is_fingerprint(member.identity))
                    continue;
                const auto c = known.find(member.identity);
                std::string assigned = c == known.end() ? std::string() : c->second.schema;
                if (assigned.empty())
                    assigned = lineage;
                std::string target = current_of(assigned);
                // A member of a version replaced since goes to the version that runs when its own schema does not.
                if (target.empty() && superseded)
                    target = current_of(lineage);
                if (target.empty() || target == session || (c != known.end() && c->second.since > now) ||
                        recently("move|" + member.key_id) || orders_left <= 0)
                    continue;
                --orders_left;
                if (order([&] { s.runner->move(member.key_id, target); }))
                    moved_at_["move|" + member.key_id] = now;
            }
        }
        // What waits no more, and the moves older than a day, go.
        for (auto it = waiting_since_.begin(); it != waiting_since_.end();)
            it = waiting.count(it->first) ? std::next(it) : waiting_since_.erase(it);
        for (auto it = moved_at_.begin(); it != moved_at_.end();)
            it = now - it->second >= 86400 ? moved_at_.erase(it) : std::next(it);
    }

    void training_host::check_schema(const json& schema, const std::string& supersedes)
    {
        /*
            The caller holds m_. The pool as it stands where the session is recorded: two requests of the window
            run side by side, and what each checked before reading its data holds no more.
        */
        const json& record = record_;
        if (!supersedes.empty())
        {
            const json& former = record["masters"][supersedes];
            if (!former.is_object())
                throw std::runtime_error("the session this version follows is gone");
            if (former.contains("superseded"))
                throw std::runtime_error("a later version of this schema opened meanwhile: open the next one from it");
            if (former["destroyed"].as_bool(false))
                throw std::runtime_error("this schema is destroyed");
            if (former["lineage"].str(supersedes) != schema["lineage"].as_string() ||
                    former["version"].as_int(1) + 1 != schema["version"].as_int(0))
                throw std::runtime_error("the schema changed meanwhile: open the version again");
            return;
        }
        bool has_default = false;
        const std::string name = schema["name"].as_string();
        for (const auto& entry : record["masters"].items())
        {
            if (entry.second["destroyed"].as_bool(false) || entry.second.contains("superseded"))
                continue;
            if (entry.second["default"].as_bool(false))
                has_default = true;
            if (entry.second["schema"].as_string() == name)
                throw std::runtime_error("the pool holds a schema of that name already: give the new one another "
                    "name, or open a version of it");
        }
        if (schema["default"].as_bool(false) == has_default)
            throw std::runtime_error(has_default ? "the pool opened its default schema meanwhile: name the schema this "
                "session opens" : "the default schema of the pool went meanwhile: open the session again");
    }

    json training_host::open_session(const master_request& req, const json& schema_given,
        const std::vector<float>* from_state, const std::string* from_tokenizer, const std::string& supersedes,
        const std::string& base_digest)
    {
        std::string session;
        if (!is_master())
            throw std::runtime_error("this computer holds no identity of a master: it joins sessions, it leads none");
        /*
            A session brings the data of its master, the documents of a folder or the dialogues of a
            distillation, or it trains on the documents of its students, each giving what its own policy
            says it gives. An infrastructure has one master, which every student pinned, so nothing of
            the session decides that any more.
        */
        // A distillation brings the dialogues the generation of this computer wrote, or has its students write theirs
        // with the teachers it lists (D25), and then brings no data.
        // A fine tuning has its students write their examples with its teachers as well (D30), and a foundation has
        // them write texts on their documents, which they learn beside them (D18).
        const bool at_students = (req.objective == "distillation" || req.objective == "fine_tuning" ||
            (req.objective == "foundation" && req.generation.texts)) && !req.teachers.empty();
        const bool generated = req.objective == "distillation" && !at_students;
        if (!req.teachers.empty() && !at_students)
            throw std::runtime_error("the teachers of the students serve a distillation, a fine tuning, or a "
                "foundation whose students write texts on their documents");
        // A session of adapters fine-tunes a model of Albireo from that model as its container holds it.
        const bool low_rank = !req.base_model.empty();
        const struct architecture* arch = low_rank ? nullptr : find_architecture(req.architecture);
        if (low_rank)
        {
            if (req.objective != "fine_tuning")
                throw std::runtime_error("adapters train in a session of fine tuning");
            if (!req.start_from.empty())
                throw std::runtime_error("a session of adapters starts from the model of Albireo it names, and takes "
                    "up no export");
            // An example takes 1024 tokens at most (D30), which passages and answers within these bounds fit.
            if (at_students && (req.generation.passage_chars > 1200 || req.generation.max_answer_tokens > 512))
                throw std::runtime_error("the examples of a session of adapters take passages of 1200 bytes and "
                    "answers of 512 tokens at most");
        }
        else
        {
            if (!arch)
                throw std::runtime_error("this component does not hold the architecture " + req.architecture);
            // A version of a schema starts from the state the schema reached, whatever its objective.
            if (!from_state && req.start_from.empty() != (req.objective != "fine_tuning"))
                throw std::runtime_error(req.start_from.empty()
                    ? "a session of fine tuning takes up a model a session exported, or adapts a model of Albireo: "
                      "name its parameters, or the model"
                    : "only a session of fine tuning takes up a model that a session exported");
        }
        // An architecture of more than 256 tokens learns with the tokenizer of the session, which the master trains
        // on its data, or which the export it takes up carries; a container carries its own.
        const bool needs_tokenizer = arch && arch->vocabulary != 256;
        // The folder the tokenizer of the session learns on (0.11.0) serves an architecture that has one to train.
        if (!req.tokenizer_folder.empty() && !needs_tokenizer)
            throw std::runtime_error(low_rank ? "a session of adapters learns with the tokenizer of its model: no "
                "folder trains it" : "the architecture " + req.architecture + " learns on bytes: no folder trains a "
                "tokenizer for it");
        if (!req.tokenizer_folder.empty() && (from_state || !req.start_from.empty()))
            throw std::runtime_error("a version of a schema, or a session that takes up an export, keeps the tokenizer "
                "of its parameters: no folder trains another one");
        // The data of the master of a session whose students write their texts serve only to train its tokenizer.
        if (!req.tokenizer_folder.empty() && at_students && !req.data_folder.empty())
            throw std::runtime_error("the students of this session write their texts, and the folder of its data "
                "would serve only to train its tokenizer: the folder of the tokenizer takes its place");
        /*
            The container of a session of adapters: the model of Albireo named, read where Albireo installed
            it and named by the digest of its bytes, which the students find on their own computers, and the
            adapters of its plan, which start the session at the model as the container holds it. Read
            before anything is decided and outside the lock, the digest of a container taking its time.
        */
        std::string base_path;
        base_model base;
        dlib::parameter_layout adapter_layout;
        std::vector<float> adapter_initial;
        if (low_rank)
        {
            if (!services_.base_model_path)
                throw std::runtime_error("the models of Albireo are not available on this computer");
            base_path = services_.base_model_path(req.base_model);
            try
            {
                base = read_base_model(base_path);
                initial_adapters(base_path, req.adapters, req.seed, adapter_layout, adapter_initial);
            }
            catch (const std::invalid_argument& e)
            {
                throw std::runtime_error("the model " + req.base_model + " of Albireo trains no adapters: " +
                    e.what());
            }
            // A version of a schema of adapters goes on with the adapters of the same bytes.
            if (!base_digest.empty() && base.digest != base_digest)
                throw std::runtime_error("the model " + req.base_model + " of Albireo changed since the schema "
                    "opened: a version fine-tunes the bytes its schema started on");
        }
        /*
            A session of fine tuning takes up a model that a session exported: the parameters of an export
            of the same architecture, with the tokenizer they were learned for, read as they were written
            and in place of a model drawn from a seed. The file is named by the account that asked for the
            session, as which the service reads it (host_services::taken_model, D21), as it writes the files
            of an export. It is read here, before anything is decided and outside the lock, through no link
            of any folder of its way, since a path that blocks on open would otherwise hold the host for as
            long as it takes.
        */
        std::vector<float> taken;
        std::string taken_tokenizer;
        if (!req.start_from.empty())
        {
            const std::string root = path_root(req.start_from);
            if (root.empty())
                throw std::runtime_error("the model to take up is named by no path of this computer: " +
                    req.start_from);
            std::string bytes;
            const long long bound = 4LL * static_cast<long long>(parameter_count(req.architecture)) +
                static_cast<long long>(max_session_tokenizer_bytes) + (1LL << 20);
            const bool read = services_.taken_model ?
                services_.taken_model(req.start_from, root, bytes, static_cast<uint64_t>(bound)) :
                read_file_link_free(req.start_from, root, bytes, static_cast<uint64_t>(bound));
            if (!read)
                throw std::runtime_error("the model to take up cannot be read: " + req.start_from);
            std::string magic, form;
            try
            {
                std::istringstream in(bytes);
                dlib::deserialize(magic, in);
                dlib::deserialize(form, in);
                dlib::deserialize(taken, in);
                // An export of a session of byte tokens carries an empty tokenizer.
                dlib::deserialize(taken_tokenizer, in);
            }
            catch (const std::exception&)
            {
                throw std::runtime_error("the model to take up is not an export of Albireo-Training");
            }
            if (magic != "albireo-training parameters")
                throw std::runtime_error("the model to take up is not an export of Albireo-Training");
            if (form != req.architecture)
                throw std::runtime_error("the model to take up is of the architecture " + readable(form, 32) +
                    ", and this session trains " + req.architecture);
            if (taken.size() != parameter_count(req.architecture))
                throw std::runtime_error("the model to take up holds " + std::to_string(taken.size()) +
                    " parameters, and this architecture " + std::to_string(parameter_count(req.architecture)));
            if (needs_tokenizer && taken_tokenizer.empty())
                throw std::runtime_error("the model to take up carries no tokenizer, and the architecture " +
                    req.architecture + " holds a row of its embeddings for each token of one: export it again "
                    "with this version");
            if (!needs_tokenizer && !taken_tokenizer.empty())
                throw std::runtime_error("the model to take up carries a tokenizer, and the architecture " +
                    req.architecture + " learns on bytes");
            if (taken_tokenizer.size() > static_cast<size_t>(max_session_tokenizer_bytes))
                throw std::runtime_error("the model to take up carries a tokenizer of " +
                    std::to_string(taken_tokenizer.size()) + " bytes, beyond what a session carries");
        }
        // The data of the master, read before anything is decided, outside the lock: an inventory and a tokenizer
        // take their time, so that the cheap checks go first.
        std::vector<std::vector<std::string>> shares;
        std::string tokenizer;
        long long data_bytes = 0;
        // A distillation of the students reads the data of this computer for the tokenizer of the session alone.
        const bool trains_tokenizer = needs_tokenizer && !from_tokenizer && taken_tokenizer.empty();
        if ((!req.data_folder.empty() && (!at_students || trains_tokenizer)) || generated || needs_tokenizer)
        {
            session_settings checked;
            checked.inner_steps = req.inner_steps;
            checked.rounds = req.rounds;
            checked.round_seconds = req.round_seconds;
            checked.min_students = req.min_students;
            checked.check();
            {
                std::lock_guard<std::recursive_mutex> lock(m_);
                check_running();
                if (masters().size() >= max_pool_sessions)
                    throw std::runtime_error("the pool of this master holds " + std::to_string(max_pool_sessions) +
                        " sessions, as many as the relay opens for it: purge one first");
            }
            std::vector<std::string> documents, common, tokenizer_texts;
            // The texts of the folder of the tokenizer wiped on every way out, whatever ends the session here (0.11.0).
            struct wiped
            {
                std::vector<std::string>& texts;
                ~wiped()
                {
                    for (std::string& t : texts)
                        wipe_secret(t);
                }
            } wipe_tokenizer_texts{tokenizer_texts};
            if (!req.data_folder.empty() && (!at_students || trains_tokenizer))
            {
                if (!services_.master_documents)
                    throw std::runtime_error("the data of a master is not available on this computer");
                documents = services_.master_documents(req.data_folder);
                if (documents.empty())
                    throw std::runtime_error("the folder of the data of the master gives no document");
            }
            // A session on the dialogues of its master checks they can be read before the folder of its tokenizer is.
            if (generated)
            {
                if (!services_.generated_documents)
                    throw std::runtime_error("the generation of dialogues is not available on this computer");
                check_generated_bytes();
            }
            /*
                The texts the tokenizer learns on alone (0.11.0), read as the data of a master is read: none of them
                reaches the students, nor any share.
            */
            if (!req.tokenizer_folder.empty())
            {
                if (!services_.master_documents)
                    throw std::runtime_error("the documents of this computer are not available for the tokenizer");
                tokenizer_texts = services_.master_documents(req.tokenizer_folder);
                if (tokenizer_texts.empty())
                    throw std::runtime_error("the folder of the tokenizer gives no document under the policy of this "
                        "computer");
            }
            if (at_students && trains_tokenizer)
            {
                /*
                    The tokenizer of the session learns on texts of the kind its students write: the dialogues the
                    generation of this computer wrote, when it wrote any, and those written beforehand of the
                    languages of the session, beside the documents of the folder; none reaches the students. The
                    folder of the tokenizer, when given, takes the place of the dialogues of the generation (0.11.0).
                */
                if (services_.generated_documents && tokenizer_texts.empty())
                {
                    check_generated_bytes();
                    std::vector<std::string> dialogues = services_.generated_documents();
                    documents.insert(documents.end(), std::make_move_iterator(dialogues.begin()),
                        std::make_move_iterator(dialogues.end()));
                }
                for (const std::string& language : req.generation.languages)
                    for (const canonical_dialogue& d : canonical_dialogues(language))
                        common.push_back(encode_dialogue({{"question", d.question}, {"answer", d.answer}}));
                if (documents.empty() && tokenizer_texts.empty())
                    throw std::runtime_error("the architecture " + req.architecture + " learns with the tokenizer of "
                        "the session, which its master trains on texts of this computer: choose the folder of its "
                        "tokenizer, generate dialogues here first, or choose the folder of its data");
            }
            if (generated)
            {
                if (!services_.generated_documents)
                    throw std::runtime_error("the generation of dialogues is not available on this computer");
                check_generated_bytes();
                std::vector<std::string> dialogues = services_.generated_documents();
                if (services_.common_documents)
                    common = services_.common_documents();
                if (dialogues.empty())
                    throw std::runtime_error("the generation of this computer wrote no dialogue: generate them first");
                documents.insert(documents.end(), std::make_move_iterator(dialogues.begin()),
                    std::make_move_iterator(dialogues.end()));
            }
            if (from_tokenizer)
            {
                // A version of a schema keeps the tokenizer the schema opened with (D24).
                tokenizer = *from_tokenizer;
            }
            else if (needs_tokenizer && !taken_tokenizer.empty())
            {
                // The tokenizer the parameters were learned for, and never another trained on this data.
                tokenizer = taken_tokenizer;
            }
            else if (needs_tokenizer)
            {
                if (documents.empty() && tokenizer_texts.empty())
                    throw std::runtime_error("the architecture " + req.architecture + " learns with the tokenizer "
                        "of the session, which its master trains on texts of this computer: choose the folder of its "
                        "tokenizer, the folder of its data, or a distillation on dialogues");
                tokenizer = train_session_tokenizer(common, tokenizer_texts.empty() ? documents : tokenizer_texts,
                    arch->vocabulary);
            }
            if (!documents.empty() && !at_students)
                shares = split_documents(std::move(documents),
                    static_cast<size_t>(req.data_shares > 0 ? req.data_shares : req.min_students));
            // The dialogues written beforehand go in every share, so that each student learns the identity and the
            // policy of the model.
            for (std::vector<std::string>& share : shares)
                share.insert(share.end(), common.begin(), common.end());
            for (const std::vector<std::string>& share : shares)
                for (const std::string& d : share)
                    data_bytes += static_cast<long long>(d.size());
            if (data_bytes > max_master_data_bytes)
                throw std::runtime_error("the data of the master holds " + std::to_string(data_bytes >> 20) +
                    " MiB, beyond the " + std::to_string(max_master_data_bytes >> 20) + " MiB a session carries");
        }
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            check_running();
            if (masters().size() >= max_pool_sessions)
                throw std::runtime_error("the pool of this master holds " + std::to_string(max_pool_sessions) +
                    " sessions, as many as the relay opens for it: purge one first");
            check_schema(schema_given, supersedes);
            // A tokenizer kept from the schema serves an architecture that learns with one, and only such one.
            if (from_tokenizer && from_tokenizer->empty() == needs_tokenizer)
                throw std::runtime_error("the tokenizer of the schema does not fit the architecture of the version");
            dlib::parameter_layout layout;
            std::vector<float> initial;
            if (low_rank)
            {
                layout = adapter_layout;
                initial = std::move(adapter_initial);
            }
            else
            {
                if (!find_architecture(req.architecture))
                    throw std::runtime_error("this component does not hold the architecture " + req.architecture);
                if (!services_.initial_model)
                    throw std::runtime_error("the models of the masters are not available here");
                services_.initial_model(req.architecture, req.seed, layout, initial);
                // Kept for the publication of the session and its checks, which need no second model.
                layouts_.emplace(req.architecture, layout);
            }
            // The parameters of the export read above, of this architecture and of this many values.
            if (!taken.empty())
            {
                if (taken.size() != layout.size())
                    throw std::runtime_error("the model to take up holds " + std::to_string(taken.size()) +
                        " parameters, and this architecture " + std::to_string(layout.size()));
                initial = taken;
            }
            // The state the schema reached, which its next version goes on training.
            if (from_state)
            {
                if (from_state->size() != layout.size())
                    throw std::runtime_error("the state of the schema holds " + std::to_string(from_state->size()) +
                        " parameters, and the version " + std::to_string(layout.size()) + ": keep its architecture, "
                        "or the plan of its adapters");
                initial = *from_state;
            }
            // The checkpoint holds the state, the direction, the consolidator and the downlinks of the session,
            // and a new one is written before the former goes: the workspace holds both, with room to spare.
            // The shares go into parts of the checkpoint, and their objects wait in its outbox until they leave.
            const long long need = 2LL * 6 * 4 * static_cast<long long>(layout.size()) + 2 * data_bytes +
                (64LL << 20);
            if (services_.ws->budget() - services_.ws->used() < need)
                throw std::runtime_error("the workspace leaves " +
                    std::to_string((services_.ws->budget() - services_.ws->used()) >> 20) + " MiB; the checkpoints "
                    "of this session need " + std::to_string(need >> 20) + " MiB");
            session_settings settings;
            settings.inner_steps = req.inner_steps;
            settings.rounds = req.rounds;
            settings.round_seconds = req.round_seconds;
            settings.min_students = req.min_students;
            settings.min_contribution = req.min_contribution;
            settings.contribution_rounds = 3;
            /*
                The clipping norm follows the updates when the master asks for it: the median of what the
                students send, which no student can read of another. A round that hears fewer answers than
                a cohort moves nothing, so a session that waits for fewer students than that keeps the norm
                it opened with, and asking for it there would promise what it cannot do.
            */
            settings.clip_quantile = req.adaptive_clipping && req.min_students >= least_under_reports ? 0.5 : 0;
            /*
                The secure aggregation hides the updates of students on their own documents, three a round at
                least, those who write their examples on their documents included (D30). Its clipping norm stays
                where the session opens it: the answers on the norm would be read within the sum alone, where one
                student could move the norm of all.
            */
            if (req.secure_aggregation)
            {
                if (!shares.empty() || generated || (at_students && !req.generation.documents))
                    throw std::runtime_error("the secure aggregation applies to a session on the documents of its "
                        "students, those who write their examples on their documents included, not on the data of "
                        "its master nor on dialogues alone");
                if (req.min_students < 3)
                    throw std::runtime_error("the secure aggregation needs three students a round at least");
                settings.secure_aggregation = true;
                settings.secure_noise_limit = req.secure_noise_limit;
                settings.clip_quantile = 0;
            }
            // The rounds of an exact aggregation train the factors of the adapters in turn.
            if (low_rank && req.adapters.alternate)
            {
                json groups_of = adapters_json(req.adapters);
                groups_of["blocks"] = blocks_json(layout);
                settings.block_groups = alternating_groups(groups_of);
                if (req.fragments > 1)
                    throw std::runtime_error("the exact aggregation of adapters trains its factors in turn, which "
                        "the synchronization by fragments would cross: one fragment is expected");
            }
            // Each round synchronizes one fragment of the parameters, the next round the next one (0.16.0).
            settings.fragments = req.fragments;
            settings.fragment_mixing = req.fragment_mixing;
            settings.check();

            session = new_identifier();
            // The schema of the pool the session runs: a new schema has its first session for lineage.
            json schema = schema_given;
            if (!schema.contains("lineage"))
                schema["lineage"] = session;
            installation& r = role("master");
            std::unique_ptr<master_engine> engine(new master_engine(*r.relay, session, layout, initial, settings));
            // The identity of the infrastructure signs the description of the session, and nothing else.
            engine->set_identity(record_["identity"]["private"].as_string());
            subscription_rules rules;
            rules.automatic = req.automatic;
            engine->set_subscription_rules(rules);
            const long long share_count = static_cast<long long>(shares.size());
            if (!shares.empty())
                engine->set_data(std::move(shares));
            if (!tokenizer.empty())
                engine->set_tokenizer(std::move(tokenizer));
            // The teachers reach the members sealed for each, kept in the checkpoint of the engine alone.
            if (at_students)
                engine->set_teachers(req.teacher_rule, req.teachers);
            const json distillation = at_students ? generation_json(req.generation) : json();
            // What the description names of the container, and the plan of its adapters with the layout it gives.
            json named = json::object(), plan = json::object();
            if (low_rank)
            {
                named["id"] = req.base_model;
                named["name"] = readable(base.name, 120);
                named["digest"] = base.digest;
                named["bytes"] = base.bytes;
                named["vocabulary"] = static_cast<long long>(base.vocabulary);
                plan = adapters_json(req.adapters);
                plan["blocks"] = blocks_json(layout);
            }
            // The description the students check, checked here first: no session opens that every student refuses.
            {
                session_description d;
                d.title = req.title;
                d.objective = req.objective;
                d.architecture = low_rank ? std::string("adapters") : req.architecture;
                if (low_rank)
                {
                    d.base_model = named;
                    d.adapters = plan;
                }
                d.schema = schema;
                d.distillation = distillation;
                engine->description(d);
            }
            /*
                The record of the host reaches the disk first, the session not created yet, then its keys in its
                checkpoint, then the relay: a stop between the record and the checkpoint leaves a session that
                publish_master() drops, the parts already written purged with the leftovers, never a checkpoint
                that no record names (0.9.0).
            */
            remove_file(join_path(folder_, "master-" + session + ".orders"));
            json m = json::object();
            m["schema"] = schema["name"].as_string();
            m["default"] = schema["default"].as_bool(false);
            m["version"] = schema["version"].as_int(1);
            m["lineage"] = schema["lineage"].as_string();
            if (schema_given["data_epoch"].as_int(0) > 0)
                m["data_epoch"] = schema_given["data_epoch"].as_int(0);
            m["checkpoint"] = "master-" + session + ".checkpoint";
            m["orders"] = "master-" + session + ".orders";
            m["session"] = session;
            m["title"] = req.title;
            m["architecture"] = low_rank ? std::string("adapters") : req.architecture;
            if (low_rank)
            {
                // Where this computer reads the container for the export, beside what the description names.
                m["base_model"] = named;
                m["adapters"] = plan;
                m["base_path"] = base_path;
            }
            m["objective"] = req.objective;
            if (at_students)
                m["distillation"] = distillation;
            // Whether its rounds aggregate securely, and the contribution under which a student is excluded (D31).
            m["secure_aggregation"] = req.secure_aggregation;
            m["min_contribution"] = req.min_contribution;
            // The fragments its rounds synchronize in turn (0.16.0), those the layout holds at most.
            m["fragments"] = static_cast<long long>(std::max<size_t>(1, settings.fragments_of(layout).count()));
            m["created"] = false;
            m["grant"] = req.grant;
            m["rounds"] = req.rounds;
            m["data_shares"] = share_count;
            m["data_bytes"] = data_bytes;
            masters()[session] = m;
            // A version replaces the former one in the same record: the schema never has two current versions.
            if (!supersedes.empty())
                masters()[supersedes]["superseded"] = session;
            save_record();
            std::unique_ptr<workspace_checkpoint_store> store = store_for("master", session);
            try
            {
                store->erase();
                engine->checkpoint(*store);
            }
            catch (...)
            {
                /*
                    A checkpoint that cannot be written takes the session out of the record again, and a version gives
                    its schema back; the parts it wrote go with it, or with the purge of the leftovers when they cannot
                    go now.
                */
                bool erased = false;
                try
                {
                    store->erase();
                    erased = services_.j == nullptr || services_.j->files(master_area(session)).empty();
                }
                catch (const std::exception&)
                {
                }
                if (!erased)
                {
                    const std::string area = master_area(session);
                    json& leftovers = record_["leftover_areas"];
                    if (!leftovers.is_array())
                        leftovers = json::array();
                    bool listed = false;
                    for (const json& a : leftovers.elements())
                        listed = listed || a.as_string() == area;
                    if (!listed && area_name(area))
                        leftovers.push_back(area);
                    leftovers_retry_at_ = services_.clock();
                }
                release_former(session);
                masters().erase(session);
                try
                {
                    save_record();
                }
                catch (const std::exception&)
                {
                    // The record written last names a session without checkpoint, which publish_master() drops.
                }
                throw;
            }
            master_slot& s = slot(session);
            s.store = std::move(store);
            s.pending = std::move(engine);
            // The creation this request sends below is not taken meanwhile by the thread of the ticks (0.10.0).
            s.publish_retry_at = services_.clock() + 60;
            event("master: session " + session + " prepared for the schema \"" + m["schema"].as_string() +
                "\", version " + std::to_string(m["version"].as_int(1)) + " (" + (low_rank ? "adapters of " +
                req.base_model : req.architecture) + ", " + std::to_string(req.rounds) + " rounds)");
        }
        publish_master(session);
        json out = json::object();
        out["session"] = session;
        return out;
    }

    namespace
    {
        // The session of the pool whose runner holds that key, as a request or a member; empty for none.
        template <typename slots_type>
        std::string session_of_key(const slots_type& slots, const std::string& key_id)
        {
            for (const auto& entry : slots)
            {
                if (!entry.second->runner)
                    continue;
                const master_runner::status s = entry.second->runner->snapshot();
                for (const subscription_request& q : s.pending)
                    if (q.key_id == key_id)
                        return entry.first;
                for (const master_engine::member_state& m : s.pool)
                    if (m.key_id == key_id)
                        return entry.first;
            }
            return std::string();
        }
    }

    void training_host::accept(const std::string& key_id)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        const std::string session = session_of_key(slots_, key_id);
        if (session.empty())
            throw std::runtime_error("no session of this master holds that request");
        master_slot& s = slot(session);
        const std::string lineage = masters()[session]["lineage"].str(session);
        // The computer joins the schema of the session it asked: its master assigns it there.
        for (const subscription_request& q : s.runner->snapshot().pending)
            if (q.key_id == key_id && is_fingerprint(q.identity))
            {
                json& student = record_["students"][q.identity];
                if (!student.contains("first"))
                {
                    student["first"] = services_.clock();
                    student["excluded"] = false;
                    student["name"] = q.name;
                }
                student["schema"] = lineage;
                student["schema_since"] = services_.clock();
                save_record();
            }
        s.runner->accept(key_id);
        event("master: request " + key_id + " accepted");
    }

    void training_host::decline(const std::string& key_id)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        const std::string session = session_of_key(slots_, key_id);
        if (session.empty())
            throw std::runtime_error("no session of this master holds that request");
        // A computer its master declines waits for its decision from then on, whatever it was admitted to before.
        for (const subscription_request& q : slot(session).runner->snapshot().pending)
            if (q.key_id == key_id && is_fingerprint(q.identity) && record_["students"].contains(q.identity))
            {
                json& known = record_["students"][q.identity];
                known["assigned"] = false;
                known.erase("schema");
                known.erase("schema_since");
                save_record();
            }
        slot(session).runner->decline(key_id);
        event("master: request " + key_id + " declined");
    }

    void training_host::exclude(const std::string& key_id)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        const std::string session = session_of_key(slots_, key_id);
        if (session.empty())
            throw std::runtime_error("no session of this master holds that key");
        master_runner& runner = *slot(session).runner;
        // The computer behind the key, as its request named it: turned away until its administrator readmits it.
        const master_runner::status s = runner.snapshot();
        std::string identity;
        for (const subscription_request& q : s.pending)
            if (q.key_id == key_id)
                identity = q.identity;
        for (const master_engine::member_state& m : s.pool)
            if (m.key_id == key_id)
                identity = m.identity;
        if (is_fingerprint(identity))
        {
            json& known = record_["students"][identity];
            if (!known.contains("first"))
                known["first"] = services_.clock();
            for (const subscription_request& q : s.pending)
                if (q.identity == identity)
                    known["name"] = q.name;
            known["last"] = services_.clock();
            known["excluded"] = true;
            save_record();
            // Turned away from every session of the pool.
            for (auto& entry : slots_)
                if (entry.second->runner)
                    entry.second->runner->bar(identity);
            event("master: computer " + identity.substr(0, 16) + " excluded; it comes back only when readmitted");
        }
        else
            event("master: key " + key_id + " excluded");
        runner.exclude(key_id);
    }

    void training_host::assign_teacher(const std::string& key_id, long long rank)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        const std::string session = session_of_key(slots_, key_id);
        if (session.empty())
            throw std::runtime_error("no session of this master holds that key");
        master_runner& runner = *slot(session).runner;
        const master_runner::status st = runner.snapshot();
        if (st.teacher_rule != "assigned")
            throw std::runtime_error("the teachers of this session are drawn by its students: its master assigns none");
        if (rank < -1 || rank >= static_cast<long long>(st.teachers.size()))
            throw std::runtime_error("the session lists " + std::to_string(st.teachers.size()) + " teachers");
        bool member = false;
        for (const master_engine::member_state& m : st.pool)
            member = member || m.key_id == key_id;
        if (!member)
            throw std::runtime_error("the teacher goes to a member of the session, or a computer about to enter");
        runner.assign_teacher(key_id, rank);
        event("master: the member " + key_id.substr(0, 8) + " receives " + (rank < 0 ? std::string("the draw of its "
            "teachers") : "the teacher " + std::to_string(rank + 1) + " of its session"));
    }

    long long training_host::set_managed(const managed_configuration& c)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        if (!is_master())
            throw std::runtime_error("this computer leads no infrastructure: it gives no configuration to students");
        const json& kept = record_;
        const long long revision = std::max(kept["managed"]["revision"].as_int(0) + 1, services_.clock());
        // Each revision is the configuration whole, as the parts given now make it: a part left out is given no more.
        json held = json::object();
        held["revision"] = revision;
        held["configuration"] = managed_configuration::from_json(c.to_json()).to_json();
        const json before = record_;
        record_["managed"] = held;
        try
        {
            save_record();
        }
        catch (...)
        {
            record_ = before;
            throw;
        }
        // Each session of the pool gives it to its members; one that cannot write the order now receives it at its
        // next start, the record holding it.
        for (auto& entry : slots_)
        {
            if (!entry.second->runner)
                continue;
            try
            {
                entry.second->runner->set_managed(held);
            }
            catch (const std::exception& e)
            {
                event("master: session " + entry.first + " does not take the configuration of the students now (" +
                    e.what() + "); it receives it at its next start");
            }
        }
        event("master: the configuration of the students takes revision " + std::to_string(revision));
        return revision;
    }

    json training_host::managed()
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        const json& kept = record_;
        return kept["managed"];
    }

    void training_host::follow_managed()
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        if (stopped_ || !student_runner_)
            return;
        // A computer that leads its infrastructure, a student of its own session, follows no configuration.
        if (is_master())
            return;
        const json body = student_runner_->snapshot().managed;
        if (!body.is_object())
            return;
        const std::string identity = master_fingerprint();
        const json& kept = record_;
        /*
            The configuration of the master the subscription joined under (its "pinned"): once the computer pinned
            another master, what the session under way still sends is that other master's no more.
        */
        if (kept["student"]["pinned"].str(identity) != identity)
            return;
        const json& in = kept["managed_in"];
        if (in.is_object() && in["identity"].as_string() == identity &&
                body["revision"].as_int() <= in["revision"].as_int())
            return;
        json taken = json::object();
        taken["identity"] = identity;
        taken["revision"] = body["revision"];
        taken["configuration"] = body["configuration"];
        taken["received_at"] = services_.clock();
        const json before = record_;
        record_["managed_in"] = taken;
        try
        {
            save_record();
        }
        catch (const std::exception& e)
        {
            // The next tick takes it again from the runner, which keeps it.
            record_ = before;
            event(std::string("student: the configuration of the students cannot be kept now (") + e.what() + ")");
            return;
        }
        event("student: the master gives revision " + std::to_string(body["revision"].as_int()) + " of the "
            "configuration of its students");
    }

    json training_host::managed_received()
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        const json& kept = record_;
        const json& in = kept["managed_in"];
        // A computer that leads its infrastructure gives the configuration and follows none, its own included.
        if (is_master() || !in.is_object() || in["identity"].as_string() != master_fingerprint())
            return json();
        return in;
    }

    void training_host::set_managed_state(const json& state)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        const json& kept = record_;
        if (kept["managed_state"] == state)
            return;
        if (student_runner_)
            student_runner_->set_managed_state(state);
        else if (!managed_report_form(state))
            throw schema_error("a state of the configuration of the students out of the schema of a report");
        const json before = record_;
        record_["managed_state"] = state;
        try
        {
            save_record();
        }
        catch (...)
        {
            record_ = before;
            throw;
        }
    }

    std::string training_host::followed_master()
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        const json& kept = record_;
        return is_master() ? std::string() : kept["identity"]["fingerprint"].as_string();
    }

    bool training_host::computer_available()
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        const json& kept = record_;
        return kept["computer"]["available"].as_bool(true);
    }

    std::string training_host::student_setup_file(const std::string& relay)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        if (!is_master())
            throw std::runtime_error("this computer leads no infrastructure: it prepares no installation of students");
        const json& kept = record_;
        student_setup s;
        s.fingerprint = master_fingerprint();
        s.relay = relay == relay_settings().url ? std::string() : relay;
        s.managed = kept["managed"];
        s.created = services_.clock();
        const std::string text = write_student_setup(s, kept["identity"]["private"].as_string());
        event("master: the installation of the students is prepared" + std::string(s.managed.is_object() ?
            " with revision " + std::to_string(s.managed["revision"].as_int()) + " of their configuration" : ""));
        return text;
    }

    void training_host::take_student_setup(const student_setup& setup)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        // A refusal that no later start changes is an invalid_argument; a record not written, a runtime_error.
        if (is_master())
            throw std::invalid_argument("this computer leads an infrastructure: it follows no master");
        const json& kept = record_;
        const std::string pinned = kept["identity"]["fingerprint"].as_string();
        // The master pinned, or its successor (D19), is the master of the file: nothing to pin again.
        bool same = pinned == setup.fingerprint;
        if (!same && !pinned.empty())
        {
            try
            {
                same = identity_in_force().fingerprint == setup.fingerprint;
            }
            catch (const std::exception&)
            {
                same = false;
            }
        }
        if (!same)
        {
            if (kept.contains("student") && !kept["student"].contains("ended"))
                throw std::invalid_argument("this computer holds a subscription of another master: it leaves it "
                    "first");
            pin_master(setup.fingerprint, std::vector<std::string>());
        }
        if (setup.managed.is_object())
        {
            const json& in = kept["managed_in"];
            const bool newer = !in.is_object() || in["identity"].as_string() != master_fingerprint() ||
                setup.managed["revision"].as_int() > in["revision"].as_int();
            if (newer)
            {
                json taken = json::object();
                taken["identity"] = master_fingerprint();
                taken["revision"] = setup.managed["revision"];
                taken["configuration"] = setup.managed["configuration"];
                taken["received_at"] = services_.clock();
                const json before = record_;
                record_["managed_in"] = taken;
                try
                {
                    save_record();
                }
                catch (...)
                {
                    record_ = before;
                    throw;
                }
            }
        }
        set_available(true, true);
        event("student: this computer takes the installation its master prepared" + std::string(
            setup.managed.is_object() ? ", with revision " + std::to_string(setup.managed["revision"].as_int()) +
            " of the configuration of the students" : ""));
    }

    void training_host::readmit(const std::string& identity)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        if (!is_fingerprint(identity) || !record_["students"].contains(identity))
            throw std::runtime_error("this master knows no computer of that fingerprint");
        // Readmitted, the computer waits for its master as one it never admitted: its next request reaches the
        // window, which assigns it.
        json& known = record_["students"][identity];
        known["excluded"] = false;
        known["assigned"] = false;
        // A bar for harmful updates decided before this readmission is lifted with it (keep_contribution_bars()).
        known["readmitted"] = services_.clock();
        known.erase("schema");
        known.erase("schema_since");
        save_record();
        for (auto& entry : slots_)
            if (entry.second->runner)
                entry.second->runner->unbar(identity);
        event("master: computer " + identity.substr(0, 16) + " readmitted; its next request reaches the window");
    }

    void training_host::pause_master(const std::string& named)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        const std::string session = session_named(named);
        if (!slot(session).runner)
            throw std::runtime_error("this session has not reached the relay yet");
        // The administrator decides from now on: no version under way resumes the session.
        clear_version_mark(session);
        slot(session).runner->pause();
        event("master: the session pauses after the round under way; its members keep their place");
    }

    void training_host::resume_master(const std::string& named)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        const std::string session = session_named(named);
        if (!slot(session).runner)
            throw std::runtime_error("this session has not reached the relay yet");
        clear_version_mark(session);
        slot(session).runner->resume();
        event("master: the session resumes its rounds");
    }

    void training_host::track_students(const std::string& session, const master_runner::status& s)
    {
        /*
            The caller holds m_. Every computer the session heard of, by the fingerprint of its identity,
            with the name it gives and when it was last heard: the window of the master lists them across
            its sessions, and the decision to turn one away stays here. The record is written when a
            computer appears or changes its name, and at most once an hour for the rest.
        */
        bool changed = false;
        const long long now = services_.clock();
        // A member without an assignment belongs to the schema of its session, when that session runs as the
        // current version of its schema: an ended session decides nothing for the computers it held.
        const std::string lineage = masters()[session]["lineage"].str(session);
        const bool current = current_of(lineage) == session;
        /*
            A member that left of its own will, its administrator leaving, its budget spent or its policy
            changed, is assigned no more to the schema it left: its master does not send it back there, and it
            joins the default schema a day after it asks for it, unless its master assigns it first.
        */
        master_slot& own = slot(session);
        // A computer the session turned away for harmful updates (D31) stays out of the pool, as one its
        // administrator excluded, until it is readmitted.
        changed = keep_contribution_bars(session, s.contribution_bars) || changed;
        for (const master_engine::departure& d : s.departures)
        {
            if (d.number <= own.departures_seen)
                continue;
            own.departures_seen = d.number;
            json& students = record_["students"];
            if (!students.is_object() || !students.contains(d.identity))
                continue;
            json& known = students[d.identity];
            if (known["schema"].as_string() == lineage)
            {
                known.erase("schema");
                known.erase("schema_since");
                changed = true;
                event("master: computer " + d.identity.substr(0, 16) + " left the schema of session " + session +
                    " (" + d.reason + "); it is assigned to no schema");
            }
        }
        // The computers its administrator assigned: a request alone, which anyone holding the published
        // fingerprint may send, enters no record. A computer excluded is recorded by exclude().
        const auto seen = [&](const std::string& identity, const std::string& name) {
            if (!is_fingerprint(identity))
                return;
            json& known = record_["students"][identity];
            // A schema gone, purged or destroyed, assigns it no more.
            const std::string assigned = known["schema"].as_string();
            if (current && assigned != lineage && (assigned.empty() || !lineage_alive(assigned)))
            {
                known["schema"] = lineage;
                known["schema_since"] = now;
                changed = true;
            }
            if (!known.contains("first"))
            {
                known["first"] = now;
                known["excluded"] = false;
                changed = true;
            }
            if (!known["assigned"].as_bool(false))
            {
                known["assigned"] = true;
                changed = true;
            }
            if (known["name"].as_string() != name)
            {
                known["name"] = name;
                changed = true;
            }
            // When it was last heard of, to the hour.
            if (now - known["last"].as_int(0) >= 3600)
            {
                known["last"] = now;
                changed = true;
            }
        };
        for (const master_engine::member_state& m : s.pool)
            seen(m.identity, m.name);
        // Within a bound, the computer assigned and silent the longest goes first; an excluded one stays.
        json& known = record_["students"];
        while (known.size() > 10000)
        {
            auto oldest = known.items().end();
            for (auto it = known.items().begin(); it != known.items().end(); ++it)
                if (!it->second["excluded"].as_bool(false) && (oldest == known.items().end() ||
                        it->second["last"].as_int(0) < oldest->second["last"].as_int(0)))
                    oldest = it;
            if (oldest == known.items().end())
                break;
            known.items().erase(oldest);
            changed = true;
        }
        if (changed)
            save_record();
    }

    bool training_host::keep_contribution_bars(const std::string& session,
        const std::map<std::string, long long>& bars)
    {
        /*
            The caller holds m_. A bar older than the last readmission of its computer is one that readmission
            lifted, the order of which the engine has not applied yet. Each computer is turned away from every
            session of the pool, an order that fails now being given again at the next request of the computer,
            which the excluded record turns away as well.
        */
        bool changed = false;
        json& students = record_["students"];
        if (!students.is_object())
            students = json::object();
        for (const auto& b : bars)
        {
            if (!is_fingerprint(b.first))
                continue;
            json& known = students[b.first];
            if (known["excluded"].as_bool(false) || known["readmitted"].as_int(-1) >= b.second)
                continue;
            if (!known.contains("first"))
                known["first"] = services_.clock();
            known["excluded"] = true;
            known["assigned"] = false;
            known.erase("schema");
            known.erase("schema_since");
            changed = true;
            for (auto& entry : slots_)
                if (entry.second->runner)
                {
                    try
                    {
                        entry.second->runner->bar(b.first);
                    }
                    catch (const std::exception&)
                    {
                    }
                }
            event("master: computer " + b.first.substr(0, 16) + " excluded from session " + session +
                " for the harmful updates of its member; readmit it to let it take part again");
        }
        return changed;
    }

    void training_host::look_for_session()
    {
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            // A computer its administrator keeps out takes no part on its own, a move of its master included.
            if (stopped_ || finishing_ || record_.contains("student") || !joins_on_its_own() ||
                    record_["identity"]["fingerprint"].as_string().empty() || services_.clock() < next_look_at_ ||
                    !services_.worker)
                return;
            next_look_at_ = services_.clock() + services_.availability_seconds;
        }
        student_request req;
        req.automatic = true;
        /*
            The session its master moved it to comes first, tried three times at most: a computer whose policy
            refuses it goes back to the default schema of the pool, where its master sees it, and a relay that
            does not answer leaves the move for the next look.
        */
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            if (record_.contains("next_session"))
            {
                req.session = record_["next_session"].as_string();
                req.automatic = false;
                req.moved = true;
            }
        }
        std::string found;
        bool joined = false;
        try
        {
            found = "asked to join " + join_session(req)["session"].as_string();
            joined = true;
        }
        catch (const std::exception& e)
        {
            found = e.what();
        }
        std::lock_guard<std::recursive_mutex> lock(m_);
        if (req.moved && record_.contains("next_session") && record_["next_session"].as_string() == req.session)
        {
            const long long tries = record_["next_session_tries"].as_int(0) + 1;
            if (joined || tries >= 3)
            {
                record_.erase("next_session");
                record_.erase("next_session_tries");
                if (!joined)
                    event("student: the session its master moved this computer to is not joined (" + found + "); it "
                        "asks the default schema of the pool");
            }
            else
                record_["next_session_tries"] = tries;
            try { save_record(); }
            catch (const std::exception&) {}   // written again with the next change
        }
        if (joined && found != last_look_)
            event("student: " + found + "; its master assigns it");
        // Nothing to join: the next look waits three times as long, so that idle followers spare the relay; a move
        // not joined yet is tried again sooner.
        if (!joined)
            next_look_at_ = services_.clock() + (record_.contains("next_session") ? 1 : 3) *
                services_.availability_seconds;
        last_look_ = found;
    }

    bool training_host::joins_on_its_own() const
    {
        const json& computer = record_["computer"];
        return computer["available"].as_bool(true) && (!is_master() || computer["self_student"].as_bool(false));
    }

    void training_host::dissolve(const std::string& named)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        const std::string session = session_named(named);
        if (!slot(session).runner)
            throw std::runtime_error("this session has not reached the relay yet");
        slot(session).runner->dissolve();
        event("master: session dissolved; every member stops and purges");
    }

    void training_host::export_bytes(std::string& parameters, std::string& report_text, const std::string& named)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        const std::string session = session_named(named);
        master_runner* runner = slot(session).runner.get();
        if (!runner)
            throw std::runtime_error("no session of a master to export");
        const json m = masters()[session];
        const master_runner::status s = runner->snapshot();
        if (!s.ended)
            throw std::runtime_error("the session runs still: it is exported once it ended");
        // The parameters in the order of the layout of the architecture, as raw floats behind a header.
        const std::vector<float> state = runner->state();
        std::ostringstream out;
        dlib::serialize(std::string("albireo-training parameters"), out);
        dlib::serialize(m["architecture"].as_string(), out);
        dlib::serialize(state, out);
        /*
            The tokenizer of the session goes with its parameters: an architecture of more than 256 tokens
            holds one row of its embeddings and of its output for each token of that tokenizer, so a
            session that took these parameters up under another one would train a model whose rows no
            longer stand for the tokens they were learned for. Empty for an architecture of bytes.
        */
        dlib::serialize(runner->tokenizer(), out);
        json report = json::object();
        report["session"] = session;
        report["title"] = m["title"].as_string();
        report["architecture"] = m["architecture"].as_string();
        report["schema"] = m["schema"].as_string();
        report["version"] = m["version"].as_int(1);
        // The model of Albireo a session of adapters fine-tuned, which the parameters adapt, and their plan.
        if (m.contains("base_model"))
        {
            report["base_model"] = m["base_model"];
            report["adapters"] = m["adapters"];
        }
        report["end_reason"] = s.end_reason;
        report["digest"] = s.digest;
        report["rounds"] = s.rounds;
        json rounds = json::array();
        for (const round_record& rec : s.last_rounds)
        {
            json o = json::object();
            o["round"] = rec.round;
            o["accepted"] = rec.accepted;
            o["step"] = rec.step;
            o["updates"] = static_cast<long long>(rec.updates);
            if (std::isfinite(rec.loss)) o["loss"] = rec.loss;
            if (std::isfinite(rec.validated)) o["validated"] = rec.validated;
            rounds.push_back(o);
        }
        report["last_rounds"] = rounds;
        parameters = out.str();
        report_text = report.dump_formatted(2);
    }

    bool training_host::export_merged_model(const std::string& path,
        const std::function<void(const std::string&, unsigned long long)>& source_check, const std::string& which)
    {
        std::string base_path;
        base_model named;
        adapter_settings settings;
        std::vector<float> state;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            check_running();
            const std::string session = session_named(which);
            master_runner* runner = slot(session).runner.get();
            const json& m = masters()[session];
            if (!runner)
                throw std::runtime_error("no session of a master to export");
            if (!m.contains("base_model"))
                return false;
            if (!runner->snapshot().ended)
                throw std::runtime_error("the session runs still: it is exported once it ended");
            base_path = m["base_path"].as_string();
            named = named_model(m["base_model"]);
            settings = adapters_of(m["adapters"]);
            state = runner->state();
        }
        try
        {
            // The room the merged copy takes at most, which the client of the export checks with its right to read
            // the container; then the container stays as it is from its check to its merge, and the copy takes its
            // room, with a margin, before it is written: a disk filled halfway gives no export.
            const unsigned long long bound = merged_model_bound(base_path, settings);
            if (source_check)
                source_check(base_path, bound);
            const unsigned long long needed = bound + (256ull << 20);
            const container_hold hold(base_path);
            const unsigned long long room = free_disk_space(path);
            if (room < needed)
                throw std::runtime_error("the adapted model needs " + std::to_string(needed >> 20) + " MiB free in " +
                    parent_path(path) + ", which leaves " + std::to_string(room >> 20) + " MiB: free that room, then "
                    "export again");
            // The adapters go into the container they were trained on, and into no other: Albireo may have
            // replaced its model since.
            if (!base_model_matches(base_path, named))
                throw std::runtime_error("the model of Albireo the session fine-tuned is no longer the one it took "
                    "up");
            write_merged_model(base_path, settings, state, path);
        }
        catch (const std::invalid_argument& e)
        {
            throw std::runtime_error(std::string("the adapted model cannot be written: ") + e.what());
        }
        return true;
    }

    void training_host::export_model(const std::string& folder, const std::string& session)
    {
        std::string parameters, report;
        export_bytes(parameters, report, session);
        if (!dir_exists(folder))
            throw std::runtime_error("the folder " + folder + " does not exist");
        if (!write_file_atomic(join_path(folder, "parameters.bin"), parameters) ||
                !write_file_atomic(join_path(folder, "report.json"), report))
            throw std::runtime_error("the export cannot be written in " + folder);
        // A session of adapters also gives its model whole, the adapters merged into the weights they adapt.
        const std::string merged = join_path(folder, "model.gguf");
        if (export_merged_model(merged + ".partial", nullptr, session) && !rename_file(merged + ".partial", merged))
            throw std::runtime_error("the adapted model cannot be written in " + folder);
        std::lock_guard<std::recursive_mutex> lock(m_);
        event("master: final model and report exported to " + folder);
    }

    void training_host::purge_master(bool force, const std::string& named)
    {
        std::unique_ptr<master_runner> runner;
        std::string session;
        bool closed = false;
        installation* r = nullptr;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            check_running();
            if (masters().size() == 0)
                throw std::runtime_error("no session of a master to purge");
            session = session_named(named);
            master_slot& s = slot(session);
            if (s.publishing || s.closing)
                throw std::runtime_error("the relay is being told about the session: purge it in a moment");
            // The close or the dissolution leaves for the relay before the checkpoint that holds it goes.
            if (!force && s.runner && !s.runner->snapshot().ended)
                throw std::runtime_error("the session runs still: dissolve it first");
            if (!force && s.runner && !s.runner->snapshot().finished)
                throw waiting_for_relay("the end of the session has not reached the relay yet: purge it once it "
                    "has, or purge it on this computer alone");
            /*
                A purge that stops before its end is taken again by tick(), at a start of the roles as well, here
                alone once the administrator asked it so (0.2.0). The mark reaches the disk before anything changes:
                a record that cannot be written leaves the session as it was.
            */
            json& m = masters()[session];
            const bool purging = m["purging"].as_bool(false), alone = m["purge_alone"].as_bool(false);
            if (!purging || (force && !alone))
            {
                m["purging"] = true;
                m["purge_alone"] = force || alone;
                try
                {
                    save_record();
                }
                catch (const std::exception&)
                {
                    if (purging)
                        m["purge_alone"] = alone;
                    else
                    {
                        m.erase("purging");
                        m.erase("purge_alone");
                    }
                    throw;
                }
            }
            runner.swap(s.runner);
            closed = masters()[session]["closed"].as_bool(false);
            r = &role("master");
            s.publishing = true;   // no creation and no other purge meanwhile
        }
        if (runner)
            runner->stop();
        runner.reset();
        std::string close_error;
        if (!closed && !force)
        {
            try
            {
                r->relay->with_registration([&] { r->relay->http().close(session); });
            }
            catch (const std::exception& e)
            {
                close_error = e.what();
            }
        }
        std::unique_ptr<workspace_checkpoint_store> store;
        std::string orders;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            master_slot& s = slot(session);
            // A host stopped meanwhile leaves the purge to the host that follows it.
            if (stopped_)
            {
                s.publishing = false;
                throw std::runtime_error("the roles restarted during the purge: purge the session again");
            }
            if (!close_error.empty())
                event("master: the relay did not close the session (" + close_error + ")");
            s.pending.reset();
            store = s.store ? std::move(s.store) : store_for("master", session);
            orders = join_path(folder_, masters()[session]["orders"].str("master-" + session + ".orders"));
        }
        /*
            The checkpoint, the orders and the files of the session go outside the lock of the host (0.10.0): the
            window, the ticks and a stop never wait for a purge of the workspace or of a corpus of Pseudalis. The
            session stays marked (publishing, purging) until then, which neither a tick nor a restore takes up.
        */
        try
        {
            store->erase();
            store.reset();
            remove_file(orders);
            if (services_.purge)
                services_.purge(master_area(session));
        }
        catch (...)
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            slot(session).publishing = false;
            throw;
        }
        std::lock_guard<std::recursive_mutex> lock(m_);
        master_slot& s = slot(session);
        s.publishing = false;
        /*
            A file the workspace could not remove (held by another program) keeps the session to purge again, six
            times; its area then goes to the leftovers that tick() purges again every hour (0.2.0).
        */
        if (services_.j && !services_.j->files(master_area(session)).empty())
        {
            if (++s.purge_tries < 6)
            {
                s.purge_retry_at = services_.clock() + 600;
                throw std::runtime_error("files of the session could not be removed: purge the session again");
            }
            leave_for_later(master_area(session));
        }
        {
            // A version purged before it reached the relay gives its schema back to the version it was to replace.
            const json& record = record_;
            if (!record["masters"][session]["created"].as_bool(false))
                release_former(session);
            /*
                A session purged here alone that the relay may still hold open is closed there once the relay
                answers again, every hour for thirty days (close_forgotten(), 0.10.0): its members stop instead
                of polling it until their lease ends.
            */
            else if (force && !closed)
            {
                if (!record_["to_close"].is_object())
                    record_["to_close"] = json::object();
                if (record_["to_close"].size() < 32)
                    record_["to_close"][session] = services_.clock() + 30 * 86400;
            }
        }
        masters().erase(session);
        slots_.erase(session);
        save_record();
        event("master: session " + session + " purged" + (force ? " here alone" : ""));
    }

    // ---------------------------------------------------------------------------------------

    dlib::parameter_layout training_host::adapter_layout_of(const json& subscription)
    {
        // The layout of the adapters of the plan, as the description its master signed gives it: a student on the data
        // of its master subscribes with it before its share feeds the worker, which builds the same layout on the
        // same container, a layout of another shape failing the session there. No model is read for it.
        dlib::parameter_layout layout;
        for (const json& block : subscription["description"]["adapters"]["blocks"].elements())
            layout.add_block(static_cast<long>(block[0].as_int()), static_cast<long>(block[1].as_int()));
        return layout;
    }

    dlib::parameter_layout training_host::layout_of(const std::string& architecture)
    {
        // The layout of an architecture, from its network after a pass on a few tokens, kept for the life of the
        // host: a student on the data of its master subscribes before any corpus feeds the worker.
        const auto known = layouts_.find(architecture);
        if (known != layouts_.end())
            return known->second;
        const dlib::parameter_layout layout = architecture_layout(architecture);
        layouts_[architecture] = layout;
        return layout;
    }

    dlib::parameter_layout training_host::local_layout(const std::string& architecture)
    {
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            const auto known = layouts_.find(architecture);
            if (known != layouts_.end())
                return known->second;
        }
        const dlib::parameter_layout layout = architecture_layout(architecture);
        std::lock_guard<std::recursive_mutex> lock(m_);
        layouts_.emplace(architecture, layout);
        return layout;
    }

    std::string training_host::local_architecture_fingerprint(const std::string& architecture)
    {
        if (services_.architecture_fingerprint)
        {
            const std::string given = services_.architecture_fingerprint(architecture);
            if (!given.empty())
                return given;
        }
        return architecture_fingerprint(architecture, local_layout(architecture));
    }

    void training_host::start_student(bool resume)
    {
        const json& s = record_["student"];
        const std::string session = s["session"].as_string();
        if (!services_.worker || !services_.generation)
            throw std::runtime_error("the worker of the students is not available here");
        // The local policy of the subscription: the one it joined with, or the one its administrator set since
        // (apply_policy(), 0.10.0).
        const local_policy local = s.contains("policy") ? local_policy::from_json(s["policy"]) : services_.policy;
        std::shared_ptr<student_corpus> corpus;
        {
            // The corpus lives in the dataset of the subscription (D15), or in its session for a subscription of an
            // earlier release, which its end purges.
            std::string key = secret();
            corpus = std::make_shared<student_corpus>(*services_.j, *services_.ws, s["area"].str(session), key,
                local, master_rules::from_json(s["description"]["rules"]));
            wipe_secret(key);
            if (s["taken_back"].as_bool(false))
                corpus->taken_back();
            // A document a program writes now waits until its writing settled (0.14.0).
            corpus->set_settle(services_.settle_seconds);
            // Its near duplicates stay out of it (0.15.0).
            corpus->set_near_duplicates(services_.near_duplicates);
        }
        installation& r = role("student");
        const infrastructure_keys keys =
            derive_infrastructure_keys(record_["identity"]["fingerprint"].as_string());
        r.relay->http().set_join_key(session, keys.join_key);
        std::unique_ptr<workspace_checkpoint_store> store = store_for("student", session);
        student_session ss;
        ss.session = session;
        ss.master_sign_der = base64_decode(s["master_sign"].as_string());
        ss.master_agree_der = base64_decode(s["master_agree"].as_string());
        ss.settings = session_settings::from_description(s["description"]);
        ss.architecture = s["architecture"].as_string();
        // A session of adapters: the worker trains the adapters of the plan on the container of this computer.
        const bool low_rank = ss.architecture == "adapters";
        if (low_rank)
            ss.adapters = std::make_shared<adapter_settings>(adapters_of(s["description"]["adapters"]));
        /*
            The worker holds the tokens the memory of the computer allows (0.15.0); the adapters of a container copy
            their corpus into windows of about 32 bytes a token, which an eighth of that bound keeps within the job of
            the worker.
        */
        corpus->set_token_budget(low_rank ? services_.worker_tokens / 8 : services_.worker_tokens);
        ss.training = training_options();
        ss.training.batch = static_cast<long>(s["batch"].as_int(ss.training.batch));
        ss.training.learning_rate = s["learning_rate"].as_double(ss.training.learning_rate);
        ss.offer.memory_mb = s["memory_mb"].as_int(0);
        ss.offer.gpu_mb = s["gpu_mb"].as_int(0);
        ss.offer.tokens_per_second = s["tokens_per_second"].as_double(0);
        // The durable identity of this computer signs the keys of the subscription, under the name its master sees.
        ensure_computer();
        ss.offer.identity_pem = record_["computer"]["private"].as_string();
        ss.offer.name = record_["computer"]["name"].as_string();
        ss.seed = static_cast<unsigned long>(services_.clock());
        ss.poll_seconds = services_.student_poll_seconds;
        ss.retry_seconds = services_.retry_seconds;
        // The documents of the computer: the update clipped, with the noise, the budget and the delta of the
        // intersection of the local policy and of the rules of the master, which the master can only restrict.
        const effective_policy& effective = corpus->policy();
        const privacy_rules& privacy = effective.privacy;
        ss.privacy.local_data = true;
        ss.privacy.noise_multiplier = privacy.noise_multiplier;
        ss.privacy.max_epsilon = privacy.max_epsilon;
        ss.privacy.delta = privacy.delta;
        // What this computer spent on earlier sessions of the schema, which a subscription that starts goes on from;
        // the checkpoint of one taken up holds it already.
        {
            const json& record = record_;
            ss.prior_spending = base64_decode(record["spent"][s["lineage"].str(session)]["accountant"].as_string());
        }
        if (effective.generated)
        {
            /*
                The dialogues this computer writes with the teachers of its master (D25), on questions of the
                component alone, which tell nothing of the computer: the updates go without noise, with their losses
                and their curvature, as on the data of a master. Examples written on segments of its documents as
                well (D30) tell of them: the updates then go clipped and noised, as on its documents. The engine
                subscribes on the layout of the architecture, or of the adapters of a fine tuning, before a dialogue
                is written.
            */
            ss.privacy.local_data = effective.generated_documents;
            ss.layout = low_rank ? adapter_layout_of(s) : layout_of(s["architecture"].as_string());
        }
        if (effective.master_data)
        {
            // The share of the data of the master, which the master already holds: the updates go without noise,
            // with their losses and their curvature. The engine subscribes on the layout of the architecture, and
            // the corpus receives the share when it comes.
            ss.privacy.local_data = false;
            ss.master_data = true;
            // The share within the policy of this computer, the size the description announced, which the join
            // checked against the room of the workspace, and what a session carries.
            ss.data_limit = effective.accept_master_data ? effective.master_data_mb << 20 : 0;
            const long long announced = s["description"]["data"]["largest_mb"].as_int(0) << 20;
            if (announced > 0)
                ss.data_limit = std::min(ss.data_limit, announced);
            ss.data_limit = std::min(ss.data_limit, max_master_data_bytes + (max_master_data_bytes >> 4));
            ss.data_receiver = [corpus](student_engine::documents_ptr share) { corpus->set_master_data(share); };
            ss.layout = low_rank ? adapter_layout_of(s) : layout_of(s["architecture"].as_string());
        }
        // The tokenizer of the session, which an architecture of more than 256 tokens learns with: it comes with
        // the state, the engine subscribes on the layout of the architecture, and the corpus receives it.
        const std::string tokenizer_digest = s["description"]["tokenizer"]["digest"].as_string();
        if (!tokenizer_digest.empty())
        {
            ss.tokenizer_digest = tokenizer_digest;
            ss.tokenizer_receiver = [corpus](student_engine::tokenizer_ptr t) { corpus->set_tokenizer(t); };
            ss.layout = layout_of(s["architecture"].as_string());
        }
        ss.store = store.get();
        ss.corpus_revision = [corpus] { return corpus->revision(); };
        ss.corpus_additions = [corpus] { return corpus->additions(); };
        /*
            The corpus of the subscription takes at most the budget of the workspace less what its checkpoints need
            (0.10.0), on the parameters the join counts, those of the adapters of a fine tuning or of the architecture:
            its inventory never takes the room of a checkpoint.
        */
        if (services_.ws)
        {
            // An architecture this version does not hold fails further on; its share keeps the layout of the engine.
            size_t parameters = ss.layout.size();
            try
            {
                parameters = low_rank ? adapter_layout_of(s).size() : layout_of(ss.architecture).size();
            }
            catch (const std::exception&)
            {
            }
            corpus->set_share(std::max<long long>(1, services_.ws->budget() - checkpoint_reserve(parameters)));
        }
        const auto feed = services_.feed;
        const std::string architecture = ss.architecture;
        // The container of a session of adapters, which the worker reads for its tokenizer and its weights: still the
        // one the join checked, by its size and its time of writing, or checked whole again before each feed.
        const std::string container = low_rank ? s["base_path"].as_string() : std::string();
        const base_model named = low_rank ? named_model(s["description"]["base_model"]) : base_model();
        // The time of writing of the container when it was last checked whole, which each check moves; a time that
        // cannot be read tells nothing.
        struct checked_container
        {
            std::mutex m;
            long long written = -1;
        };
        const std::shared_ptr<checked_container> checked = std::make_shared<checked_container>();
        checked->written = s["base_written"].as_int(-1);
        std::function<void(worker_client&)> give;
        // The hook of the tests feeds the documents of the computer; the share of a master and the dialogues of the
        // computer go through the corpus.
        /*
            The dialogues a student writes for a fine tuning, or on its documents as well (D30), are examples whose
            questions the loss leaves out; those of a distillation of the questions of the component are learned
            whole, as text, and so are the texts of a foundation (D18).
        */
        const bool examples = effective.generated && !corpus->mixes() &&
            (s["description"]["objective"].as_string() == "fine_tuning" || effective.generated_documents);
        const bool hooked = feed && !effective.master_data && !effective.generated;
        if (hooked)
            give = [feed, session](worker_client& client) { feed(client, session); };
        else
        {
            /*
                The documents an inventory adds reach a model of the component without building it anew, and a
                corpus beyond the bound of the worker a slice at a time (0.15.0); the adapters of a container copy
                their windows and are built anew.
            */
            if (!low_rank)
                ss.corpus_append = [corpus](worker_client& client) { return corpus->append(client); };
            ss.corpus_trained = [corpus](double tokens) { corpus->count_trained(tokens); };
            ss.corpus_slice_done = [corpus] { return corpus->slice_done(); };
            ss.corpus_next_slice = [corpus] { corpus->next_slice(); };
        }
        // The chunks of the last feed the events told, so that each count is told once.
        const std::shared_ptr<std::atomic<long long>> chunks_told = std::make_shared<std::atomic<long long>>(0);
        if (!hooked)
            give = [this, session, corpus, architecture, container, named, checked, examples, chunks_told](
                    worker_client& client) {
                if (!container.empty())
                {
                    const long long written = base_model_written(container);
                    bool same = static_cast<long long>(file_size(container)) == named.bytes && written >= 0;
                    {
                        std::lock_guard<std::mutex> lock(checked->m);
                        same = same && written == checked->written;
                    }
                    if (!same)
                    {
                        if (!base_model_matches(container, named))
                            throw worker_failure("the model of the session changed on this computer since it joined: "
                                "its adapters wait for the model they train on");
                        std::lock_guard<std::mutex> lock(checked->m);
                        checked->written = written;
                    }
                }
                corpus->feed(client, architecture, container, examples);
                /*
                    The chunks of the probabilities of the teachers the worker holds once fed (0.18.0), told from the
                    thread of the runner as the generation tells its events, when their count changes: a session
                    without them tells nothing, and one whose chunks the bound of the worker left out tells 0.
                */
                const long long chunks = corpus->fed_chunks();
                if (chunks_told->exchange(chunks) != chunks)
                {
                    std::lock_guard<std::recursive_mutex> lock(m_);
                    event("student: the worker of session " + session + " holds " + std::to_string(chunks) +
                        (chunks == 1 ? " chunk" : " chunks") + " of the probabilities of its teachers");
                }
            };
        // Through the meter of the student role: the bytes of a day stay within what the policy lets it exchange.
        std::unique_ptr<student_runner> runner(new student_runner(student_meter(), *services_.worker,
            *services_.generation, give, ss, services_.clock));
        // How the storage of this computer stands, which its master reads (set_storage(), 0.10.0).
        runner->set_storage(storage_);
        const bool resumed = resume && store->exists();
        if (resumed)
        {
            try
            {
                runner->restore();
            }
            catch (const std::exception& e)
            {
                // A checkpoint out of its form ends the subscription here, and so does one that three starts could
                // not read: tick() purges it. A failure of the disk or of DPAPI is tried again later (restart_seconds).
                const long long failures = record_["student"]["restore_failures"].as_int(0) + 1;
                if (dynamic_cast<const schema_error*>(&e) != nullptr || failures >= 3)
                {
                    record_["student"]["ended"] = "restore_failed";
                    save_record();
                    event("student: the checkpoint of session " + session + " cannot be read (" + e.what() +
                        "); the subscription ends here");
                    return;
                }
                record_["student"]["restore_failures"] = failures;
                save_record();
                restart_student_at_ = services_.clock() + services_.restart_seconds;
                event("student: the checkpoint of session " + session + " cannot be read now (" + e.what() +
                    "); taken again in " + std::to_string(services_.restart_seconds) + " s");
                return;
            }
            if (record_["student"].contains("restore_failures"))
            {
                record_["student"].erase("restore_failures");
                save_record();
            }
        }
        else
        {
            store->erase();
        }
        /*
            A subscription to a form of its architecture that this release builds otherwise (the description its
            master signed under an earlier release, 0.13.0) fits no network of this program: it leaves its session
            now, rather than refuse the state of every round, and a subscription to a session of this release takes
            its place.
        */
        if (!low_rank && !s.contains("leaving") && find_architecture(ss.architecture))
        {
            const std::string refused = architecture_refusal(ss.architecture,
                s["description"]["architecture"]["fingerprint"].as_string(),
                local_architecture_fingerprint(ss.architecture));
            if (!refused.empty())
            {
                record_["student"]["leaving"] = "abandoned";
                save_record();
                event("student: " + refused + "; the subscription leaves session " + session);
            }
        }
        if (s.contains("leaving"))
            runner->leave(s["leaving"].as_string());
        // The generation of the dialogues, which follows the teacher the engine gives (follow_generation()); a
        // subscription that leaves writes none.
        std::unique_ptr<student_generation> generation;
        if (effective.generated && !s.contains("leaving"))
        {
            /*
                The dialogues take the room of the workspace beyond what the checkpoints of the subscription need:
                32 bytes a parameter, which hold its parts twice while a new checkpoint replaces the former, and
                64 MiB, less what its parts hold already. The join checked the same sum.
            */
            const long long reserve = checkpoint_reserve(ss.layout.size());
            workspace* ws = services_.ws;
            journal* j = services_.j;
            const std::string parts = "models/" + session + "/";
            std::function<long long()> room;
            if (ws && j)
                room = [ws, j, session, parts, reserve] {
                    long long held = 0;
                    for (const file_entry& f : j->files(session))
                        if (f.path.compare(0, parts.size(), parts) == 0)
                            held += std::max(f.planned, f.size);
                    return ws->budget() - ws->used() - std::max(0LL, reserve - held);
                };
            // The policy of the subscription, whose change starts the subscription again (apply_policy(), 0.10.0).
            distillation_settings settings = generation_settings(s["description"]["distillation"]);
            // The answers of a session of adapters keep within their bound: its examples take 1024 tokens at most.
            settings.bounded_answers = low_rank;
            const std::vector<std::string> languages = settings.languages;
            generation.reset(new student_generation(services_.teachers, corpus, session, settings,
                [local] { return local; },
                // From the thread of the generation: the list of the events is read by the window under the lock.
                [this](const std::string& text) {
                    std::lock_guard<std::recursive_mutex> lock(m_);
                    event(text);
                },
                services_.clock, room,
                // The texts of the documents of this computer the examples are written on (D30), in the languages
                // of the session, 8 MiB at most.
                [corpus, languages](std::vector<std::string>* texts, std::vector<std::string>* sources) {
                    return corpus->passages(texts, 8u << 20, languages, sources);
                }));
        }
        corpus_ = corpus;
        ++corpus_serial_;
        corpus_at_ = s["corpus_at"].as_int(0);
        // An inventory this subscription took before a restart of the service: the corpus holds what it found.
        if (corpus_at_ > 0)
            corpus->mark_inventoried();
        student_store_ = std::move(store);
        // Told before the threads start: nothing that can throw follows a thread started (0.10.0).
        event(std::string("student: session ") + session + (resumed ? " resumed from its checkpoint" : " joined"));
        student_runner_ = std::move(runner);
        upload_told_count_ = 0;
        // Where the configuration of the students stands on this computer, which its master reads from the reports
        // of each subscription (0.14.0).
        {
            const json& kept = record_;
            if (kept["managed_state"].is_object())
            {
                try
                {
                    student_runner_->set_managed_state(kept["managed_state"]);
                }
                catch (const std::exception&)
                {
                    record_.erase("managed_state");
                }
            }
        }
        student_runner_->start();
        generation_ = std::move(generation);
        if (generation_)
        {
            // The documents the inventories of the subscription found, which its count of dialogues follows.
            generation_->set_documents(s["documents_base"].as_int(0), s["corpus_documents"].as_int(0));
            generation_->start();
        }
    }

    namespace
    {
        /*
            The spending an entry of the record holds; an entry that cannot be read counts as one budget of the
            policy that reads it (a pure release of that epsilon, at least the budget whatever the delta), never as
            nothing spent and never as a computer locked out for good.
        */
        dlib::privacy_accountant spending_in(const json& entry, double budget)
        {
            dlib::privacy_accountant spent;
            const std::string bytes = base64_decode(entry["accountant"].as_string());
            if (bytes.empty())
                return spent;
            try
            {
                std::istringstream in(bytes);
                deserialize(spent, in);   // found with the class, where dlib declares it
            }
            catch (const std::exception&)
            {
                spent.clear();
                spent.add_pure(budget);
            }
            return spent;
        }
    }

    std::string training_host::schema_refusal(const json& body, const std::string& session, const local_policy& local,
        bool own_accord)
    {
        /*
            Why this computer does not join the session of that description, empty when it may. On the documents
            of this computer, the budget of a schema goes on from what its earlier sessions spent, and a schema
            whose budget is spent is joined no more. Without its administrator, by a look or a move, it joins no
            schema its administrator left, and none once the schemas of its master together spent four budgets:
            a master that names each session a new schema gains no more than that.
        */
        const std::string lineage = body["schema"]["lineage"].str(session);
        effective_policy e;
        try
        {
            e = intersect(local, master_rules::from_json(body["rules"]));
        }
        catch (const std::exception&)
        {
            return std::string();   // the join refuses such rules with its own reason
        }
        std::lock_guard<std::recursive_mutex> lock(m_);
        const json& record = record_;
        if (own_accord && record["left_schemas"].contains(lineage))
            return "the administrator of this computer left the schema of this session: it joins it again on request "
                "only";
        // Neither the data of a master nor the dialogues of its teachers spend a budget on the documents here, unless
        // the students write examples on their documents.
        if (e.master_data || (e.generated && !e.generated_documents) || e.privacy.max_epsilon <= 0)
            return std::string();
        const double budget = e.privacy.max_epsilon;
        if (record["spent"].contains(lineage) &&
                spending_in(record["spent"][lineage], budget).epsilon(e.privacy.delta) >= budget)
            return "this computer spent the privacy budget its protection gives the schema of this session";
        if (own_accord)
        {
            // What the schemas of the master this computer pinned spent, those the record folded included, in
            // epsilon: four budgets of the policy at most, whatever the number of schemas.
            const std::string pinned = record["identity"]["fingerprint"].as_string();
            dlib::privacy_accountant total = spending_in(record["spent_folded"][pinned], budget);
            for (const auto& entry : record["spent"].items())
                if (entry.second["master"].as_string() == pinned)
                    total.compose(spending_in(entry.second, budget));
            if (total.epsilon(e.privacy.delta) >= 4 * budget)
                return "the schemas of this master spent four times the privacy budget of this computer: its "
                    "administrator joins them again on request only";
        }
        return std::string();
    }

    std::string training_host::policy_fit(const json& body, const std::string& session, const local_policy& local)
    {
        // Why the local policy keeps this computer out of the session of that description, empty when it fits: the
        // checks of a join that the policy alone decides, which a policy changed during a subscription meets too.
        effective_policy e;
        try
        {
            e = intersect(local, master_rules::from_json(body["rules"]));
        }
        catch (const std::exception& ex)
        {
            return ex.what();
        }
        const std::string refused = schema_refusal(body, session, local, false);
        if (!refused.empty())
            return refused;
        if (e.generated)
        {
            if (!local.teacher_generation)
                return "this session has its students write their dialogues with the generative models of their "
                    "Albireo, which the policy of this computer does not allow";
            // Examples on the documents of this computer as well (D30): its policy lets its teachers read them and
            // gives them, or it joins not.
            if (e.generated_documents && !local.teacher_documents)
                return "this session has the teachers of its students write examples on their documents, which the "
                    "policy of this computer does not allow";
            if (e.generated_documents && !e.local_documents)
                return "this session has its students write examples on their documents, which the policy of this "
                    "computer does not give";
        }
        else if (e.master_data)
        {
            if (e.master_data_mb <= 0)
                return "the policy of this computer takes no data of a master";
            const long long largest_mb = body["data"]["largest_mb"].as_int(0);
            if (largest_mb > e.master_data_mb)
                return "a share of this session holds " + std::to_string(largest_mb) + " MB, beyond the " +
                    std::to_string(e.master_data_mb) + " MB of data of a master the policy of this computer takes";
        }
        else if (!e.local_documents)
            return "this session brings no data of its master, and the policy of this computer gives it none of its "
                "documents";
        // The secure aggregation of a session bounds the noise of its students, which the protection of this computer
        // may exceed.
        const session_settings settings = session_settings::from_description(body);
        if (!e.master_data && settings.secure_aggregation && e.privacy.noise_multiplier > settings.secure_noise_limit)
            return "the protection of this computer adds a noise beyond the limit that the secure aggregation of this "
                "session allows its students: lower it, or join another session";
        return std::string();
    }

    std::string training_host::apply_policy(const local_policy& policy)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        // A host that stopped writes no record: the next host takes the policy from the service (0.10.0).
        if (stopped_)
            return std::string();
        set_policy(policy);
        return fit_subscription(policy);
    }

    std::string training_host::fit_subscription(const local_policy& policy)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        const json& kept = record_;
        if (!kept.contains("student") || kept["student"].contains("ended") || kept["student"].contains("leaving"))
            return std::string();
        json& s = record_["student"];
        const std::string session = s["session"].as_string();
        const local_policy former = s.contains("policy") ? local_policy::from_json(s["policy"]) : policy;
        const std::string why = policy_fit(s["description"], session, policy);
        if (!why.empty())
        {
            // The subscription leaves as its administrator would, its master told; its schema is not left for good.
            s["leaving"] = "policy_changed";
            save_record();
            if (student_runner_)
                student_runner_->leave("policy_changed");
            event("student: the policy of this computer no longer fits session " + session + " (" + why + "); the "
                "subscription leaves and purges");
            return why;
        }
        const master_rules rules = master_rules::from_json(s["description"]["rules"]);
        const effective_policy before = intersect(former, rules), after = intersect(policy, rules);
        s["policy"] = policy.to_json();
        /*
            Documents or a protection that change: the subscription starts again with the new policy at the next
            tick, its corpus read anew from a dataset of that policy when its documents change (restart_student()).
            A quota alone holds at once (set_policy()).
        */
        const bool documents = before.corpus_fingerprint() != after.corpus_fingerprint();
        const bool corpus_pending = static_cast<const json&>(s)["policy_restart"].as_string() == "corpus";
        /*
            What the teachers of the subscription may be and read, which no fingerprint carries: the generation takes
            the policy at its start, and starts again for a change of it (0.10.0).
        */
        const bool teachers = former.teacher_generation != policy.teacher_generation ||
            former.teacher_documents != policy.teacher_documents ||
            former.refused_licenses != policy.refused_licenses;
        if (documents || teachers || before.fingerprint() != after.fingerprint())
            s["policy_restart"] = std::string(documents || corpus_pending ? "corpus" : "protection");
        save_record();
        if (s.contains("policy_restart"))
            event(std::string("student: the policy of this computer changed during session ") + session + "; the "
                "subscription takes it at once" + (documents ? ", its documents read anew" : ""));
        return std::string();
    }

    void training_host::restart_student()
    {
        std::unique_ptr<student_runner> runner;
        std::unique_ptr<student_generation> generation;
        std::shared_ptr<student_corpus> corpus;
        std::unique_ptr<workspace_checkpoint_store> store;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            const json& kept = record_;
            if (stopped_ || finishing_ || !kept["student"].contains("policy_restart") ||
                    kept["student"].contains("ended") || kept["student"].contains("leaving"))
                return;
            runner.swap(student_runner_);
            generation.swap(generation_);
            corpus.swap(corpus_);
            store.swap(student_store_);
            corpus_at_ = 0;
            // No end of the subscription and no other start while the former runner stops.
            finishing_ = true;
        }
        /*
            Stopped outside the lock as at the end of a subscription, its checkpoint kept: the runner of the next start
            takes the session up from it. A failure meanwhile never leaves the host waiting for that end (0.10.0): the
            subscription starts again whatever happened, a minute later.
        */
        std::string failure;
        try
        {
            if (generation)
                generation->stop();
            generation.reset();
            if (corpus)
                corpus->cancel();
            if (corpus && services_.end_inventory)
                services_.end_inventory();
            if (runner)
            {
                runner->stop();
                // The last update it sealed before it stopped, told before the runner of the next start counts from
                // 0 (0.12.0).
                std::lock_guard<std::recursive_mutex> lock(m_);
                try
                {
                    tell_upload(*runner);
                }
                catch (const std::exception&)
                {
                }
            }
            runner.reset();
            if (corpus)
                corpus->wait_idle();
            corpus.reset();
            store.reset();
        }
        catch (const std::exception& e)
        {
            failure = e.what();
        }
        std::lock_guard<std::recursive_mutex> lock(m_);
        finishing_ = false;
        const json& kept = record_;
        if (stopped_ || !kept.contains("student"))
            return;
        // tick() starts it again at once with what the record holds, a minute later after a failure.
        restart_student_at_ = services_.clock() + (failure.empty() ? 0 : 60);
        if (!failure.empty())
            event("student: the subscription stopped badly before it starts again (" + failure + ")");
        const json before = record_;
        json& s = record_["student"];
        const bool reread = static_cast<const json&>(s)["policy_restart"].as_string() == "corpus";
        s.erase("policy_restart");
        try
        {
            if (reread && !s.contains("ended"))
            {
                // The dataset of the former policy goes (release_dataset()), and the subscription takes one of the new.
                release_dataset(s);
                for (const char* name : {"area", "taken_back", "corpus_documents", "corpus_at", "documents_base"})
                    s.erase(name);
                assign_dataset(s, local_policy::from_json(s["policy"]));
            }
            save_record();
        }
        catch (const std::exception& e)
        {
            // The record as it was, its restart still asked: the next tick takes it again (restart_student()).
            record_ = before;
            restart_student_at_ = 0;
            event(std::string("student: the record of the restart of the subscription cannot be written (") +
                e.what() + "); it is tried again");
            return;
        }
        event(std::string("student: the subscription starts again under the new policy") +
            (reread ? ", its corpus read anew" : ""));
    }

    json training_host::join_session(const student_request& req)
    {
        installation* r = nullptr;
        json ends = json::object();
        local_policy local;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            check_running();
            if (record_.contains("student"))
                throw std::runtime_error("this computer is subscribed to a session already");
            ensure_computer();
            r = &role("student");
            if ((req.automatic || req.moved) && record_["ends"].is_object())
                ends = record_["ends"];
            local = services_.policy;
        }
        /*
            The sessions of the master this computer pinned, under the lookup its fingerprint derives,
            and the description of the one to join, which that identity has to have signed: a host able
            to write to the relay cannot pass a session of its own for one of this master.
        */
        const identity_state identity = identity_in_force();
        if (identity.revoked)
            throw std::runtime_error("the identity of the master of this infrastructure is revoked: pin the "
                "one that follows it before joining a session");
        const infrastructure_keys keys = derive_infrastructure_keys(identity.fingerprint);
        const std::vector<session_entry> entries = r->relay->with_registration([&] {
            return r->relay->http().directory(keys.lookup_id);
        });
        // The session named, or the last one its master opened; a look of the computer on its own leaves aside
        // a session that turned it away lately and one its administrator left.
        /*
            Among the sessions of the pool, a computer that names none joins the default schema, whose
            description says so, or else the last session its master opened: its master assigns it from there.
        */
        const session_entry* found = nullptr;
        bool set_aside = false, found_default = false;
        std::string refused_here;   // why a schema was passed over, which the look tells when nothing is left
        for (const session_entry& e : entries)
        {
            if (e.state != "open" || (!req.session.empty() && e.session != req.session))
                continue;
            // A move of its master passes over a session that turned the computer away lately, never over one
            // left for good.
            if (ends.contains(e.session) && (ends[e.session]["left"].as_bool(false) ||
                    (!req.moved && services_.clock() < ends[e.session]["until"].as_int(0))))
            {
                set_aside = true;
                continue;
            }
            if (!req.session.empty())
            {
                found = &e;
                continue;
            }
            bool is_default = false;
            try
            {
                // A session of a master of an earlier version names no schema: it is the one of its pool.
                const json body = open_description(e.description, e.session, identity).body;
                is_default = !body.contains("schema") || body["schema"]["default"].as_bool(false);
                // A schema its administrator left, or whose budget it spent, is no schema to ask on its own: the
                // computer asks another one, where its master sees it.
                const std::string why = schema_refusal(body, e.session, local, req.automatic || req.moved);
                if (!why.empty())
                {
                    if (refused_here.empty())
                        refused_here = why;
                    set_aside = true;
                    continue;
                }
            }
            catch (const std::exception&)
            {
                continue;   // a description this computer cannot take is no session for it
            }
            if (!found || (is_default && !found_default) ||
                    (is_default == found_default && e.created > found->created))
            {
                found = &e;
                found_default = is_default;
            }
        }
        if (!found)
            throw std::runtime_error(!refused_here.empty() ? refused_here : set_aside ? "the session of the master of "
                "this infrastructure has turned this computer away for now" : req.session.empty() ? "the master of "
                "this infrastructure has no open session" : "the directory lists no such open session");
        const envelope desc = open_description(found->description, found->session, identity);
        const std::string architecture = desc.body["architecture"]["id"].as_string();
        // The schema of the session, by the session of its first version: a schema its administrator left is joined
        // again on its request only, whatever version its master opens since.
        const std::string lineage = desc.body["schema"]["lineage"].str(found->session);
        {
            const std::string refused = schema_refusal(desc.body, found->session, local, req.automatic || req.moved);
            if (!refused.empty())
                throw std::runtime_error(refused);
            // What the policy of this computer alone keeps it out of (policy_fit(), 0.10.0).
            const std::string unfit = policy_fit(desc.body, found->session, local);
            if (!unfit.empty())
                throw std::runtime_error(unfit);
        }
        /*
            A session of adapters fine-tunes a model of Albireo, which this computer holds when its own
            Albireo installed the same bytes: found by their digest and their size, then read whole once
            to check them. The master sends no model and reads no file of this computer.
        */
        const bool low_rank = architecture == "adapters";
        if (!low_rank && !find_architecture(architecture))
            throw std::runtime_error("this component does not hold the architecture " + architecture);
        /*
            A release that builds the architecture otherwise than the release of the master cannot train with it:
            the fingerprint its description publishes, against the one this release computes (0.13.0). A session of
            adapters names the model of Albireo by its digest instead.
        */
        if (!low_rank)
        {
            const std::string refused = architecture_refusal(architecture,
                desc.body["architecture"]["fingerprint"].as_string(), local_architecture_fingerprint(architecture));
            if (!refused.empty())
                throw std::runtime_error(refused);
        }
        // The settings of the session are read now, so that a description out of its schema is refused here.
        session_settings::from_description(desc.body);
        // An architecture of more than 256 tokens needs the tokenizer of the session, which its description names.
        if (!low_rank && find_architecture(architecture)->vocabulary != 256 &&
                !desc.body["tokenizer"].contains("digest"))
            throw std::runtime_error("this session of " + architecture + " gives no tokenizer");
        // The data the session trains on: the documents of this computer, or a share of the data of its master,
        // as the policy of this computer allows (policy_fit()); a policy changed during the subscription holds at
        // once (apply_policy(), 0.10.0).
        {
            const effective_policy e = intersect(local, master_rules::from_json(desc.body["rules"]));
            if (e.generated)
            {
                /*
                    A distillation whose students write their dialogues with the generative models of their own
                    Albireo (D25): the policy of this computer allows it, and the workspace holds the dialogues of a
                    teacher, a dialogue taking its answer in tokens of four bytes at most and its question.
                */
                if (!services_.teachers.prepare || !services_.teachers.ask || !services_.teachers.release)
                    throw std::runtime_error("this session has its students write their dialogues with the generative "
                        "models of their Albireo, which this computer does not offer");
                if (services_.teachers.present && !services_.teachers.present())
                    throw std::runtime_error("this session has its students write their dialogues with the generative "
                        "models of their Albireo, which is not installed on this computer");
                // The dialogues of a teacher, and the checkpoints of the subscription beside them: the parameters of
                // the architecture, or of the adapters of a fine tuning.
                distillation_settings g = generation_settings(desc.body["distillation"]);
                g.bounded_answers = low_rank;
                const long long dialogues = g.dialogues * student_generation::dialogue_bytes(g);
                long long parameters = 0;
                if (low_rank)
                {
                    for (const json& block : desc.body["adapters"]["blocks"].elements())
                        parameters += block[0].as_int(0) * block[1].as_int(0);
                }
                else
                    parameters = static_cast<long long>(local_layout(architecture).size());
                const long long need = dialogues + checkpoint_reserve(static_cast<size_t>(parameters));
                const long long room = services_.ws ? services_.ws->budget() - services_.ws->used() : -1;
                if (room >= 0 && need > room)
                    throw std::runtime_error("the workspace leaves " + std::to_string(room >> 20) + " MiB; the "
                        "dialogues of a teacher of this session take up to " + std::to_string(dialogues >> 20) +
                        " MiB, and its checkpoints " + std::to_string((need - dialogues) >> 20) + " MiB");
            }
            else if (e.master_data)
            {
                const long long largest_mb = desc.body["data"]["largest_mb"].as_int(0);
                // The share goes into the checkpoint of the subscription, within the budget of the workspace, where
                // a share received again is written before the former one goes.
                const long long room = services_.ws ? services_.ws->budget() - services_.ws->used() : -1;
                if (room >= 0 && 2 * (largest_mb << 20) > room)
                    throw std::runtime_error("the workspace leaves " + std::to_string(room >> 20) + " MiB; a share "
                        "of this session holds " + std::to_string(largest_mb) + " MB");
            }
        }
        /*
            A session of adapters fine-tunes a model of Albireo, which this computer holds when its own Albireo
            installed the same bytes: found by their digest and their size, then read whole once to check them,
            after the policy of this computer took the session, and again only once the file changed.
        */
        std::string base_path;
        long long base_written = -1;
        if (low_rank)
        {
            const base_model named = named_model(desc.body["base_model"]);
            const std::string model = readable(desc.body["base_model"]["id"].as_string(), 128);
            if (!services_.find_base_model)
                throw std::runtime_error("this session fine-tunes the model " + model + " of Albireo, which is not "
                    "available on this computer");
            base_path = services_.find_base_model(named.digest, named.bytes);
            if (base_path.empty())
                throw std::runtime_error("this session fine-tunes the model " + model + " of Albireo, which this "
                    "computer does not hold: install it in Albireo, then join");
            base_written = base_model_written(base_path);
            bool checked = false;
            {
                std::lock_guard<std::recursive_mutex> lock(m_);
                const auto found_model = checked_models_.find(base_path);
                if (found_model != checked_models_.end() && base_written >= 0)
                {
                    const json& known = found_model->second;
                    checked = known["digest"].as_string() == named.digest && known["bytes"].as_int(-1) == named.bytes &&
                        known["written"].as_int(-2) == base_written;
                }
            }
            if (!checked)
            {
                if (!base_model_matches(base_path, named))
                    throw std::runtime_error("the copy of the model " + model + " of this computer is not the one the "
                        "session fine-tunes");
                json known = json::object();
                known["digest"] = named.digest;
                known["bytes"] = named.bytes;
                known["written"] = base_written;
                std::lock_guard<std::recursive_mutex> lock(m_);
                if (checked_models_.size() >= 16)
                    checked_models_.clear();
                checked_models_[base_path] = known;
            }
        }
        json s = json::object();
        s["session"] = found->session;
        s["lineage"] = lineage;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            const json& kept = record_;
            s["pinned"] = kept["identity"]["fingerprint"].as_string();
        }
        s["master_sign"] = desc.body["keys"]["sign"].as_string();
        s["master_agree"] = desc.body["keys"]["agree"].as_string();
        s["description"] = desc.body;
        s["architecture"] = architecture;
        if (low_rank)
        {
            s["base_path"] = base_path;
            s["base_written"] = base_written;
        }
        s["title"] = desc.body["title"].as_string();
        s["memory_mb"] = req.offer.memory_mb;
        s["gpu_mb"] = req.offer.gpu_mb;
        s["tokens_per_second"] = req.offer.tokens_per_second;
        s["batch"] = static_cast<long long>(req.training.batch);
        s["learning_rate"] = req.training.learning_rate;
        // The files that a former subscription to the same session left, purged first outside the lock (0.2.0): no
        // subscription writes among them.
        take_back_leftover(found->session);
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        if (record_.contains("student"))
            throw std::runtime_error("this computer is subscribed to a session already");
        // A look on its own, or a move, that the administrator overtook meanwhile subscribes nothing.
        const json& kept = record_;   // read only: a move cleared meanwhile is not written back as empty
        if ((req.automatic || req.moved) && (!joins_on_its_own() ||
                identity_in_force().fingerprint != identity.fingerprint ||
                (req.moved && kept["next_session"].as_string() != req.session)))
            throw std::runtime_error("this computer no longer takes part on its own in the sessions of this master");
        /*
            A policy the administrator replaced while the join looked for its session is not the one to freeze: the
            join stops, and the next look, or the next request of the administrator, takes the policy in force.
        */
        if (services_.policy.to_json().dump() != local.to_json().dump())
            throw std::runtime_error("the local policy changed while this computer joined the session: join again");
        s["policy"] = local.to_json();
        // The files a former subscription to the same session left went first, and no purge of them runs now.
        {
            bool listed = leftovers_busy_.count(found->session) > 0;
            for (const json& a : kept["leftover_areas"].elements())
                listed = listed || a.as_string() == found->session;
            if (listed)
                throw std::runtime_error("the files of a former subscription to this session are being purged: join "
                    "it again in a moment");
        }
        // The documents of this computer stay between the sessions of one schema of its master (D15).
        assign_dataset(s, local);
        record_["student"] = s;
        // The administrator of a computer that leads its infrastructure joins from it: its looks join on their own
        // from then on, until the administrator leaves (0.10.0).
        if (!req.automatic && !req.moved && is_master())
            record_["computer"]["self_student"] = true;
        // A join of the administrator leaves no move of the master waiting for after it.
        if (!req.moved)
        {
            record_.erase("next_session");
            record_.erase("next_session_tries");
        }
        // The administrator joins the schema again: its looks and the moves of its master may take it there.
        if (!req.automatic && !req.moved && record_["left_schemas"].is_object())
            record_["left_schemas"].erase(lineage);
        save_record();
        try
        {
            start_student(false);
        }
        catch (...)
        {
            /*
                A runner that started before the failure is stopped and purged by finish_student() outside the lock,
                as any end (0.10.0): its subscription stays in the record, ended. Otherwise the dataset the join took
                is no longer held: its purges reach it again.
            */
            if (student_runner_)
            {
                record_["student"]["ended"] = "start_failed";
                save_record();
                throw;
            }
            if (record_["student"].contains("area"))
                dataset_registry(record_["datasets"]).release(record_["student"]["area"].as_string(),
                    services_.clock(), true);
            record_.erase("student");
            save_record();
            throw;
        }
        json out = json::object();
        out["session"] = found->session;
        out["title"] = s["title"];
        return out;
    }

    void training_host::leave(bool force)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        if (!record_.contains("student"))
            throw std::runtime_error("this computer is subscribed to no session");
        if (record_["student"].contains("ended"))
            return;
        // The administrator leaves: no move of its master sends the computer anywhere meanwhile, and a computer that
        // leads its infrastructure joins its sessions on request only from then on (0.10.0).
        record_.erase("next_session");
        record_.erase("next_session_tries");
        if (static_cast<const json&>(record_)["computer"].is_object())
            record_["computer"].erase("self_student");
        if (force)
        {
            // The subscription purges at once, its runner stopped there: the master is told nothing.
            record_["student"]["ended"] = "student_left";
            record_["student"]["leaving"] = "student_left";
            save_record();
            event("student: leaving the session here alone; the subscription purges");
            return;
        }
        if (record_["student"].contains("leaving"))
            throw waiting_for_relay("the request to leave waits for the relay: leave on this computer alone, the "
                "master told nothing, or wait");
        // Written first: a stop of the service before the runner sends the unsubscription keeps the request.
        record_["student"]["leaving"] = "student_left";
        save_record();
        if (student_runner_)
            student_runner_->leave("student_left");
        event("student: leaving the session; the subscription purges");
    }

    void training_host::set_storage(const std::string& state)
    {
        if (state != "ok" && state != "low" && state != "full")
            return;
        std::lock_guard<std::recursive_mutex> lock(m_);
        storage_ = state;
        if (student_runner_)
            student_runner_->set_storage(state);
    }

    void training_host::worker_ready()
    {
        // Called from the loop of the protection, which never waits for the lock of the host: a lock held now leaves
        // the wake to the next tick.
        std::unique_lock<std::recursive_mutex> lock(m_, std::try_to_lock);
        if (!lock.owns_lock())
        {
            worker_ready_ = true;
            return;
        }
        worker_ready_ = false;
        if (student_runner_)
            student_runner_->wake();
    }

    std::string training_host::subscription_unfit(const local_policy& policy)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        const json& kept = record_;
        if (!kept.contains("student") || kept["student"].contains("ended") || kept["student"].contains("leaving"))
            return std::string();
        return policy_fit(kept["student"]["description"], kept["student"]["session"].as_string(), policy);
    }

    void training_host::set_policy(const local_policy& policy)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        services_.policy = policy;
        // A computer without a subscription looks for a session at once under the new policy (0.10.0).
        next_look_at_ = 0;
        if (student_meter_)
            student_meter_->set_quota(policy.daily_transfer_mb << 20);
        // A dataset kept between sessions outlives no local policy it was read under (D15): one that the policy
        // would read otherwise goes, the one of a subscription at the end of that subscription.
        dataset_registry sets(record_["datasets"]);
        const size_t set = sets.purge_unless([&](const json& d) {
            try
            {
                return intersect(policy, master_rules::from_json(d["rules"])).corpus_fingerprint() ==
                    d["corpus"].as_string();
            }
            catch (const std::exception&)
            {
                return false;
            }
        });
        if (set > 0)
        {
            save_record();
            event("student: the local policy changed; the datasets kept between sessions under the former one are "
                "purged");
        }
    }

    void training_host::assign_dataset(json& subscription, const local_policy& local)
    {
        // The caller holds m_, and no subscription runs.
        const json& s = subscription;
        const json rules = s["description"]["rules"];
        const effective_policy p = intersect(local, master_rules::from_json(rules));
        // A session that reads no document of this computer keeps nothing between sessions, nor does a session of a
        // master of an earlier release, which names no schema: no later session would take it back.
        if (!p.local_documents || !s["description"].contains("schema"))
            return;
        dataset_registry sets(record_["datasets"]);
        const std::string area = sets.assign(s["session"].as_string(), s["pinned"].as_string(),
            s["lineage"].as_string(), s["description"]["schema"]["data_epoch"].as_int(0), rules,
            p.corpus_fingerprint(), processing(), services_.clock());
        subscription["area"] = area;
        /*
            A dataset taken back: the worker waits for the first inventory of the subscription, which takes out what
            left the folders since, or what another account gave (student_corpus::taken_back()), whether an inventory
            of it ended or a pass cut short or failed alone kept its documents (0.11.0); what its last inventory found
            is what the window shows.
        */
        const json& d = sets.find(area);
        // A journal that cannot tell counts as one that holds documents: the worker waits, the safe side.
        bool holds = true;
        try
        {
            holds = services_.j->holds_documents(area);
        }
        catch (const std::exception&)
        {
        }
        if (waits_first_inventory(d, holds))
        {
            subscription["taken_back"] = true;
            if (d["inventoried_at"].as_int(0) > 0)
                subscription["corpus_documents"] = d["documents"].as_int(0);
        }
    }

    void training_host::release_dataset(const json& s)
    {
        // The caller holds m_. The local policy changed during the subscription: its dataset goes.
        const std::string area = s["area"].as_string();
        if (area.empty())
            return;
        dataset_registry sets(record_["datasets"]);
        const json& d = sets.find(area);
        bool same = false;
        try
        {
            same = intersect(services_.policy, master_rules::from_json(d["rules"])).corpus_fingerprint() ==
                d["corpus"].as_string();
        }
        catch (const std::exception&)
        {
        }
        sets.release(area, services_.clock(), same);
    }

    size_t training_host::purge_datasets()
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        dataset_registry sets(record_["datasets"]);
        const size_t waiting = sets.purge_all();
        sets.retry_all();
        save_record();
        if (waiting > 0)
            event("student: the datasets kept between sessions are purged at the administrator's request (" +
                std::to_string(waiting) + ")");
        return waiting;
    }

    void training_host::purge_datasets_due()
    {
        std::string area;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            const json& kept = record_;
            const long long now = services_.clock();
            if (stopped_ || !kept["datasets"].is_object())
                return;
            dataset_registry sets(record_["datasets"]);
            // Only the subscription in force holds a dataset.
            sets.hold_only(kept.contains("student") ? kept["student"]["session"].as_string() : std::string());
            bool changed = false;
            area = sets.due(now, &changed);
            if (changed)
                save_record();
            if (area.empty() || !services_.purge)
                return;
            // Marked as a purge of leftovers, which an uninstallation waits for before the files go (0.10.0).
            if (!leftovers_busy_.insert(area).second)
                return;
        }
        struct unmark
        {
            training_host& h;
            const std::string& area;
            ~unmark()
            {
                std::lock_guard<std::recursive_mutex> lock(h.m_);
                h.leftovers_busy_.erase(area);
            }
        } unmarked{*this, area};
        // One dataset a tick, outside the lock, as the purge of a subscription; a dataset set to purge is never
        // given to a subscription meanwhile.
        try
        {
            services_.purge(area);
        }
        catch (const std::exception& e)
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            dataset_registry(record_["datasets"]).retry(area, services_.clock() + 60);
            save_record();
            event(std::string("student: the purge of a dataset kept between sessions stopped (") + e.what() +
                "); it is taken again");
            return;
        }
        std::lock_guard<std::recursive_mutex> lock(m_);
        if (stopped_)
            return;
        // A file the workspace could not remove (held by another program) keeps the dataset waiting.
        if (services_.j && !services_.j->files(area).empty())
        {
            dataset_registry(record_["datasets"]).retry(area, services_.clock() + 600);
            save_record();
            event("student: files of a dataset kept between sessions could not be removed; its purge is taken again");
            return;
        }
        dataset_registry(record_["datasets"]).forget(area);
        save_record();
        event("student: a dataset kept between sessions was purged");
    }

    metered_relay& training_host::student_meter()
    {
        // The caller holds m_. The count of the day the record kept goes on.
        if (!student_meter_)
        {
            student_meter_.reset(new metered_relay(*role("student").relay, services_.clock,
                services_.policy.daily_transfer_mb << 20));
            const json& record = record_;
            const json& kept = record["transfer"];
            if (kept.is_object())
                student_meter_->set_used(kept["day"].as_int(-1), kept["bytes"].as_int(0));
            metered_saved_ = student_meter_->used();
        }
        return *student_meter_;
    }

    void training_host::meter_transfer(bool whole)
    {
        /*
            The caller holds m_. The quota of the policy of the moment, and the count of the day in the record once
            it grew by 16 MiB or the day changed, whole at the stop of the service, so that a restart keeps it and
            a fall of the service loses 16 MiB of it at most.
        */
        // A host stopped, its record purged perhaps, writes nothing more after its stop.
        if (!student_meter_ || (stopped_ && !whole))
            return;
        student_meter_->set_quota(services_.policy.daily_transfer_mb << 20);
        const long long day = student_meter_->day(), used = student_meter_->used();
        const json& record = record_;
        const json& kept = record["transfer"];
        if (!kept.is_object() || kept["day"].as_int(-1) != day || used - metered_saved_ >= (16LL << 20) ||
                (whole && used != metered_saved_))
        {
            json t = json::object();
            t["day"] = day;
            t["bytes"] = used;
            record_["transfer"] = t;
            save_record();
            metered_saved_ = used;
        }
    }

    void training_host::keep_spending(const std::string& lineage, const std::string& spending,
        const std::string& pinned)
    {
        /*
            The caller holds m_. What a subscription spent of its budget on the documents of this computer, by the
            schema of its session, which the next session of that schema goes on from: a move or a version starts
            no new budget on the same documents. Each entry names the identity this computer pinned when the
            subscription joined, whose schemas together bound the joins it makes without its administrator
            (schema_refusal()). A subscription that released nothing, or the same spending again, adds nothing; an
            entry replaced for another master, or pushed out by the bound of the record (the oldest written first),
            is folded into the spending of its master, which the ceiling keeps counting: no master makes this
            computer forget a release.
        */
        dlib::privacy_accountant now_spent;
        try
        {
            std::istringstream in(spending);
            deserialize(now_spent, in);   // found with the class, where dlib declares it
        }
        catch (const std::exception&)
        {
            return;   // never written by this host: spending_of() and the engine serialize an accountant
        }
        if (now_spent.releases() == 0)
            return;
        // Both parts exist before any reference into them: the record does not grow while one is held.
        for (const char* part : {"spent", "spent_folded"})
            if (!record_[part].is_object())
                record_[part] = json::object();
        json& spent = record_["spent"];
        json& all_folded = record_["spent_folded"];
        // An entry folded into the spending of its master, which keeps it within the ceiling.
        const auto fold = [&](const json& entry) {
            const std::string master = entry["master"].as_string();
            dlib::privacy_accountant folded = spending_in(all_folded[master], 0);
            folded.compose(spending_in(entry, 0));
            std::ostringstream out;
            serialize(folded, out);   // found with the class, where dlib declares it
            json kept_folded = json::object();
            kept_folded["accountant"] = base64_encode(out.str());
            kept_folded["master"] = master;
            all_folded[master] = kept_folded;
        };
        {
            const json& kept = spent;
            if (kept.contains(lineage))
            {
                if (kept[lineage]["master"].as_string() == pinned)
                {
                    // The same spending again: a subscription that released nothing since it took it over.
                    if (base64_decode(kept[lineage]["accountant"].as_string()) == spending)
                        return;
                }
                else
                    fold(kept[lineage]);
            }
        }
        json entry = json::object();
        entry["accountant"] = base64_encode(spending);
        entry["at"] = services_.clock();
        entry["master"] = pinned;
        spent.erase(lineage);
        spent[lineage] = entry;
        // The entries in the order they were written: the first one goes first, whatever the clock said.
        while (spent.size() > 64)
        {
            const auto oldest = spent.items().begin();
            const std::string evicted = oldest->first;
            fold(oldest->second);
            spent.erase(evicted);
        }
    }

    bool training_host::finish_student()
    {
        std::unique_ptr<student_runner> runner;
        std::unique_ptr<student_generation> generation;
        std::shared_ptr<student_corpus> corpus;
        std::unique_ptr<workspace_checkpoint_store> store;
        std::string session, reason, moved_to, lineage, spending, pinned;
        bool left = false, bounded_by_policy = false;
        double budget = 0;
        relay* student_relay = nullptr;
        json last = json::object();
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            if (stopped_ || finishing_ || !record_.contains("student") || services_.clock() < finish_retry_at_)
                return false;
            json& s = record_["student"];
            if (!s.contains("ended"))
            {
                // The end is written before anything goes: a purge cut short is finished at the next start.
                std::string why;
                if (student_runner_)
                {
                    const student_runner::status st = student_runner_->snapshot();
                    if (st.finished)
                        why = st.end_reason.empty() ? std::string("stopped") : st.end_reason;
                    // Moved by its master to another session of its pool, which this computer joins next.
                    if (st.finished && why == "moved" && st.moved_to.size() == 32 &&
                            st.moved_to.find_first_not_of("0123456789abcdef") == std::string::npos)
                        s["moved_to"] = st.moved_to;
                }
                else if (s.contains("leaving") && !store_for("student", s["session"].as_string())->exists())
                {
                    // Without a checkpoint nothing of the subscription left the computer; with one, the runner of
                    // the next start sends the unsubscription.
                    why = s["leaving"].as_string();
                }
                if (why.empty())
                    return false;
                s["ended"] = why;
                save_record();
            }
            reason = s["ended"].as_string();
            session = s["session"].as_string();
            // A policy that no longer fits (0.10.0), or a form of the architecture that this release builds
            // otherwise (0.13.0), leaves the session without leaving its schema, whose next version the computer
            // may join.
            left = s.contains("leaving") && s["leaving"].as_string() != "policy_changed" &&
                s["leaving"].as_string() != "abandoned";
            moved_to = s["moved_to"].as_string();
            // The schema of the session, whose later sessions go on from what this one spent (D23, D24), and
            // whether the policy the subscription joined with bounded what it gave of the documents.
            lineage = s["lineage"].str(session);
            try
            {
                // The policy the subscription joined with, or the policy of the computer for a record that keeps
                // none, as start_student() reads them.
                const local_policy local = s.contains("policy") ? local_policy::from_json(s["policy"]) :
                    services_.policy;
                const effective_policy e = intersect(local, master_rules::from_json(s["description"]["rules"]));
                bounded_by_policy = !e.master_data && (!e.generated || e.generated_documents) &&
                    e.privacy.max_epsilon > 0;
                budget = e.privacy.max_epsilon;
            }
            catch (const std::exception&)
            {
                // Taken at its strictest: the checkpoint itself says whether a budget bounded the subscription.
                bounded_by_policy = true;
                budget = services_.policy.max_epsilon;
            }
            // The identity the subscription joined under, which its spending counts for.
            const json& kept = record_;
            pinned = s["pinned"].str(kept["identity"]["fingerprint"].as_string());
            student_relay = role("student").relay.get();
            // What the window keeps of the subscription once it is purged: how it ended and the state it reached.
            last["session"] = session;
            last["title"] = s["title"].as_string();
            last["end_reason"] = reason;
            last["ended_at"] = services_.clock();
            runner.swap(student_runner_);
            generation.swap(generation_);
            corpus.swap(corpus_);
            store.swap(student_store_);
            // Made here, under the lock that guards the record it reads.
            if (!store)
                store = store_for("student", session);
            corpus_at_ = 0;
            finishing_ = true;
        }
        try
        {
            // The generation of the dialogues ends at its next question, its teacher given back, outside the lock its
            // thread writes its events under; the inventory under way ends at its next document; then the runner
            // stops, and the corpus is left by every inventory before it goes.
            if (generation)
                generation->stop();
            generation.reset();
            // The teachers this computer downloaded for its subscriptions leave its Albireo, the general model kept.
            if (services_.teachers.forget)
            {
                try
                {
                    services_.teachers.forget();
                }
                catch (const std::exception& e)
                {
                    std::lock_guard<std::recursive_mutex> lock(m_);
                    event(std::string("student: the teachers of the session stay in Albireo (") + e.what() + ")");
                }
            }
            if (corpus)
                corpus->cancel();
            // A document the inventory reads now ends at once (0.10.0).
            if (corpus && services_.end_inventory)
                services_.end_inventory();
            bool bounded = false, from_engine = false;
            if (runner)
            {
                runner->stop();
                // The last update it sealed before it stopped, told before the end of the session (0.12.0).
                {
                    std::lock_guard<std::recursive_mutex> lock(m_);
                    try
                    {
                        tell_upload(*runner);
                    }
                    catch (const std::exception&)
                    {
                    }
                }
                const student_runner::status st = runner->snapshot();
                last["round"] = st.round;
                last["digest"] = st.digest;
                if (std::isfinite(st.local_loss))
                    last["local_loss"] = st.local_loss;
                // Read from the engine once its thread stopped, so that the last step counts.
                spending = runner->spending();
                bounded = runner->bounded();
                from_engine = !spending.empty();
                runner.reset();
            }
            // No inventory writes anything once the corpus is left, whatever follows.
            if (corpus)
                corpus->wait_idle();
            // An earlier try of this purge kept the spending already: it is neither read nor counted again.
            bool kept_before = false;
            {
                std::lock_guard<std::recursive_mutex> lock(m_);
                const json& kept = record_;
                kept_before = kept["student"]["spending_kept"].as_bool(false);
            }
            if (!kept_before && !from_engine && store->exists())
            {
                /*
                    A subscription whose engine gave no spending (a purge taken again, a restart after its end, an
                    engine that never came): what it spent comes from its checkpoint, which says whether a budget
                    bounded it. Under a budget, a checkpoint out of its form, or one that could not be read for an
                    hour, three times at least, counts as what the schema spent before and one budget of the policy
                    of the subscription besides; a subscription that no budget bounded is charged nothing.
                */
                const auto one_budget_more = [&] {
                    dlib::privacy_accountant whole;
                    {
                        std::lock_guard<std::recursive_mutex> lock(m_);
                        const json& kept = record_;
                        if (kept["spent"][lineage]["master"].as_string() == pinned)
                            whole = spending_in(kept["spent"][lineage], budget);
                    }
                    whole.add_pure(budget);
                    std::ostringstream out;
                    serialize(whole, out);   // found with the class, where dlib declares it
                    return out.str();
                };
                try
                {
                    spending = student_engine::spending_of(*student_relay, *store, bounded);
                }
                catch (const schema_error&)
                {
                    bounded = bounded_by_policy;
                    if (bounded)
                        spending = one_budget_more();
                }
                catch (const std::exception&)
                {
                    // Under a budget, a checkpoint that cannot be read now (the disk, the keys, the memory) is read
                    // again with the purge, every minute, until three reads over an hour failed.
                    if (bounded_by_policy)
                    {
                        long long failures = 0, first = 0;
                        const long long now = services_.clock();
                        {
                            std::lock_guard<std::recursive_mutex> lock(m_);
                            json& s = record_["student"];
                            failures = s["spending_failures"].as_int(0) + 1;
                            first = s["spending_failed_at"].as_int(now);
                            s["spending_failures"] = failures;
                            s["spending_failed_at"] = first;
                            save_record();
                        }
                        if (failures < 3 || now - first < 3600)
                            throw;
                        bounded = true;
                        spending = one_budget_more();
                    }
                }
            }
            // What the subscription spent reaches the record before its checkpoint goes, once a purge: a purge that
            // fails, or a stop, loses none of it, and a purge taken again counts none of it twice.
            if (kept_before || (bounded && !spending.empty()))
            {
                std::lock_guard<std::recursive_mutex> lock(m_);
                if (stopped_)
                    throw std::runtime_error("the roles stop");
                if (!kept_before)
                {
                    keep_spending(lineage, spending, pinned);
                    record_["student"]["spending_kept"] = true;
                }
                // Written on every try: an earlier write may have failed.
                save_record();
            }
            store->erase();
            if (services_.purge)
                services_.purge(session);
            /*
                A file the workspace could not remove (held by another program) keeps the end to take again, thirty
                times a minute apart; its area then goes to the leftovers that tick() purges again every hour, so that
                the computer may join another session meanwhile (0.2.0).
            */
            if (services_.j && !services_.j->files(session).empty())
            {
                if (++finish_purge_tries_ < 30)
                    throw std::runtime_error("files of the session could not be removed");
                std::lock_guard<std::recursive_mutex> lock(m_);
                leave_for_later(session);
            }
            finish_purge_tries_ = 0;
        }
        catch (const std::exception& e)
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            finishing_ = false;
            finish_retry_at_ = services_.clock() + 60;
            event("student: the purge of session " + session + " stopped (" + e.what() + "); it is taken again");
            return false;
        }
        std::lock_guard<std::recursive_mutex> lock(m_);
        finishing_ = false;
        // A host stopped meanwhile writes nothing: the next one finds the end and purges again.
        if (stopped_)
            return false;
        record_["last_student"] = last;
        release_dataset(record_["student"]);
        record_.erase("student");
        note_end(session, reason, left);
        const long long now = services_.clock();
        // A schema its administrator left is joined again on its request only, whatever version its master opens.
        if (left)
        {
            json& schemas_left = record_["left_schemas"];
            if (!schemas_left.is_object())
                schemas_left = json::object();
            schemas_left.erase(lineage);
            schemas_left[lineage] = now;
            while (schemas_left.size() > 64)
                schemas_left.items().erase(schemas_left.items().begin());
        }
        /*
            The session of the pool its master moved it to, joined at the next look, which comes at once: never
            the session it just left, nor one it left for good, nor more than six moves a day, and only on a
            computer that takes part on its own, the administrator deciding for the others.
        */
        std::string not_followed;
        if (!moved_to.empty())
        {
            const json& record = record_;
            long long moves = 0;
            for (const json& at : record["moves"].elements())
                if (now - at.as_int(0) < 86400)
                    ++moves;
            if (moved_to == session)
                not_followed = "the session it left";
            else if (left)
                not_followed = "its administrator left the session meanwhile";
            else if (!record["computer"]["available"].as_bool(true))
                not_followed = "its administrator keeps it out of the sessions of its master";
            else if (!joins_on_its_own())
                not_followed = "this computer leads the sessions of its infrastructure, which its administrator "
                    "joins from it";
            else if (record["ends"][moved_to]["left"].as_bool(false))
                not_followed = "a session it left for good";
            else if (moves >= 6)
                not_followed = "six moves within a day";
            if (not_followed.empty())
            {
                json kept = json::array();
                for (const json& at : record["moves"].elements())
                    if (now - at.as_int(0) < 86400)
                        kept.push_back(at);
                kept.push_back(now);
                record_["moves"] = kept;
                record_["next_session"] = moved_to;
                record_["next_session_tries"] = 0LL;
                next_look_at_ = 0;
            }
        }
        save_record();
        event("student: session " + session + " ended (" + reason + ") and purged" + (moved_to.empty() ? std::string() :
            not_followed.empty() ? "; its master moved this computer to session " + moved_to :
            "; its master moved this computer to session " + moved_to + ", which it does not join: " + not_followed));
        return true;
    }

    bool training_host::update_corpus(const corpus_builder::walker& walk, const corpus_builder::reader& read,
        const corpus_builder::pseudonymizer& pseudo, const std::string& writer, const corpus_builder::readiness& ready,
        corpus_builder::counts* counts, const document_folders* folders, unsigned long long serial,
        const corpus_builder::progress& progress)
    {
        return update_corpus([&walk](const corpus_builder::walk_mark&, const corpus_builder::visitor& visit) {
            walk(visit);
        }, std::string(), read, pseudo, writer, ready, counts, folders, serial, progress);
    }

    bool training_host::update_corpus(const corpus_builder::resumable_walker& walk, const std::string& digest,
        const corpus_builder::reader& read, const corpus_builder::pseudonymizer& pseudo, const std::string& writer,
        const corpus_builder::readiness& ready, corpus_builder::counts* counts, const document_folders* folders,
        unsigned long long serial, const corpus_builder::progress& progress)
    {
        std::shared_ptr<student_corpus> corpus;
        std::string session;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            if (!corpus_ || !record_.contains("student") || record_["student"].contains("ended"))
                return false;
            // A corpus opened since the policy of the walk was read takes nothing of it (0.10.0).
            if (serial != 0 && serial != corpus_serial_)
                return false;
            corpus = corpus_;
            session = record_["student"]["session"].as_string();
        }
        // The inventory runs outside the lock of the host, under the one of the corpus.
        corpus_builder::counts n;
        /*
            A student whose runner waits takes the documents of a share as it comes (0.11.0): the runner is woken
            without waiting for the lock of the host, as a worker that computes anew wakes it (worker_ready()).
        */
        unsigned long told = corpus->additions();
        bool early = corpus->early();
        const corpus_builder::progress woken = [&](const corpus_builder::counts& c) {
            if (progress)
                progress(c);
            const unsigned long now = corpus->additions();
            const bool now_early = corpus->early();
            if (now != told || now_early != early)
            {
                told = now;
                early = now_early;
                worker_ready();
            }
        };
        try
        {
            n = corpus->update(walk, digest, services_.clock(), read, pseudo, writer, ready, folders, woken);
        }
        catch (const std::exception&)
        {
            if (corpus->cancelled())
                return false;
            // A first inventory cut short or failed gives the worker the documents it kept (student_corpus::early()).
            if (corpus->early() != early)
                worker_ready();
            throw;
        }
        if (counts)
            *counts = n;
        std::lock_guard<std::recursive_mutex> lock(m_);
        if (stopped_ || corpus_ != corpus || !record_.contains("student") ||
                record_["student"]["session"].as_string() != session)
            return false;
        corpus_at_ = services_.clock();
        record_["student"]["corpus_at"] = corpus_at_;
        record_["student"]["corpus_documents"] = static_cast<long long>(n.used);
        /*
            The documents of the first inventory of the subscription, which the count of dialogues of a session whose
            students write on their documents grows from as documents are added (0.10.0).
        */
        if (record_["student"]["documents_base"].as_int(0) <= 0 && n.used > 0)
            record_["student"]["documents_base"] = static_cast<long long>(n.used);
        if (generation_)
            generation_->set_documents(record_["student"]["documents_base"].as_int(0), static_cast<long long>(n.used));
        // The dataset keeps what its inventory found for the next subscription that takes it (D15). Documents set
        // aside for want of room in the workspace have the datasets no subscription holds purged.
        const json& kept = record_;
        const std::string area = kept["student"]["area"].as_string();
        if (!area.empty())
        {
            dataset_registry sets(record_["datasets"]);
            sets.inventoried(area, corpus_at_, static_cast<long long>(n.used));
            const auto budget = n.reasons.find("budget");
            if (budget != n.reasons.end() && budget->second > 0 &&
                    sets.purge_unless([](const json&) { return false; }) > 0)
                event("student: the workspace lacks room; the datasets kept between sessions are purged");
        }
        save_record();
        event("student: inventory taken, " + std::to_string(n.used) + " documents in the corpus (" +
            std::to_string(n.added) + " added, " + std::to_string(n.removed) + " removed, " +
            std::to_string(n.excluded) + " set aside)");
        // A worker that waits for its first corpus gets it at its next request.
        if (student_runner_)
            student_runner_->wake();
        return true;
    }

    bool training_host::corpus_policy(effective_policy& policy, std::string& area, unsigned long long* serial)
    {
        std::shared_ptr<student_corpus> corpus;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            if (!corpus_ || !record_.contains("student") || record_["student"].contains("ended"))
                return false;
            corpus = corpus_;
            if (serial)
                *serial = corpus_serial_;
            const json& s = record_["student"];
            area = s["area"].str(s["session"].as_string());
        }
        // The policy of a corpus is fixed: reading it waits for no inventory. A session that reads no document of
        // this computer takes no inventory.
        policy = corpus->policy();
        return policy.local_documents;
    }

    long long training_host::corpus_age()
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        if (!corpus_)
            return -2;
        // A session that reads no document of this computer needs no inventory.
        if (!corpus_->policy().local_documents)
            return 0;
        if (corpus_at_ == 0)
            return -1;
        return services_.clock() - corpus_at_;
    }

    std::string training_host::corpus_area()
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        const json& kept = record_;
        if (!corpus_ || !kept.contains("student"))
            return std::string();
        const json& s = kept["student"];
        return s["area"].str(s["session"].as_string());
    }

    void training_host::close_master(const std::string& session)
    {
        std::string end_reason;
        installation* r = nullptr;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            if (stopped_ || !masters().contains(session))
                return;
            master_slot& s = slot(session);
            if (s.closing || s.publishing || !s.runner || masters()[session]["closed"].as_bool(false) ||
                    services_.clock() < s.close_retry_at)
                return;
            const master_runner::status st = s.runner->snapshot();
            if (!st.finished)
                return;
            end_reason = st.end_reason;
            r = &role("master");
            s.closing = true;
        }
        std::string error;
        bool unknown = false;
        try
        {
            r->relay->with_registration([&] { r->relay->http().close(session); });
        }
        catch (const relay_failure& f)
        {
            /*
                A relay that no longer knows the session (its trace forgotten, another relay) or no longer lets this
                installation own it will never close it: the session counts as closed there (0.10.0), so that no
                close is asked again every minute without end.
            */
            unknown = (f.status() == 404 && f.code() == "session") || (f.status() == 403 && f.code() == "owner");
            error = f.what();
        }
        catch (const std::exception& e)
        {
            error = e.what();
        }
        std::lock_guard<std::recursive_mutex> lock(m_);
        slot(session).closing = false;
        if (stopped_)
            return;
        if (!error.empty() && !unknown)
        {
            slot(session).close_retry_at = services_.clock() + 60;
            event("master: the relay did not close the session yet (" + error + ")");
            return;
        }
        if (unknown)
            event("master: the relay no longer holds session " + session + " (" + error + "); it counts as closed");
        if (!masters().contains(session))
            return;
        masters()[session]["closed"] = true;
        masters()[session]["end_reason"] = end_reason;
        save_record();
        event("master: session " + session + " ended (" + end_reason + "); export the model, then purge");
    }

    void training_host::follow_generation()
    {
        /*
            The teacher the engine gives goes to the generation, and where the generation stands goes to the engine,
            whose report tells the master: neither waits for the other, each reading the other once a tick.
        */
        std::lock_guard<std::recursive_mutex> lock(m_);
        if (!generation_ || !student_runner_)
            return;
        // The dialogues written on documents that left the corpus or changed left the store with them (D30), at an
        // inventory or at the first feed after the corpus opened: the teacher writes them again.
        if (corpus_ && corpus_->take_rewrite())
        {
            event("student: the dialogues written on documents that changed or left the corpus are erased, and the "
                "teacher of the session writes them again");
            generation_->documents_changed();
        }
        const student_runner::status st = student_runner_->snapshot();
        generation_->set_teacher(st.teacher);
        const student_generation::state g = generation_->snapshot();
        /*
            A state that tells of another teacher than the one the engine gives, the former one until the generation
            takes the new one, reaches neither the record nor the master: a generation ready with the former teacher
            would tell the new one ready for good (0.11.0).
        */
        if (g.state.empty() || g.teacher != st.teacher)
            return;
        // A reason out of the list of the wire counts as a failure; the count goes rounded down to a power of two,
        // as the report carries it, so that the runner steps when the power changes, not at each batch.
        std::string reason;
        if (g.state == "unavailable")
        {
            const std::vector<std::string>& reasons = teacher_unavailable_reasons();
            reason = std::find(reasons.begin(), reasons.end(), g.reason) != reasons.end() ? g.reason : "failed";
        }
        long long rounded = 0;
        if (g.dialogues > 0)
        {
            rounded = 1;
            while (rounded <= g.dialogues / 2 && rounded < (1LL << 40))
                rounded *= 2;
        }
        /*
            While the teacher stays, the count reported never goes back, and a teacher ready once is told ready
            whatever the generation does next, across restarts of the service: the dialogues the corpus drops with a
            document that changed or left (D30) are written again, or fail to be, without the master reading when
            the documents of this computer change. The record keeps what was reported under the tag of the teacher,
            never its model.
        */
        const std::string tag = st.teacher.empty() || !corpus_ ? std::string() : corpus_->teacher_tag(st.teacher);
        const json& record = record_;
        const json& kept = record["student"]["generation_report"];
        const bool same = kept.is_object() && kept["teacher"].as_string() == tag;
        const long long highest = std::max(same ? kept["dialogues"].as_int(0) : 0LL, rounded);
        const bool was_ready = (same && kept["ready"].as_bool(false)) || g.state == "ready";
        if (!same || highest != kept["dialogues"].as_int(0) || was_ready != kept["ready"].as_bool(false))
        {
            json report = json::object();
            report["teacher"] = tag;
            report["dialogues"] = highest;
            report["ready"] = was_ready;
            record_["student"]["generation_report"] = report;
            save_record();
        }
        if (was_ready)
            student_runner_->set_teacher_state("ready", std::string(), highest);
        else
            student_runner_->set_teacher_state(g.state, reason, highest);
    }

    void training_host::leave_for_later(const std::string& area)
    {
        // The caller holds m_.
        if (!area_name(area))
            return;
        json& leftovers = record_["leftover_areas"];
        if (!leftovers.is_array())
            leftovers = json::array();
        for (const json& a : leftovers.elements())
            if (a.as_string() == area)
                return;
        leftovers.push_back(area);
        save_record();
        // The next purge of the leftovers within the hour, never put off by a later one.
        if (leftovers_retry_at_ <= services_.clock())
            leftovers_retry_at_ = services_.clock() + 3600;
        event("files of the area " + area + " could not be removed; they are purged again every hour");
    }

    bool training_host::forget_leftover(const std::string& area)
    {
        // The caller holds m_.
        const json& kept = record_;
        json left = json::array();
        bool found = false;
        for (const json& a : kept["leftover_areas"].elements())
        {
            if (a.as_string() == area)
                found = true;
            else
                left.push_back(a);
        }
        if (!found)
            return false;
        record_["leftover_areas"] = left;
        return true;
    }

    bool training_host::purge_area_now(const std::string& area)
    {
        // Outside m_: the files of the area, the corpora of Pseudalis and the pages of the journal.
        try
        {
            if (services_.purge)
                services_.purge(area);
        }
        catch (const std::exception&)
        {
        }
        try
        {
            return services_.j && services_.j->files(area).empty();
        }
        catch (const std::exception&)
        {
            return false;
        }
    }

    void training_host::take_back_leftover(const std::string& area)
    {
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            // Roles that stopped start no purge: an uninstallation may be releasing the workspace.
            check_running();
            const json& kept = record_;
            bool listed = false;
            for (const json& a : kept["leftover_areas"].elements())
                listed = listed || a.as_string() == area;
            if (!listed)
                return;
            if (!leftovers_busy_.insert(area).second)
                throw std::runtime_error("the files of a former subscription to this session are being purged: join "
                    "it again in a moment");
        }
        const bool cleared = purge_area_now(area);
        std::lock_guard<std::recursive_mutex> lock(m_);
        leftovers_busy_.erase(area);
        if (!cleared)
            throw std::runtime_error("a program of this computer still holds files of a former subscription to this "
                "session: join it again later");
        if (stopped_ || !forget_leftover(area))
            return;
        save_record();
        event("the files of the area " + area + " left by a purge were removed");
    }

    void training_host::purge_leftovers()
    {
        /*
            The purges run outside the lock, each area marked as being purged meanwhile: a join of its session is
            refused until the purge ends, and an area in use (the same session joined once more, a dataset, a
            master) is left to the end of that use, whose purge takes its files as well. A failure ends this pass
            alone.
        */
        std::vector<std::string> areas;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            const json& kept = record_;
            if (stopped_ || services_.clock() < leftovers_retry_at_ || !kept["leftover_areas"].is_array() ||
                    kept["leftover_areas"].size() == 0)
                return;
            leftovers_retry_at_ = services_.clock() + 3600;
            std::set<std::string> in_use;
            if (kept.contains("student"))
            {
                in_use.insert(kept["student"]["session"].as_string());
                in_use.insert(kept["student"]["area"].as_string());
            }
            if (kept["masters"].is_object())
                for (const auto& entry : kept["masters"].items())
                    in_use.insert(master_area(entry.first));
            if (kept["datasets"].is_object())
                for (const auto& entry : kept["datasets"].items())
                    in_use.insert(entry.first);
            for (const json& a : kept["leftover_areas"].elements())
            {
                const std::string area = a.as_string();
                if (area_name(area) && !in_use.count(area) && leftovers_busy_.insert(area).second)
                    areas.push_back(area);
            }
        }
        std::vector<std::string> cleared;
        for (const std::string& area : areas)
            if (purge_area_now(area))
                cleared.push_back(area);
        std::lock_guard<std::recursive_mutex> lock(m_);
        for (const std::string& area : areas)
            leftovers_busy_.erase(area);
        if (stopped_)
            return;
        bool changed = false;
        for (const std::string& area : cleared)
        {
            if (!forget_leftover(area))
                continue;
            changed = true;
            event("the files of the area " + area + " left by a purge were removed");
        }
        // An entry that names no area of the workspace goes, never purged.
        const json& kept = record_;
        json left = json::array();
        for (const json& a : kept["leftover_areas"].elements())
            if (area_name(a.as_string()))
                left.push_back(a);
        if (left.size() != kept["leftover_areas"].size())
        {
            record_["leftover_areas"] = left;
            changed = true;
        }
        if (!changed)
            return;
        try
        {
            save_record();
        }
        catch (const std::exception& e)
        {
            event(std::string("the record of the leftovers waits (") + e.what() + ")");
        }
    }

    void training_host::tick()
    {
        flush_events();
        tick_student();
        tick_master();
    }

    void training_host::tell_upload(const student_runner& runner)
    {
        /*
            The bytes of the updates the student seals for its master, serialized before the sealing of their chunks,
            with those of their summary of curvature (0.12.0), read in the journal: the last one sealed since the
            former event, an update sealed again for its round told again, even in the same words as the event
            before it, which event() would otherwise tell once.
        */
        const student_runner::status st = runner.snapshot();
        if (st.upload_count == upload_told_count_)
            return;
        const std::string curvature = st.upload_curvature_bytes > 0 ? "its summary of curvature " +
            std::to_string(st.upload_curvature_bytes) + " bytes" : std::string("with no summary of curvature");
        const std::string what = "student: the update of round " + std::to_string(st.upload_round) +
            " leaves for the master, " + std::to_string(st.upload_bytes) + " bytes, " + curvature;
        upload_told_count_ = st.upload_count;
        last_told_.clear();
        event(what);
    }

    void training_host::tick_student()
    {
        finish_student();
        purge_datasets_due();
        purge_leftovers();
        follow_generation();
        follow_managed();
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            if (student_runner_)
                tell_upload(*student_runner_);
            meter_transfer();
        }
        look_for_session();
        // A subscription whose local policy changed starts again under it (0.10.0), its runner stopped outside m_.
        restart_student();
        // A worker that started while the lock was held wakes the student now (worker_ready()).
        if (worker_ready_.exchange(false))
            worker_ready();
        {
            // A subscription whose start failed, or whose checkpoint could not be read for a while, starts again.
            std::lock_guard<std::recursive_mutex> lock(m_);
            if (!stopped_ && !finishing_ && !student_runner_ && restart_student_at_ > 0 &&
                    services_.clock() >= restart_student_at_ && record_.contains("student") &&
                    !record_["student"].contains("ended"))
            {
                restart_student_at_ = 0;
                try
                {
                    start_student(true);
                }
                catch (const std::exception& e)
                {
                    restart_student_at_ = services_.clock() + services_.restart_seconds;
                    event(std::string("student: ") + e.what());
                }
            }
        }
    }

    void training_host::tick_master()
    {
        std::vector<std::string> sessions, to_publish, to_purge;
        std::set<std::string> purged_alone;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            // A host that leads no session reads no pool, and adds nothing to its record for one.
            const json& record = record_;
            if (!stopped_ && record["masters"].size() > 0)
            {
                for (const auto& entry : masters().items())
                    sessions.push_back(entry.first);
                // One snapshot of each session for this tick, which the pool reads as well.
                std::map<std::string, master_runner::status> snapshots;
                // The failures of this tick, each told once while it repeats from tick to tick.
                std::set<std::string> failures;
                const auto failed = [&](const std::string& told) {
                    if (!tick_errors_.count(told))
                        event(told);
                    failures.insert(told);
                };
                for (const std::string& session : sessions)
                {
                    // A session that fails here holds up neither the others nor the pool.
                    try
                    {
                        master_slot& s = slot(session);
                        // Copies, read without adding to the record: tracking the students may grow it.
                        const json& m = record["masters"][session];
                        const bool superseded = m.contains("superseded");
                        const std::string successor = m["superseded"].as_string();
                        const std::string lineage = m["lineage"].str(session);
                        const bool closed = m["closed"].as_bool(false);
                        const bool created = m["created"].as_bool(false);
                        const bool refused = m.contains("create_error");
                        const bool destroyed = m["destroyed"].as_bool(false);
                        /*
                            The version that replaced this one: once created, gone from the record only by a purge
                            after it reached the relay, since a version purged before releases its former one. A
                            version that ended, or went, leaves its former one nothing to wait for.
                        */
                        const bool successor_kept = record["masters"].contains(successor);
                        const bool successor_created = !successor_kept ||
                            record["masters"][successor]["created"].as_bool(false);
                        const auto later = slots_.find(successor);
                        const bool successor_ended = !successor_kept || record["masters"][successor]["closed"].as_bool(
                            false) || (later != slots_.end() && later->second->runner && later->second->ended);
                        if (s.runner)
                        {
                            const master_runner::status& st = snapshots[session] = s.runner->snapshot();
                            s.ended = st.ended;
                            track_students(session, st);
                            /*
                                A version a later one replaced ends once its members left for it and that version
                                runs, the state going on there, or once that version ended without them; it goes once
                                its end reached the relay and the version reached it. A request still waiting there is
                                told the end, and its computer looks again. A schema destroyed ends every version that
                                still runs.
                            */
                            const bool runs_on = !current_of(lineage).empty();
                            const bool emptied = st.pool.empty() && runs_on;
                            // A later version of the schema still on its way to the relay: the members wait for it.
                            bool coming = false;
                            for (const auto& other : record["masters"].items())
                                coming = coming || (other.second["lineage"].str(other.first) == lineage &&
                                    !other.second["created"].as_bool(false) && !other.second.contains("create_error") &&
                                    !other.second["destroyed"].as_bool(false));
                            if (!st.ended && !s.dissolving && ((superseded && (emptied || (successor_created &&
                                    successor_ended && !runs_on && !coming))) || destroyed))
                            {
                                s.runner->dissolve("master_stopped");
                                s.dissolving = true;
                            }
                            if (superseded && successor_created && closed && !s.publishing && !s.closing)
                                to_purge.push_back(session);
                        }
                        else if (m["purging"].as_bool(false))
                        {
                            // A purge stopped before its end: taken again every ten minutes.
                            if (!s.publishing && services_.clock() >= s.purge_retry_at)
                            {
                                s.purge_retry_at = services_.clock() + 600;
                                to_purge.push_back(session);
                                if (m["purge_alone"].as_bool(false))
                                    purged_alone.insert(session);
                            }
                        }
                        else if (created && s.restore_retry_at > 0 && services_.clock() >= s.restore_retry_at)
                        {
                            // A session whose restore failed at the start of the roles is taken again.
                            s.restore_retry_at = services_.clock() + std::max<long long>(60, services_.restart_seconds);
                            if (orphan_master(session))
                                s.restore_retry_at = 0;
                            else
                            {
                                start_master_runner(session, true);
                                s.restore_retry_at = 0;
                                event("master: session " + session + " restored after a failed start");
                            }
                        }
                        else if (destroyed && !created && !s.publishing)
                        {
                            // Destroyed before it reached the relay: purged, the relay told if it holds it after all.
                            to_purge.push_back(session);
                        }
                        else if (!s.publishing && !created && !refused && services_.clock() >= s.publish_retry_at)
                            to_publish.push_back(session);
                    }
                    catch (const std::exception& e)
                    {
                        failed("master: session " + session + " waits (" + e.what() + ")");
                    }
                }
                try
                {
                    reconcile_pool(&snapshots);
                }
                catch (const std::exception& e)
                {
                    failed(std::string("master: the assignments of the pool wait (") + e.what() + ")");
                }
                tick_errors_.swap(failures);
            }
            else
                tick_errors_.clear();
        }
        for (const std::string& session : to_publish)
        {
            try { publish_master(session); }
            catch (const std::exception&) {}   // told in the events
        }
        for (const std::string& session : sessions)
            close_master(session);
        for (const std::string& session : to_purge)
        {
            try { purge_master(purged_alone.count(session) > 0, session); }
            catch (const std::exception&) {}   // taken again at the next tick
        }
        close_forgotten();
    }

    void training_host::close_forgotten()
    {
        std::string session;
        installation* r = nullptr;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            const json& kept = record_;
            const long long now = services_.clock();
            if (stopped_ || !kept["to_close"].is_object() || kept["to_close"].size() == 0 || now < forgotten_at_)
                return;
            forgotten_at_ = now + 3600;
            // The sessions whose thirty days passed go, which the relay forgets on its own (0.10.0); the others are
            // tried in turn, one an hour, so that none waits behind a session whose close keeps failing.
            std::vector<std::string> expired, left;
            for (const auto& entry : kept["to_close"].items())
                (now >= entry.second.as_int(0) ? expired : left).push_back(entry.first);
            if (!expired.empty())
            {
                for (const std::string& name : expired)
                    record_["to_close"].erase(name);
                save_record();
            }
            if (left.empty())
                return;
            session = left[forgotten_turn_++ % left.size()];
            try
            {
                r = &role("master");
            }
            catch (const std::exception&)
            {
                return;   // the installation of the master cannot be read now: taken again in an hour
            }
        }
        bool done = false;
        try
        {
            r->relay->with_registration([&] { r->relay->http().close(session); });
            done = true;
        }
        catch (const relay_failure& f)
        {
            // The relay itself no longer knows the session (code "session"), or no longer lets this installation own
            // it: a page of another server names neither (0.10.0).
            done = (f.status() == 404 && f.code() == "session") || (f.status() == 403 && f.code() == "owner");
        }
        catch (const std::exception&)
        {
        }
        if (!done)
            return;
        std::lock_guard<std::recursive_mutex> lock(m_);
        if (stopped_)
            return;
        record_["to_close"].erase(session);
        save_record();
        event("master: the relay closed session " + session + ", purged here alone before");
    }

    json student_teacher_view(const student_runner::status& engine, const student_generation::state& generation)
    {
        const bool taken = generation.teacher == engine.teacher;
        json t = json::object();
        t["state"] = taken ? generation.state : std::string();
        if (taken && !generation.reason.empty())
            t["reason"] = generation.reason;
        t["dialogues"] = generation.dialogues;
        t["target"] = generation.target;
        t["model"] = engine.teacher;
        t["name"] = taken ? generation.name : std::string();
        t["publisher"] = taken ? generation.publisher : std::string();
        t["license"] = taken ? generation.license : std::string();
        t["rule"] = engine.teacher_rule;
        t["teachers"] = engine.teacher_count;
        return t;
    }

    json training_host::status()
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        json out = json::object();
        /*
            The role this computer holds of its infrastructure: the one that leads it holds the private
            half of its identity, every other one the fingerprint it pinned. The window opens the pages
            of the master on the first and only those of a student on the others.
        */
        json role_held = json::object();
        // Read only: the status adds nothing to the record.
        const json& held_record = record_;
        const std::string pinned = held_record["identity"]["fingerprint"].as_string();
        role_held["master"] = !held_record["identity"]["private"].as_string().empty();
        role_held["fingerprint"] = pinned;
        // The identity this computer set aside when it stopped leading, which a lead takes back (0.9.0).
        if (!held_record["retired_identity"]["fingerprint"].as_string().empty())
            role_held["retired"] = held_record["retired_identity"]["fingerprint"].as_string();
        if (!pinned.empty())
        {
            const identity_state state = identity_in_force();
            role_held["identity"] = state.fingerprint;
            role_held["revoked"] = state.revoked;
            role_held["successions"] = state.successions;
            if (state.revoked && !state.reason.empty())
                role_held["reason"] = state.reason;
        }
        // The computer as its master sees it, and what its last look for the session of its master found.
        if (!record_["computer"]["fingerprint"].as_string().empty())
        {
            json computer = json::object();
            computer["fingerprint"] = record_["computer"]["fingerprint"].as_string();
            computer["name"] = record_["computer"]["name"].as_string();
            computer["available"] = record_["computer"]["available"].as_bool(true);
            // Whether its looks join the sessions of its master on their own, a computer that leads included.
            computer["joins_on_its_own"] = joins_on_its_own();
            if (!last_look_.empty())
                computer["look"] = last_look_;
            role_held["computer"] = computer;
        }
        out["role"] = role_held;
        /*
            The configuration of the students (0.14.0): the one this master gives, the one this computer received from
            the master it follows, and where that one stands here as the reports tell it.
        */
        // The configuration this computer gives while it leads its infrastructure, none once it follows a master.
        if (held_record["managed"].is_object() && is_master())
            out["managed"] = held_record["managed"];
        {
            const json& in = held_record["managed_in"];
            if (in.is_object() && in["identity"].as_string() == master_fingerprint())
            {
                json received = json::object();
                received["revision"] = in["revision"];
                received["configuration"] = in["configuration"];
                received["received_at"] = in["received_at"];
                out["managed_received"] = received;
            }
            if (held_record["managed_state"].is_object())
                out["managed_state"] = held_record["managed_state"];
        }
        // The computers this master assigned or excluded, 500 at most, those excluded first.
        if (role_held["master"].as_bool(false))
        {
            json students = json::array();
            std::vector<const std::pair<std::string, json>*> shown;
            for (const auto& known : record_["students"].items())
                if (known.second["excluded"].as_bool(false))
                    shown.push_back(&known);
            for (const auto& known : record_["students"].items())
                if (!known.second["excluded"].as_bool(false) && shown.size() < 500)
                    shown.push_back(&known);
            for (const auto* entry : shown)
            {
                const auto& known = *entry;
                if (students.size() >= 500)
                    break;
                json one = json::object();
                one["identity"] = known.first;
                one["name"] = known.second["name"].as_string();
                one["first"] = known.second["first"].as_int(0);
                one["last"] = known.second["last"].as_int(0);
                one["excluded"] = known.second["excluded"].as_bool(false);
                one["assigned"] = known.second["assigned"].as_bool(false);
                // The schema it is assigned to, by its lineage, and from when.
                one["schema"] = known.second["schema"].as_string();
                one["schema_since"] = known.second["schema_since"].as_int(0);
                students.push_back(one);
            }
            out["students"] = students;
        }
        json installations = json::object();
        for (const char* name : {"master", "student"})
        {
            // A host stopped draws no token any more: the uninstallation removed them.
            const std::unique_ptr<installation>& slot = std::string(name) == "master" ? master_role_ : student_role_;
            if (!stopped_)
                installations[name] = role(name).id;
            else if (slot)
                installations[name] = slot->id;
        }
        out["installations"] = installations;
        // What the student role exchanged with the relay in the day of UTC, and the daily quota of the policy, 0 for
        // no bound (D31).
        {
            json t = json::object();
            const long long today = services_.clock() / 86400;
            const json& kept = static_cast<const json&>(record_)["transfer"];
            long long used = 0;
            if (student_meter_)
                used = student_meter_->used();
            else if (kept["day"].as_int(-1) == today)
                used = kept["bytes"].as_int(0);
            t["day"] = today;
            t["used"] = used;
            t["quota"] = services_.policy.daily_transfer_mb << 20;
            out["transfer"] = t;
        }
        // What this component can train: the window reads them rather than naming them itself.
        json forms = json::array();
        for (const architecture& a : architectures())
            forms.push_back(a.id);
        out["architectures"] = forms;
        /*
            A session of the pool, one by schema and version: the window shows the one it selects, and "master" names
            the current session of the default schema. The lines of members and of requests go 400 of each at most
            across the pool, the default schema first, which the counts complete: the status stays within what the
            channel of the window carries.
        */
        size_t pool_lines = 400, pending_lines = 400;
        const auto describe = [&](const std::string& session) {
            const json m = masters()[session];
            json o = json::object();
            o["session"] = session;
            o["schema"] = m["schema"].as_string();
            o["default"] = m["default"].as_bool(false);
            o["version"] = m["version"].as_int(1);
            o["lineage"] = m["lineage"].str(session);
            o["superseded"] = m["superseded"].as_string();
            o["destroyed"] = m["destroyed"].as_bool(false);
            o["title"] = m["title"].as_string();
            o["architecture"] = m["architecture"].as_string();
            // The model of Albireo a session of adapters fine-tunes, by its identifier, and the rank of its adapters.
            if (m.contains("base_model"))
            {
                o["base_model"] = m["base_model"]["id"].as_string();
                o["rank"] = m["adapters"]["rank"].as_int(0);
            }
            o["created"] = m["created"].as_bool(false);
            o["closed"] = m["closed"].as_bool(false);
            if (m.contains("create_error"))
                o["create_error"] = m["create_error"].as_string();
            o["rounds_planned"] = m["rounds"].as_int(0);
            o["data_shares"] = m["data_shares"].as_int(0);
            // The bytes of the shares, the dialogues written beforehand counted in each of them.
            o["data_bytes"] = m["data_bytes"].as_int(0);
            o["objective"] = m["objective"].str("foundation");
            o["secure_aggregation"] = m["secure_aggregation"].as_bool(false);
            o["min_contribution"] = m["min_contribution"].as_double(0);
            o["fragments"] = m["fragments"].as_int(1);
            master_runner* runner = slot(session).runner.get();
            if (runner)
            {
                const master_runner::status s = runner->snapshot();
                o["running"] = s.running;
                o["ended"] = s.ended;
                o["end_reason"] = s.end_reason;
                o["rounds"] = s.rounds;
                o["members"] = static_cast<long long>(s.members);
                // The members a round waits for, which the window shows beside the members (0.11.0).
                o["min_students"] = s.min_students;
                o["queued"] = static_cast<long long>(s.queued);
                o["orders"] = static_cast<long long>(s.orders);
                o["digest"] = s.digest;
                o["last_error"] = s.last_error;
                o["paused"] = s.paused;
                /*
                    The teachers of a distillation whose students write their dialogues, for the window of this
                    computer alone, which names them from the catalog of its Albireo: the models and their weights,
                    the rule, and what each student writes with each teacher.
                */
                if (!s.teachers.empty())
                {
                    json teachers = json::array();
                    for (const teacher_entry& t : s.teachers)
                    {
                        json one = json::object();
                        one["model"] = t.model;
                        one["weight"] = t.weight;
                        teachers.push_back(one);
                    }
                    o["teachers"] = teachers;
                    o["teacher_rule"] = s.teacher_rule;
                    o["generation"] = m["distillation"];
                }
                /*
                    The pool of the session: a line per member and per member joining, with its computer and
                    what the round under way has heard of it. The window lists them and asks for the exclusion
                    of one of them.
                */
                // A line per member and per request, 200 of each at most, which the counts complete.
                o["pool_count"] = static_cast<long long>(s.pool.size());
                o["pending_count"] = static_cast<long long>(s.pending.size());
                json pool = json::array();
                for (const master_engine::member_state& m : s.pool)
                {
                    if (pool.size() >= 200 || pool_lines == 0)
                        break;
                    --pool_lines;
                    json one = json::object();
                    one["key"] = m.key_id;
                    one["identity"] = m.identity;
                    one["name"] = m.name;
                    one["leaving"] = m.leaving;
                    one["heard_at"] = m.heard_at;
                    one["share"] = m.share;
                    one["resyncs"] = static_cast<long long>(m.resyncs);
                    one["joining"] = m.joining;
                    one["in_cohort"] = m.in_cohort;
                    one["contributed"] = m.contributed;
                    // A computer short of room, as its last report told (0.10.0).
                    if (!m.storage.empty() && m.storage != "ok")
                        one["storage"] = m.storage;
                    // Its contribution (D31): the score, its three parts, and the rounds that drew it.
                    json c = json::object();
                    c["score"] = m.score;
                    c["reliability"] = m.reliability;
                    c["validity"] = m.validity;
                    if (m.aligned > 0)
                        c["alignment"] = m.alignment;
                    c["drawn"] = m.drawn;
                    c["taken"] = m.taken;
                    c["refused"] = m.refused;
                    one["contribution"] = c;
                    // Where the configuration of the students stands on its computer, as it reported (0.14.0).
                    if (m.managed.is_object())
                        one["managed"] = m.managed;
                    // Its teacher, -1 for the draw, and where its generation stands as it reported.
                    if (!s.teachers.empty())
                    {
                        one["teacher"] = m.teacher;
                        if (!m.teacher_state.empty())
                        {
                            one["teacher_state"] = m.teacher_state;
                            if (!m.teacher_reason.empty())
                                one["teacher_reason"] = m.teacher_reason;
                            one["teacher_dialogues"] = m.teacher_dialogues;
                        }
                    }
                    pool.push_back(one);
                }
                o["pool"] = pool;
                json pending = json::array();
                for (const subscription_request& q : s.pending)
                {
                    if (pending.size() >= 200 || pending_lines == 0)
                        break;
                    --pending_lines;
                    json p = json::object();
                    p["key"] = q.key_id;
                    p["identity"] = q.identity;
                    p["name"] = q.name;
                    p["memory_mb"] = q.memory_mb;
                    p["gpu_mb"] = q.gpu_mb;
                    p["tokens_per_second"] = q.tokens_per_second;
                    pending.push_back(p);
                }
                o["pending"] = pending;
                json rounds = json::array();
                for (const round_record& rec : s.last_rounds)
                {
                    json r = json::object();
                    r["round"] = rec.round;
                    r["accepted"] = rec.accepted;
                    r["updates"] = static_cast<long long>(rec.updates);
                    r["evaluations"] = static_cast<long long>(rec.evaluations);
                    if (std::isfinite(rec.loss)) r["loss"] = rec.loss;
                    if (std::isfinite(rec.validated)) r["validated"] = rec.validated;
                    rounds.push_back(r);
                }
                o["last_rounds"] = rounds;
            }
            return o;
        };
        if (masters().size() > 0)
        {
            json schemas = json::array();
            std::string shown;
            try
            {
                shown = session_named(std::string());
            }
            catch (const std::exception&)
            {
                // A pool without a default schema: the window lists its sessions.
            }
            std::vector<std::string> sessions;
            if (!shown.empty())
                sessions.push_back(shown);
            for (const auto& entry : masters().items())
                if (entry.first != shown)
                    sessions.push_back(entry.first);
            for (const std::string& session : sessions)
                schemas.push_back(describe(session));
            if (!shown.empty())
                out["master"] = schemas.elements().front();
            out["schemas"] = schemas;
        }
        if (record_.contains("student"))
        {
            const json& s = record_["student"];
            json o = json::object();
            o["session"] = s["session"].as_string();
            o["title"] = s["title"].as_string();
            o["architecture"] = s["architecture"].as_string();
            if (s["description"].contains("base_model"))
                o["base_model"] = s["description"]["base_model"]["id"].as_string();
            o["corpus_documents"] = s["corpus_documents"].as_int(-1);
            o["corpus_at"] = s["corpus_at"].as_int(0);
            // A dataset taken back, whose worker received none of its documents before the first inventory of the
            // subscription ended (D15).
            o["taken_back"] = s["taken_back"].as_bool(false);
            // A session on the data of its master: the documents of its share, once it came.
            if (corpus_ && corpus_->policy().master_data)
            {
                o["master_data"] = true;
                o["corpus_documents"] = static_cast<long long>(corpus_->documents());
            }
            // A session that reads no document of this computer, which the window says rather than a count (0.11.0).
            else if (corpus_ && !corpus_->policy().local_documents)
                o["local_documents"] = false;
            o["leaving"] = s.contains("leaving");
            if (s.contains("ended"))
                o["ending"] = s["ended"].as_string();
            if (student_runner_)
            {
                const student_runner::status st = student_runner_->snapshot();
                o["running"] = st.running;
                o["subscribed"] = st.subscribed;
                o["accepted"] = st.accepted;
                o["stopped"] = st.stopped;
                o["end_reason"] = st.end_reason;
                o["round"] = st.round;
                o["digest"] = st.digest;
                o["epsilon"] = std::isfinite(st.epsilon) ? st.epsilon : -1.0;
                // What the subscription may spend, and the norm its updates are clipped to.
                o["epsilon_max"] = st.epsilon_max;
                o["clip_norm"] = st.clip_norm;
                o["queued"] = static_cast<long long>(st.queued);
                o["last_error"] = st.last_error;
                if (std::isfinite(st.local_loss)) o["local_loss"] = st.local_loss;
                o["local_round"] = st.local_round;
                // What the student exchanged with the relay today, against the quota of the policy (0: none).
                if (student_meter_)
                {
                    json t = json::object();
                    t["bytes"] = student_meter_->used();
                    t["quota"] = student_meter_->quota();
                    o["transfer"] = t;
                }
                /*
                    A distillation whose students write their dialogues: the task the master gives (dialogues by
                    teacher, languages), the teacher this computer writes with, named by the catalog of its own
                    Albireo with its publisher and its license, whose model the window of this computer alone shows,
                    and where the generation stands.
                */
                if (generation_)
                {
                    o["teacher"] = student_teacher_view(st, generation_->snapshot());
                    o["generation"] = s["description"]["distillation"];
                }
            }
            out["student"] = o;
        }
        if (record_.contains("last_student"))
            out["last_student"] = record_["last_student"];
        // The datasets kept between sessions (D15): how many, the bytes of their files, and those waiting for their
        // purge.
        const json& kept = record_;
        if (kept["datasets"].is_object() && kept["datasets"].size() > 0)
        {
            long long count = 0, waiting = 0, bytes = 0;
            for (const auto& entry : kept["datasets"].items())
            {
                if (entry.second["purge"].as_bool(false))
                {
                    ++waiting;
                    continue;
                }
                ++count;
                if (services_.j)
                    bytes += services_.j->area_bytes(entry.first);
            }
            json d = json::object();
            d["kept"] = count;
            d["waiting"] = waiting;
            d["bytes"] = bytes;
            out["datasets"] = d;
        }
        json events = json::array();
        for (const std::string& e : events_)
            events.push_back(e);
        out["events"] = events;
        out["events_told"] = events_told_;
        return out;
    }

    json training_host::uninstall(int wait_seconds, const std::function<void()>& before_stop)
    {
        json report = json::object();
        // The end of each role leaves for the relay first.
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            for (auto& entry : slots_)
                if (entry.second->runner && !entry.second->runner->snapshot().ended)
                {
                    try { entry.second->runner->dissolve("master_stopped"); }
                    catch (const std::exception& e) { event(std::string("uninstall: ") + e.what()); }
                }
            if (record_.contains("student") && !record_["student"].contains("ended"))
            {
                record_["student"]["leaving"] = "student_left";
                save_record();
                if (student_runner_)
                    student_runner_->leave("student_left");
            }
        }
        // A role without a runner has nothing to send; the others are given wait_seconds.
        bool masters_finished = true, student_finished = false, student_runs = false;
        std::set<std::string> finished;
        for (int k = 0; k <= wait_seconds * 2; ++k)
        {
            {
                std::lock_guard<std::recursive_mutex> lock(m_);
                masters_finished = true;
                finished.clear();
                for (const auto& entry : slots_)
                    if (entry.second->runner)
                    {
                        if (entry.second->runner->snapshot().finished)
                            finished.insert(entry.first);
                        else
                            masters_finished = false;
                    }
                student_runs = student_runner_ != nullptr;
                student_finished = student_runs && student_runner_->snapshot().finished;
            }
            if ((masters_finished && (!student_runs || student_finished)) || k == wait_seconds * 2)
                break;
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
        /*
            Each session the dissolution ended closes on the relay, and so does one whose creation the relay may
            have taken without its answer reaching this computer: a relay that knows no such session holds nothing
            to end. The master told the relay once every session of its pool did.
        */
        struct closing
        {
            std::string session;
            bool created = false, closed = false, runs = false;
        };
        std::vector<closing> sessions;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            for (const auto& entry : masters().items())
            {
                closing c;
                c.session = entry.first;
                c.created = entry.second["created"].as_bool(false);
                c.closed = entry.second["closed"].as_bool(false);
                c.runs = slot(entry.first).runner != nullptr;
                sessions.push_back(c);
            }
        }
        bool masters_told = true;
        /*
            The closes on the relay take wait_seconds at most together (0.10.0): a session skipped counts as not told,
            and a close still in flight then ends, the installation of the master cancelled by a watch of its own.
        */
        const auto closes_until = std::chrono::steady_clock::now() + std::chrono::seconds(std::max(0, wait_seconds));
        struct closes_watch
        {
            std::mutex m;
            std::condition_variable cv;
            bool done = false;
            std::thread t;
            void watch(http_relay& r, std::chrono::steady_clock::time_point until)
            {
                if (t.joinable())
                    return;
                try
                {
                    t = std::thread([this, &r, until] {
                        std::unique_lock<std::mutex> lock(m);
                        if (!cv.wait_until(lock, until, [this] { return done; }))
                            r.cancel();
                    });
                }
                catch (const std::exception&)
                {
                    // Without a thread, each close keeps the bounds of its own requests.
                }
            }
            ~closes_watch()
            {
                {
                    std::lock_guard<std::mutex> lock(m);
                    done = true;
                }
                cv.notify_all();
                if (t.joinable())
                    t.join();
            }
        };
        std::unique_ptr<closes_watch> watched(new closes_watch());
        for (closing& c : sessions)
        {
            const bool ended = !c.runs || finished.count(c.session);
            if (!c.closed && wait_seconds > 0 && (ended || !c.created) &&
                    std::chrono::steady_clock::now() < closes_until)
            {
                try
                {
                    // The installation of the master, taken only here: a failure to read its token is one more
                    // reason the relay was not told, and the purge follows all the same.
                    installation* r = nullptr;
                    {
                        std::lock_guard<std::recursive_mutex> lock(m_);
                        r = &role("master");
                    }
                    watched->watch(r->relay->http(), closes_until);
                    r->relay->with_registration([&] { r->relay->http().close(c.session); });
                    c.closed = true;
                }
                catch (const relay_failure& f)
                {
                    c.closed = f.status() == 404 && !c.created;
                    if (!c.closed)
                    {
                        std::lock_guard<std::recursive_mutex> lock(m_);
                        event(std::string("uninstall: the relay did not close the session (") + f.what() + ")");
                    }
                }
                catch (const std::exception& e)
                {
                    std::lock_guard<std::recursive_mutex> lock(m_);
                    event(std::string("uninstall: the relay did not close the session (") + e.what() + ")");
                }
            }
            masters_told = masters_told && c.closed && (ended || !c.created);
        }
        watched.reset();
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            report["master_told"] = masters_told;
            report["student_told"] = !record_.contains("student") || student_finished ||
                (!student_runs && !store_for("student", record_["student"]["session"].as_string())->exists());
        }
        // Then everything goes, whatever reached the relay.
        if (before_stop)
            before_stop();
        stop();
        /*
            A purge of leftovers that a join runs outside the lock ends before the files go, and before the service
            releases its workspace (0.2.0): none starts once the roles stopped. A minute at most.
        */
        for (int k = 0; k < 600; ++k)
        {
            {
                std::lock_guard<std::recursive_mutex> lock(m_);
                if (leftovers_busy_.empty())
                    break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        /*
            From here the removal goes to its end: the mark reaches the disk first, so that a stop or a power loss in
            the middle leaves no role to restore over what is gone, the next start finishing it.
        */
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            record_["uninstalling"] = true;
            save_record();
        }
        if (!remove_everything())
            throw std::runtime_error("files of the roles could not be removed now; the removal goes on at the next "
                "start of the service");
        report["purged"] = true;
        return report;
    }

    bool training_host::remove_everything()
    {
        std::shared_ptr<student_corpus> corpus;
        std::string student_session;
        std::vector<std::string> master_sessions;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            corpus.swap(corpus_);
            const json& kept = record_;
            if (kept.contains("student"))
                student_session = kept["student"]["session"].as_string();
            for (const auto& entry : kept["masters"].items())
                master_sessions.push_back(entry.first);
            for (auto& entry : slots_)
                entry.second->pending.reset();
        }
        if (corpus)
        {
            corpus->cancel();
            corpus->wait_idle();
        }
        std::lock_guard<std::recursive_mutex> lock(m_);
        /*
            Each removal goes on whatever the one before it did; one that fails keeps the mark and the record, so that
            the next start of the roles takes the removal up again (start()).
        */
        bool whole = true;
        const auto step = [&](const std::function<void()>& removal) {
            try
            {
                removal();
            }
            catch (const std::exception& e)
            {
                whole = false;
                event(std::string("uninstall: ") + e.what() + "; the removal goes on at the next start");
            }
        };
        const json& kept = record_;
        for (const std::string& session : master_sessions)
        {
            step([&] {
                master_slot& s = slot(session);
                (s.store ? std::move(s.store) : store_for("master", session))->erase();
                remove_file(join_path(folder_, kept["masters"][session]["orders"].str("master-" + session +
                    ".orders")));
                if (services_.purge)
                    services_.purge(master_area(session));
            });
        }
        slots_.clear();
        if (!student_session.empty())
            step([&] {
                (student_store_ ? std::move(student_store_) : store_for("student", student_session))->erase();
                if (services_.purge)
                    services_.purge(student_session);
            });
        student_store_.reset();
        // The datasets kept between sessions go too, the one of the subscription included (D15).
        if (kept["datasets"].is_object() && services_.purge)
            for (const auto& entry : kept["datasets"].items())
                step([&] { services_.purge(entry.first); });
        // And the files that earlier purges left, which a program held then (0.2.0).
        if (kept["leftover_areas"].is_array() && services_.purge)
            for (const json& area : kept["leftover_areas"].elements())
                step([&] { services_.purge(area.as_string()); });
        if (!whole)
            return false;
        record_ = json::object();
        record_["datasets"] = json::object();
        for (const char* name : {"host.record", "master.orders", "corpus.secret", "installation-master.token",
                                 "installation-student.token", "master.checkpoint", "student.checkpoint"})
            remove_file(join_path(folder_, name));
        return true;
    }
}
}
