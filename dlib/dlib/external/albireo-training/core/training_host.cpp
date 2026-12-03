// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "training_host.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <dlib/serialize.h>
#include <dlib/tokenizer/bpe_tokenizer.h>

#include "../../albireo/common/platform.h"
#include "../../albireo/host/certificates.h"
#include "../../albireo/host/crypto.h"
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
            // The text of the dialogues written beforehand, then of the documents, read in place up to 64 MiB.
            const size_t most = 64u << 20;
            std::string text;
            for (const std::vector<std::string>* part : {&common, &documents})
                for (const std::string& d : *part)
                {
                    if (text.size() >= most)
                        break;
                    text += plain_text(d);
                    text += '\n';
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
        std::lock_guard<std::mutex> lock(m_);
        if (!registered_)
        {
            installation_ = inner_->register_installation();
            registered_ = true;
        }
        return installation_;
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

    void registering_relay::drop_objects(const std::string& session, const std::vector<std::string>& object_ids)
    {
        with_registration([&] { inner_->drop_objects(session, object_ids); });
    }

    // ---------------------------------------------------------------------------------------

    master_request master_request::from_json(const json& value)
    {
        master_request r;
        strict_object o(value, "master", 23);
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
        o.done();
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
    }

    training_host::~training_host()
    {
        stop();
    }

    void training_host::event(const std::string& what)
    {
        // The same event in a row is told once: a relay that keeps failing does not fill the list.
        if (!events_.empty() && events_.back().size() > what.size() &&
                events_.back().compare(events_.back().size() - what.size(), what.size(), what) == 0)
            return;
        events_.push_back(iso_time(services_.clock()) + " " + what);
        if (events_.size() > 50)
            events_.erase(events_.begin());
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
        // The token of an installation is drawn once and kept sealed: the relay knows the installation by it.
        const std::string path = join_path(folder_, "installation-" + name + ".token");
        std::string token;
        std::string sealed;
        if (file_exists(path) && read_file(path, sealed, 1 << 16))
            token = services_.open(sealed);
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
        if (!record_["identity"]["fingerprint"].as_string().empty())
            throw std::runtime_error(is_master() ? "this computer already leads this infrastructure"
                : "this computer follows a master already: it cannot lead one");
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

    void training_host::set_computer(const std::string& name, bool available)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        const std::string label = computer_label(name);
        if (label != name)
            throw std::runtime_error("a name holds 64 bytes at most, without control characters");
        ensure_computer();
        record_["computer"]["name"] = label;
        record_["computer"]["available"] = available;
        save_record();
        // A computer that takes part again looks for its session at once.
        next_look_at_ = 0;
        event(std::string("this computer is named \"") + label + "\" and " +
            (available ? "takes part on its own in the sessions of its master" : "waits to be asked to join"));
    }

    void training_host::note_end(const std::string& session, const std::string& reason, bool left)
    {
        /*
            The caller holds m_. Every end of a subscription is noted for the looks of this computer on its
            own. A session that turned it away, or that it left on a failure that may pass (its training
            failing, a checkpoint it could not read, a state it lost, a master silent), is looked at again
            later, less and less often, so that a readmission by its master brings the computer back within
            hours; it is given up after eight times. Every other end sets the session aside for good: the
            administrator left it, the subscription spent its privacy budget or its days, the relay or the
            worker refused it, or the session itself ended. Such a session is joined again on request only,
            so that no look starts a new budget on the same documents.
        */
        static const std::set<std::string> passing = {"excluded", "abandoned", "restore_failed", "out_of_sync",
            "lease_expired", "inactive"};
        json& ends = record_["ends"];
        if (!ends.is_object())
            ends = json::object();
        json& e = ends[session];
        const long long count = e["count"].as_int(0) + 1;
        e["count"] = count;
        e["left"] = left || !passing.count(reason) || count >= 8;
        e["until"] = services_.clock() + std::min<long long>(8 * 3600, 900LL << std::min<long long>(count - 1, 5));
        while (ends.size() > 32)
            ends.items().erase(ends.items().begin());
    }

    void training_host::load_record()
    {
        const std::string path = join_path(folder_, "host.record");
        std::string sealed;
        record_ = json::object();
        if (!file_exists(path) || !read_file(path, sealed, 1 << 24))
            return;
        std::string plain = services_.open(sealed);
        const json j = json::parse_or_null(plain);
        wipe_secret(plain);
        if (j.is_object())
            record_ = j;
    }

    std::string training_host::secret()
    {
        // The secret of the computer from which the keys of the corpora derive, drawn once and kept sealed.
        const std::string path = join_path(folder_, "corpus.secret");
        std::string sealed, value;
        if (file_exists(path) && read_file(path, sealed, 1 << 16))
            value = services_.open(sealed);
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
        // The master keeps its parts in an area of its own: a student of the same session keeps its own.
        const std::string area = role_name == "master" ? master_area(session) : session;
        return std::unique_ptr<workspace_checkpoint_store>(new workspace_checkpoint_store(*services_.ws,
            *services_.j, area, join_path(folder_, role_name + ".checkpoint"), services_.seal, services_.open));
    }

    // ---------------------------------------------------------------------------------------

    void training_host::start()
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        stopped_ = false;
        if (record_.contains("master") && !master_runner_)
        {
            try
            {
                if (record_["master"]["created"].as_bool(false))
                    start_master_runner(true);
                else
                    publish_retry_at_ = 0;   // tick() creates the session on the relay
            }
            catch (const std::exception& e)
            {
                event(std::string("master: ") + e.what());
            }
        }
        if (record_.contains("student") && !student_runner_ && !record_["student"].contains("ended"))
        {
            try
            {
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
        std::unique_ptr<master_runner> master;
        std::unique_ptr<student_runner> student;
        std::shared_ptr<student_corpus> corpus;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            stopped_ = true;
            master.swap(master_runner_);
            student.swap(student_runner_);
            corpus = corpus_;
        }
        // An inventory under way ends at its next document, and a feed with it: a host started later makes a corpus
        // of its own. The runners stop outside the lock: a request of the window does not wait for their threads.
        if (corpus)
            corpus->cancel();
        if (master)
            master->stop();
        if (student)
            student->stop();
        // The work under way outside the lock ends before the host is left, writing nothing once it sees the stop.
        while (true)
        {
            {
                std::lock_guard<std::recursive_mutex> lock(m_);
                if (!publishing_ && !closing_ && !finishing_)
                    break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }

    void training_host::start_master_runner(bool resume)
    {
        const json& m = record_["master"];
        const std::string session = m["session"].as_string();
        installation& r = role("master");
        if (!master_store_)
            master_store_ = store_for("master", session);
        std::unique_ptr<master_engine> engine;
        if (pending_master_)
            engine.swap(pending_master_);
        else
            engine = master_engine::restore(*r.relay, *master_store_);
        // The computers its administrator turned away, as the record of this master holds them.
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
        ms.orders_path = join_path(folder_, "master.orders");
        master_runner_.reset(new master_runner(std::move(engine), *master_store_, ms, services_.clock));
        master_runner_->start();
        if (resume)
            event("master: session " + session + " resumed from its checkpoint");
    }

    void training_host::publish_master()
    {
        std::string session, lookup, description, join_key, grant;
        installation* r = nullptr;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            if (stopped_ || publishing_ || !record_.contains("master") || record_["master"]["created"].as_bool(false) ||
                    record_["master"].contains("create_error"))
                return;
            const json& m = record_["master"];
            session = m["session"].as_string();
            r = &role("master");
            if (!master_store_)
                master_store_ = store_for("master", session);
            if (!pending_master_)
            {
                if (!master_store_->exists())
                {
                    // The creation stopped before the first checkpoint: nothing of it reached the relay.
                    event("master: the creation of session " + session + " stopped before its checkpoint; nothing "
                        "to resume");
                    record_.erase("master");
                    save_record();
                    master_store_.reset();
                    return;
                }
                pending_master_ = master_engine::restore(*r->relay, *master_store_);
            }
            // A creation cut short is made again under the same name; a name the relay holds already is ours.
            const infrastructure_keys keys =
                derive_infrastructure_keys(record_["identity"]["fingerprint"].as_string());
            // A master taken up from its checkpoint describes its session with the identity of the
            // infrastructure, which the record holds and a checkpoint never carries.
            pending_master_->set_identity(record_["identity"]["private"].as_string());
            session_description d;
            d.title = m["title"].as_string();
            d.objective = m["objective"].str("foundation");
            d.architecture = m["architecture"].as_string();
            if (m.contains("base_model"))
            {
                d.base_model = m["base_model"];
                d.adapters = m["adapters"];
            }
            description = pending_master_->description(d);
            lookup = keys.lookup_id;
            join_key = keys.join_key;
            grant = m["grant"].as_string();
            publishing_ = true;
        }
        try
        {
            r->relay->with_registration([&] {
                return r->relay->http().create_session(lookup, description, session, join_key, grant);
            });
        }
        catch (const relay_failure& f)
        {
            if (!(f.status() == 409 && f.code() == "id"))
            {
                std::lock_guard<std::recursive_mutex> lock(m_);
                publishing_ = false;
                if (stopped_ || !record_.contains("master") || record_["master"]["session"].as_string() != session)
                    throw std::runtime_error("the roles are stopping: try again in a moment");
                if (!f.transient() && !f.full())
                {
                    // A refusal stays: the administrator purges the session, then creates another.
                    record_["master"]["create_error"] = std::string(f.what());
                    save_record();
                    event(std::string("master: the relay refused the session (") + f.what() + "); purge it");
                    throw std::runtime_error(std::string("the relay refused the session (") + f.what() +
                        "): purge it, then create another");
                }
                publish_retry_at_ = services_.clock() + 60;
                event(std::string("master: the relay did not create the session yet (") + f.what() + ")");
                throw std::runtime_error(std::string("the relay did not answer (") + f.what() +
                    "): the session is created as soon as it does");
            }
        }
        catch (const std::exception& e)
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            publishing_ = false;
            publish_retry_at_ = services_.clock() + 60;
            event(std::string("master: the relay did not create the session yet (") + e.what() + ")");
            throw std::runtime_error(std::string("the relay did not answer (") + e.what() +
                "): the session is created as soon as it does");
        }
        std::lock_guard<std::recursive_mutex> lock(m_);
        publishing_ = false;
        if (stopped_ || !record_.contains("master") || record_["master"]["session"].as_string() != session)
            return;
        record_["master"]["created"] = true;
        record_["master"].erase("grant");
        save_record();
        event("master: session " + session + " created on the relay");
        start_master_runner(false);
    }

    json training_host::create_session(const master_request& req)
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
        const bool generated = req.objective == "distillation";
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
        }
        else
        {
            if (!arch)
                throw std::runtime_error("this component does not hold the architecture " + req.architecture);
            if (req.start_from.empty() != (req.objective != "fine_tuning"))
                throw std::runtime_error(req.start_from.empty()
                    ? "a session of fine tuning takes up a model a session exported, or adapts a model of Albireo: "
                      "name its parameters, or the model"
                    : "only a session of fine tuning takes up a model that a session exported");
        }
        // An architecture of more than 256 tokens learns with the tokenizer of the session, which the master trains
        // on its data, or which the export it takes up carries; a container carries its own.
        const bool needs_tokenizer = arch && arch->vocabulary != 256;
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
        }
        /*
            A session of fine tuning takes up a model that a session exported: the parameters of an export
            of the same architecture, with the tokenizer they were learned for, read as they were written
            and in place of a model drawn from a seed. The file is named by an administrator through the
            elevated pipe, as the folder of an export is. It is read here, before anything is decided and
            outside the lock, through no link of any folder of its way, since a path that blocks on open
            would otherwise hold the host for as long as it takes.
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
            if (!read_file_link_free(req.start_from, root, bytes, static_cast<uint64_t>(bound)))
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
        if (!req.data_folder.empty() || generated || needs_tokenizer)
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
                if (record_.contains("master"))
                    throw std::runtime_error("this computer holds a session of a master already");
            }
            std::vector<std::string> documents, common;
            if (!req.data_folder.empty())
            {
                if (!services_.master_documents)
                    throw std::runtime_error("the data of a master is not available on this computer");
                documents = services_.master_documents(req.data_folder);
                if (documents.empty())
                    throw std::runtime_error("the folder of the data of the master gives no document");
            }
            if (generated)
            {
                if (!services_.generated_documents)
                    throw std::runtime_error("the generation of dialogues is not available on this computer");
                std::vector<std::string> dialogues = services_.generated_documents();
                if (services_.common_documents)
                    common = services_.common_documents();
                if (dialogues.empty())
                    throw std::runtime_error("the generation of this computer wrote no dialogue: generate them first");
                documents.insert(documents.end(), std::make_move_iterator(dialogues.begin()),
                    std::make_move_iterator(dialogues.end()));
            }
            if (needs_tokenizer && !taken_tokenizer.empty())
            {
                // The tokenizer the parameters were learned for, and never another trained on this data.
                tokenizer = taken_tokenizer;
            }
            else if (needs_tokenizer)
            {
                if (documents.empty())
                    throw std::runtime_error("the architecture " + req.architecture + " learns with the tokenizer "
                        "of the session, which its master trains on its data: choose the folder of its data, or a "
                        "distillation on dialogues");
                tokenizer = train_session_tokenizer(common, documents, arch->vocabulary);
            }
            if (!documents.empty())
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
            if (record_.contains("master"))
                throw std::runtime_error("this computer holds a session of a master already");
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
            }
            // The parameters of the export read above, of this architecture and of this many values.
            if (!taken.empty())
            {
                if (taken.size() != layout.size())
                    throw std::runtime_error("the model to take up holds " + std::to_string(taken.size()) +
                        " parameters, and this architecture " + std::to_string(layout.size()));
                initial = taken;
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
            /*
                The clipping norm follows the updates when the master asks for it: the median of what the
                students send, which no student can read of another. A round that hears fewer answers than
                a cohort moves nothing, so a session that waits for fewer students than that keeps the norm
                it opened with, and asking for it there would promise what it cannot do.
            */
            settings.clip_quantile = req.adaptive_clipping && req.min_students >= least_under_reports ? 0.5 : 0;
            /*
                The secure aggregation hides the updates of students on their own documents, three a round at
                least. Its clipping norm stays where the session opens it: the answers on the norm would be read
                within the sum alone, where one student could move the norm of all.
            */
            if (req.secure_aggregation)
            {
                if (!shares.empty() || generated)
                    throw std::runtime_error("the secure aggregation applies to a session on the documents of its "
                        "students, not on the data of its master");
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
            }
            settings.check();

            session = new_identifier();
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
                engine->description(d);
            }
            // The keys reach the disk first, then the record of the host, then the relay.
            std::unique_ptr<workspace_checkpoint_store> store = store_for("master", session);
            store->erase();
            engine->checkpoint(*store);
            remove_file(join_path(folder_, "master.orders"));
            json m = json::object();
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
            m["created"] = false;
            m["grant"] = req.grant;
            m["rounds"] = req.rounds;
            m["data_shares"] = share_count;
            m["data_bytes"] = data_bytes;
            record_["master"] = m;
            save_record();
            master_store_ = std::move(store);
            pending_master_ = std::move(engine);
            event("master: session " + session + " prepared (" + (low_rank ? "adapters of " + req.base_model :
                req.architecture) + ", " + std::to_string(req.rounds) + " rounds)");
        }
        publish_master();
        json out = json::object();
        out["session"] = session;
        return out;
    }

    void training_host::accept(const std::string& key_id)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        if (!master_runner_)
            throw std::runtime_error("no session of a master runs here");
        master_runner_->accept(key_id);
        event("master: request " + key_id + " accepted");
    }

    void training_host::decline(const std::string& key_id)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        if (!master_runner_)
            throw std::runtime_error("no session of a master runs here");
        master_runner_->decline(key_id);
        event("master: request " + key_id + " declined");
    }

    void training_host::exclude(const std::string& key_id)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        if (!master_runner_)
            throw std::runtime_error("no session of a master runs here");
        // The computer behind the key, as its request named it: turned away until its administrator readmits it.
        const master_runner::status s = master_runner_->snapshot();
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
            master_runner_->bar(identity);
            event("master: computer " + identity.substr(0, 16) + " excluded; it comes back only when readmitted");
        }
        else
            event("master: key " + key_id + " excluded");
        master_runner_->exclude(key_id);
    }

    void training_host::readmit(const std::string& identity)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        if (!is_fingerprint(identity) || !record_["students"].contains(identity))
            throw std::runtime_error("this master knows no computer of that fingerprint");
        record_["students"][identity]["excluded"] = false;
        save_record();
        if (master_runner_)
            master_runner_->unbar(identity);
        event("master: computer " + identity.substr(0, 16) + " readmitted; its next request reaches the window");
    }

    void training_host::pause_master()
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        if (!master_runner_)
            throw std::runtime_error("no session of a master runs here");
        master_runner_->pause();
        event("master: the session pauses after the round under way; its members keep their place");
    }

    void training_host::resume_master()
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        if (!master_runner_)
            throw std::runtime_error("no session of a master runs here");
        master_runner_->resume();
        event("master: the session resumes its rounds");
    }

    void training_host::track_students(const master_runner::status& s)
    {
        /*
            The caller holds m_. Every computer the session heard of, by the fingerprint of its identity,
            with the name it gives and when it was last heard: the window of the master lists them across
            its sessions, and the decision to turn one away stays here. The record is written when a
            computer appears or changes its name, and at most once an hour for the rest.
        */
        bool changed = false;
        const long long now = services_.clock();
        // The computers its administrator assigned: a request alone, which anyone holding the published
        // fingerprint may send, enters no record. A computer excluded is recorded by exclude().
        const auto seen = [&](const std::string& identity, const std::string& name) {
            if (!is_fingerprint(identity))
                return;
            json& known = record_["students"][identity];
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

    void training_host::look_for_session()
    {
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            if (stopped_ || finishing_ || record_.contains("student") || is_master() ||
                    record_["identity"]["fingerprint"].as_string().empty() ||
                    !record_["computer"]["available"].as_bool(true) || services_.clock() < next_look_at_ ||
                    !services_.worker)
                return;
            next_look_at_ = services_.clock() + services_.availability_seconds;
        }
        student_request req;
        req.automatic = true;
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
        if (joined && found != last_look_)
            event("student: " + found + "; its master assigns it");
        // Nothing to join: the next look waits three times as long, so that idle followers spare the relay.
        if (!joined)
            next_look_at_ = services_.clock() + 3 * services_.availability_seconds;
        last_look_ = found;
    }

    void training_host::dissolve()
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        if (!master_runner_)
            throw std::runtime_error("no session of a master runs here");
        master_runner_->dissolve();
        event("master: session dissolved; every member stops and purges");
    }

    void training_host::export_bytes(std::string& parameters, std::string& report_text)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        if (!record_.contains("master") || !master_runner_)
            throw std::runtime_error("no session of a master to export");
        const master_runner::status s = master_runner_->snapshot();
        if (!s.ended)
            throw std::runtime_error("the session runs still: it is exported once it ended");
        // The parameters in the order of the layout of the architecture, as raw floats behind a header.
        const std::vector<float> state = master_runner_->state();
        std::ostringstream out;
        dlib::serialize(std::string("albireo-training parameters"), out);
        dlib::serialize(record_["master"]["architecture"].as_string(), out);
        dlib::serialize(state, out);
        /*
            The tokenizer of the session goes with its parameters: an architecture of more than 256 tokens
            holds one row of its embeddings and of its output for each token of that tokenizer, so a
            session that took these parameters up under another one would train a model whose rows no
            longer stand for the tokens they were learned for. Empty for an architecture of bytes.
        */
        dlib::serialize(master_runner_->tokenizer(), out);
        json report = json::object();
        report["session"] = record_["master"]["session"].as_string();
        report["title"] = record_["master"]["title"].as_string();
        report["architecture"] = record_["master"]["architecture"].as_string();
        // The model of Albireo a session of adapters fine-tuned, which the parameters adapt, and their plan.
        if (record_["master"].contains("base_model"))
        {
            report["base_model"] = record_["master"]["base_model"];
            report["adapters"] = record_["master"]["adapters"];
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
        const std::function<void(const std::string&, unsigned long long)>& source_check)
    {
        std::string base_path;
        base_model named;
        adapter_settings settings;
        std::vector<float> state;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            check_running();
            if (!record_.contains("master") || !master_runner_)
                throw std::runtime_error("no session of a master to export");
            if (!record_["master"].contains("base_model"))
                return false;
            if (!master_runner_->snapshot().ended)
                throw std::runtime_error("the session runs still: it is exported once it ended");
            base_path = record_["master"]["base_path"].as_string();
            named = named_model(record_["master"]["base_model"]);
            settings = adapters_of(record_["master"]["adapters"]);
            state = master_runner_->state();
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

    void training_host::export_model(const std::string& folder)
    {
        std::string parameters, report;
        export_bytes(parameters, report);
        if (!dir_exists(folder))
            throw std::runtime_error("the folder " + folder + " does not exist");
        if (!write_file_atomic(join_path(folder, "parameters.bin"), parameters) ||
                !write_file_atomic(join_path(folder, "report.json"), report))
            throw std::runtime_error("the export cannot be written in " + folder);
        // A session of adapters also gives its model whole, the adapters merged into the weights they adapt.
        const std::string merged = join_path(folder, "model.gguf");
        if (export_merged_model(merged + ".partial") && !rename_file(merged + ".partial", merged))
            throw std::runtime_error("the adapted model cannot be written in " + folder);
        std::lock_guard<std::recursive_mutex> lock(m_);
        event("master: final model and report exported to " + folder);
    }

    void training_host::purge_master(bool force)
    {
        std::unique_ptr<master_runner> runner;
        std::string session;
        bool closed = false;
        installation* r = nullptr;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            check_running();
            if (!record_.contains("master"))
                throw std::runtime_error("no session of a master to purge");
            if (publishing_ || closing_)
                throw std::runtime_error("the relay is being told about the session: purge it in a moment");
            // The close or the dissolution leaves for the relay before the checkpoint that holds it goes.
            if (!force && master_runner_ && !master_runner_->snapshot().ended)
                throw std::runtime_error("the session runs still: dissolve it first");
            if (!force && master_runner_ && !master_runner_->snapshot().finished)
                throw waiting_for_relay("the end of the session has not reached the relay yet: purge it once it "
                    "has, or purge it on this computer alone");
            runner.swap(master_runner_);
            session = record_["master"]["session"].as_string();
            closed = record_["master"]["closed"].as_bool(false);
            r = &role("master");
            publishing_ = true;   // no creation and no other purge meanwhile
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
        std::lock_guard<std::recursive_mutex> lock(m_);
        publishing_ = false;
        // A host stopped meanwhile leaves the purge to the host that follows it.
        if (stopped_)
            throw std::runtime_error("the roles restarted during the purge: purge the session again");
        if (!close_error.empty())
            event("master: the relay did not close the session (" + close_error + ")");
        pending_master_.reset();
        if (master_store_)
            master_store_->erase();
        else
            store_for("master", session)->erase();
        master_store_.reset();
        remove_file(join_path(folder_, "master.orders"));
        if (services_.purge)
            services_.purge(master_area(session));
        record_.erase("master");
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
        // The layout of an architecture, built once by the model of a master: a student on the data of its master
        // subscribes before any corpus feeds the worker.
        const auto known = layouts_.find(architecture);
        if (known != layouts_.end())
            return known->second;
        if (!services_.initial_model)
            throw std::runtime_error("the models of the architectures are not available here");
        dlib::parameter_layout layout;
        std::vector<float> unused;
        services_.initial_model(architecture, 1, layout, unused);
        layouts_[architecture] = layout;
        return layout;
    }

    void training_host::start_student(bool resume)
    {
        const json& s = record_["student"];
        const std::string session = s["session"].as_string();
        if (!services_.worker || !services_.generation)
            throw std::runtime_error("the worker of the students is not available here");
        // The local policy the subscription joined with: frozen for its life, a later one waiting for the next.
        const local_policy local = s.contains("policy") ? local_policy::from_json(s["policy"]) : services_.policy;
        std::shared_ptr<student_corpus> corpus;
        {
            std::string key = secret();
            corpus = std::make_shared<student_corpus>(*services_.j, *services_.ws, session, key, local,
                master_rules::from_json(s["description"]["rules"]));
            wipe_secret(key);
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
        // The hook of the tests feeds the documents of the computer; the share of a master goes through the corpus.
        if (feed && !effective.master_data)
            give = [feed, session](worker_client& client) { feed(client, session); };
        else
            give = [corpus, architecture, container, named, checked](worker_client& client) {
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
                corpus->feed(client, architecture, container);
            };
        std::unique_ptr<student_runner> runner(new student_runner(*r.relay, *services_.worker, *services_.generation,
            give, ss, services_.clock));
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
        if (s.contains("leaving"))
            runner->leave(s["leaving"].as_string());
        corpus_ = corpus;
        corpus_at_ = s["corpus_at"].as_int(0);
        student_store_ = std::move(store);
        student_runner_ = std::move(runner);
        student_runner_->start();
        event(std::string("student: session ") + session + (resumed ? " resumed from its checkpoint" : " joined"));
    }

    json training_host::join_session(const student_request& req)
    {
        installation* r = nullptr;
        json ends = json::object();
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            check_running();
            if (record_.contains("student"))
                throw std::runtime_error("this computer is subscribed to a session already");
            ensure_computer();
            r = &role("student");
            if (req.automatic && record_["ends"].is_object())
                ends = record_["ends"];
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
        const session_entry* found = nullptr;
        bool set_aside = false;
        for (const session_entry& e : entries)
        {
            if (e.state != "open" || (!req.session.empty() && e.session != req.session))
                continue;
            if (ends.contains(e.session) && (ends[e.session]["left"].as_bool(false) ||
                    services_.clock() < ends[e.session]["until"].as_int(0)))
            {
                set_aside = true;
                continue;
            }
            if (req.session.empty() ? (!found || e.created > found->created) : true)
                found = &e;
        }
        if (!found)
            throw std::runtime_error(set_aside ? "the session of the master of this infrastructure has turned this "
                "computer away for now" : req.session.empty() ? "the master of this infrastructure has no open session"
                : "the directory lists no such open session");
        const envelope desc = open_description(found->description, found->session, identity);
        const std::string architecture = desc.body["architecture"]["id"].as_string();
        /*
            A session of adapters fine-tunes a model of Albireo, which this computer holds when its own
            Albireo installed the same bytes: found by their digest and their size, then read whole once
            to check them. The master sends no model and reads no file of this computer.
        */
        const bool low_rank = architecture == "adapters";
        if (!low_rank && !find_architecture(architecture))
            throw std::runtime_error("this component does not hold the architecture " + architecture);
        // The settings of the session are read now, so that a description out of its schema is refused here.
        session_settings::from_description(desc.body);
        // An architecture of more than 256 tokens needs the tokenizer of the session, which its description names.
        if (!low_rank && find_architecture(architecture)->vocabulary != 256 &&
                !desc.body["tokenizer"].contains("digest"))
            throw std::runtime_error("this session of " + architecture + " gives no tokenizer");
        // The data the session trains on: the documents of this computer, or a share of the data of its master,
        // as the policy of this computer allows; the subscription keeps that policy for its life.
        local_policy local;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            local = services_.policy;
        }
        {
            const effective_policy e = intersect(local, master_rules::from_json(desc.body["rules"]));
            if (e.master_data)
            {
                if (e.master_data_mb <= 0)
                    throw std::runtime_error("the policy of this computer takes no data of a master");
                const long long largest_mb = desc.body["data"]["largest_mb"].as_int(0);
                if (largest_mb > e.master_data_mb)
                    throw std::runtime_error("a share of this session holds " + std::to_string(largest_mb) +
                        " MB, beyond the " + std::to_string(e.master_data_mb) + " MB of data of a master the policy "
                        "of this computer takes");
                // The share goes into the checkpoint of the subscription, within the budget of the workspace, where
                // a share received again is written before the former one goes.
                const long long room = services_.ws ? services_.ws->budget() - services_.ws->used() : -1;
                if (room >= 0 && 2 * (largest_mb << 20) > room)
                    throw std::runtime_error("the workspace leaves " + std::to_string(room >> 20) + " MiB; a share "
                        "of this session holds " + std::to_string(largest_mb) + " MB");
            }
            else if (!e.local_documents)
                throw std::runtime_error("this session brings no data of its master, and the policy of this computer "
                    "gives it none of its documents");
            // The secure aggregation of a session bounds the noise of its students, which the protection of this
            // computer may exceed.
            const session_settings settings = session_settings::from_description(desc.body);
            if (!e.master_data && settings.secure_aggregation &&
                    e.privacy.noise_multiplier > settings.secure_noise_limit)
                throw std::runtime_error("the protection of this computer adds a noise beyond the limit that the "
                    "secure aggregation of this session allows its students: lower it, or join another session");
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
        std::lock_guard<std::recursive_mutex> lock(m_);
        check_running();
        if (record_.contains("student"))
            throw std::runtime_error("this computer is subscribed to a session already");
        // A look on its own that the administrator overtook meanwhile subscribes nothing.
        if (req.automatic && (!record_["computer"]["available"].as_bool(true) || is_master() ||
                record_["identity"]["fingerprint"].as_string() != identity.fingerprint))
            throw std::runtime_error("this computer no longer takes part on its own in the sessions of this master");
        s["policy"] = local.to_json();
        record_["student"] = s;
        save_record();
        try
        {
            start_student(false);
        }
        catch (...)
        {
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
        if (force)
        {
            // The subscription purges at once, its runner stopped there: the master is told nothing.
            record_["student"]["ended"] = "student_left";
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

    void training_host::set_policy(const local_policy& policy)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        services_.policy = policy;
    }

    bool training_host::has_subscription()
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        return record_.contains("student");
    }

    bool training_host::finish_student()
    {
        std::unique_ptr<student_runner> runner;
        std::shared_ptr<student_corpus> corpus;
        std::unique_ptr<workspace_checkpoint_store> store;
        std::string session, reason;
        bool left = false;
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
            left = s.contains("leaving");
            // What the window keeps of the subscription once it is purged: how it ended and the state it reached.
            last["session"] = session;
            last["title"] = s["title"].as_string();
            last["end_reason"] = reason;
            last["ended_at"] = services_.clock();
            runner.swap(student_runner_);
            corpus.swap(corpus_);
            store.swap(student_store_);
            corpus_at_ = 0;
            finishing_ = true;
        }
        try
        {
            // The inventory under way ends at its next document, and a feed that waits for it with it; then the
            // runner stops, and the corpus is left by every inventory before it goes.
            if (corpus)
                corpus->cancel();
            if (runner)
            {
                runner->stop();
                const student_runner::status st = runner->snapshot();
                last["round"] = st.round;
                last["digest"] = st.digest;
                if (std::isfinite(st.local_loss))
                    last["local_loss"] = st.local_loss;
                runner.reset();
            }
            if (corpus)
                corpus->wait_idle();
            if (!store)
                store = store_for("student", session);
            store->erase();
            if (services_.purge)
                services_.purge(session);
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
        record_.erase("student");
        note_end(session, reason, left);
        save_record();
        event("student: session " + session + " ended (" + reason + ") and purged");
        return true;
    }

    bool training_host::update_corpus(const corpus_builder::walker& walk, const corpus_builder::reader& read,
        const corpus_builder::pseudonymizer& pseudo, const std::string& writer, const corpus_builder::readiness& ready,
        corpus_builder::counts* counts)
    {
        std::shared_ptr<student_corpus> corpus;
        std::string session;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            if (!corpus_ || !record_.contains("student") || record_["student"].contains("ended"))
                return false;
            corpus = corpus_;
            session = record_["student"]["session"].as_string();
        }
        // The inventory runs outside the lock of the host, under the one of the corpus.
        corpus_builder::counts n;
        try
        {
            n = corpus->update(walk, services_.clock(), read, pseudo, writer, ready);
        }
        catch (const std::exception&)
        {
            if (corpus->cancelled())
                return false;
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
        save_record();
        event("student: inventory taken, " + std::to_string(n.used) + " documents in the corpus (" +
            std::to_string(n.added) + " added, " + std::to_string(n.removed) + " removed, " +
            std::to_string(n.excluded) + " set aside)");
        // A worker that waits for its first corpus gets it at its next request.
        if (student_runner_)
            student_runner_->wake();
        return true;
    }

    bool training_host::corpus_policy(effective_policy& policy, std::string& session)
    {
        std::shared_ptr<student_corpus> corpus;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            if (!corpus_ || !record_.contains("student") || record_["student"].contains("ended"))
                return false;
            corpus = corpus_;
            session = record_["student"]["session"].as_string();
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
            return -1;
        // A session that reads no document of this computer needs no inventory.
        if (!corpus_->policy().local_documents)
            return 0;
        if (corpus_at_ == 0)
            return -1;
        return services_.clock() - corpus_at_;
    }

    void training_host::close_master()
    {
        std::string session, end_reason;
        installation* r = nullptr;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            if (stopped_ || closing_ || publishing_ || !master_runner_ || !record_.contains("master") ||
                    record_["master"]["closed"].as_bool(false) || services_.clock() < close_retry_at_)
                return;
            const master_runner::status s = master_runner_->snapshot();
            if (!s.finished)
                return;
            session = record_["master"]["session"].as_string();
            end_reason = s.end_reason;
            r = &role("master");
            closing_ = true;
        }
        std::string error;
        try
        {
            r->relay->with_registration([&] { r->relay->http().close(session); });
        }
        catch (const std::exception& e)
        {
            error = e.what();
        }
        std::lock_guard<std::recursive_mutex> lock(m_);
        closing_ = false;
        if (stopped_)
            return;
        if (!error.empty())
        {
            close_retry_at_ = services_.clock() + 60;
            event("master: the relay did not close the session yet (" + error + ")");
            return;
        }
        if (!record_.contains("master") || record_["master"]["session"].as_string() != session)
            return;
        record_["master"]["closed"] = true;
        record_["master"]["end_reason"] = end_reason;
        save_record();
        event("master: session ended (" + end_reason + "); export the model, then purge");
    }

    void training_host::tick()
    {
        finish_student();
        look_for_session();
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            if (master_runner_ && !stopped_)
                track_students(master_runner_->snapshot());
        }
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
        bool publish = false;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            publish = !stopped_ && !publishing_ && record_.contains("master") &&
                !record_["master"]["created"].as_bool(false) && !record_["master"].contains("create_error") &&
                services_.clock() >= publish_retry_at_;
        }
        if (publish)
        {
            try { publish_master(); }
            catch (const std::exception&) {}   // told in the events
        }
        close_master();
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
        const std::string pinned = record_["identity"]["fingerprint"].as_string();
        role_held["master"] = !record_["identity"]["private"].as_string().empty();
        role_held["fingerprint"] = pinned;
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
            if (!last_look_.empty())
                computer["look"] = last_look_;
            role_held["computer"] = computer;
        }
        out["role"] = role_held;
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
        // What this component can train: the window reads them rather than naming them itself.
        json forms = json::array();
        for (const architecture& a : architectures())
            forms.push_back(a.id);
        out["architectures"] = forms;
        if (record_.contains("master"))
        {
            const json& m = record_["master"];
            json o = json::object();
            o["session"] = m["session"].as_string();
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
            if (master_runner_)
            {
                const master_runner::status s = master_runner_->snapshot();
                o["running"] = s.running;
                o["ended"] = s.ended;
                o["end_reason"] = s.end_reason;
                o["rounds"] = s.rounds;
                o["members"] = static_cast<long long>(s.members);
                o["queued"] = static_cast<long long>(s.queued);
                o["orders"] = static_cast<long long>(s.orders);
                o["digest"] = s.digest;
                o["last_error"] = s.last_error;
                o["paused"] = s.paused;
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
                    if (pool.size() >= 200)
                        break;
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
                    pool.push_back(one);
                }
                o["pool"] = pool;
                json pending = json::array();
                for (const subscription_request& q : s.pending)
                {
                    if (pending.size() >= 200)
                        break;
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
            out["master"] = o;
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
            // A session on the data of its master: the documents of its share, once it came.
            if (corpus_ && corpus_->policy().master_data)
            {
                o["master_data"] = true;
                o["corpus_documents"] = static_cast<long long>(corpus_->documents());
            }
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
            }
            out["student"] = o;
        }
        if (record_.contains("last_student"))
            out["last_student"] = record_["last_student"];
        json events = json::array();
        for (const std::string& e : events_)
            events.push_back(e);
        out["events"] = events;
        return out;
    }

    json training_host::uninstall(int wait_seconds, const std::function<void()>& before_stop)
    {
        json report = json::object();
        // The end of each role leaves for the relay first.
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            if (master_runner_ && !master_runner_->snapshot().ended)
            {
                try { master_runner_->dissolve("master_stopped"); }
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
        bool master_finished = false, student_finished = false, master_runs = false, student_runs = false;
        for (int k = 0; k <= wait_seconds * 2; ++k)
        {
            {
                std::lock_guard<std::recursive_mutex> lock(m_);
                master_runs = master_runner_ != nullptr;
                student_runs = student_runner_ != nullptr;
                master_finished = master_runs && master_runner_->snapshot().finished;
                student_finished = student_runs && student_runner_->snapshot().finished;
            }
            if (((!master_runs || master_finished) && (!student_runs || student_finished)) || k == wait_seconds * 2)
                break;
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
        // The session the dissolution ended closes on the relay, and so does one whose creation the relay may have
        // taken without its answer reaching this computer: a relay that knows no such session holds nothing to end.
        bool closed = false, created = false, master = false;
        std::string session;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            if (record_.contains("master"))
            {
                master = true;
                session = record_["master"]["session"].as_string();
                created = record_["master"]["created"].as_bool(false);
                closed = record_["master"]["closed"].as_bool(false);
            }
        }
        if (master && !closed && wait_seconds > 0 && (master_finished || !created))
        {
            try
            {
                // The installation of the master, taken only here: a failure to read its token is one more reason
                // the relay was not told, and the purge follows all the same.
                installation* r = nullptr;
                {
                    std::lock_guard<std::recursive_mutex> lock(m_);
                    r = &role("master");
                }
                r->relay->with_registration([&] { r->relay->http().close(session); });
                closed = true;
            }
            catch (const relay_failure& f)
            {
                closed = f.status() == 404 && !created;
                if (!closed)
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
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            report["master_told"] = !record_.contains("master") || (closed && (master_finished || !created));
            report["student_told"] = !record_.contains("student") || student_finished ||
                (!student_runs && !store_for("student", record_["student"]["session"].as_string())->exists());
        }
        // Then everything goes, whatever reached the relay.
        if (before_stop)
            before_stop();
        stop();
        std::shared_ptr<student_corpus> corpus;
        std::string student_session, master_session_id;
        {
            std::lock_guard<std::recursive_mutex> lock(m_);
            corpus.swap(corpus_);
            if (record_.contains("student"))
                student_session = record_["student"]["session"].as_string();
            if (record_.contains("master"))
                master_session_id = record_["master"]["session"].as_string();
            pending_master_.reset();
        }
        if (corpus)
        {
            corpus->cancel();
            corpus->wait_idle();
        }
        std::lock_guard<std::recursive_mutex> lock(m_);
        if (!master_session_id.empty())
        {
            (master_store_ ? std::move(master_store_) : store_for("master", master_session_id))->erase();
            if (services_.purge)
                services_.purge(master_area(master_session_id));
        }
        if (!student_session.empty())
        {
            (student_store_ ? std::move(student_store_) : store_for("student", student_session))->erase();
            if (services_.purge)
                services_.purge(student_session);
        }
        master_store_.reset();
        student_store_.reset();
        record_ = json::object();
        for (const char* name : {"host.record", "master.orders", "corpus.secret", "installation-master.token",
                                 "installation-student.token", "master.checkpoint", "student.checkpoint"})
            remove_file(join_path(folder_, name));
        report["purged"] = true;
        return report;
    }
}
}
