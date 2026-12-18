// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

// The checkpoints of the engines: a record in the serialization of dlib, which holds the keys and the
// state of the machine, and parts for the large values, named by the tag of the instance that wrote them
// and by the revision of their content, so that a checkpoint writes again only what changed.

#include "round.h"

#include <atomic>
#include <cstring>
#include <sstream>
#include <stdexcept>

#include "../../albireo/host/crypto.h"

namespace albireo
{
namespace training
{

    // ---------------------------------------------------------------------------------------

    bool memory_checkpoint_store::has_part(const std::string& name)
    {
        std::lock_guard<std::mutex> lock(m_);
        return parts_.count(name) > 0;
    }

    void memory_checkpoint_store::put_part(const std::string& name, const std::string& bytes)
    {
        std::lock_guard<std::mutex> lock(m_);
        parts_[name] = bytes;
        written_ += static_cast<long long>(bytes.size());
    }

    std::string memory_checkpoint_store::get_part(const std::string& name)
    {
        std::lock_guard<std::mutex> lock(m_);
        const auto it = parts_.find(name);
        if (it == parts_.end())
            throw schema_error("checkpoint: the part " + name + " is missing");
        return it->second;
    }

    void memory_checkpoint_store::commit(const std::string& record, const std::vector<std::string>& parts)
    {
        std::lock_guard<std::mutex> lock(m_);
        const std::set<std::string> named(parts.begin(), parts.end());
        for (auto it = parts_.begin(); it != parts_.end();)
            it = named.count(it->first) ? std::next(it) : parts_.erase(it);
        record_ = record;
        committed_ = true;
        ++commits_;
    }

    bool memory_checkpoint_store::load(std::string& record)
    {
        std::lock_guard<std::mutex> lock(m_);
        record = record_;
        return committed_;
    }

    size_t memory_checkpoint_store::parts() const
    {
        std::lock_guard<std::mutex> lock(m_);
        return parts_.size();
    }

    unsigned long memory_checkpoint_store::commits() const
    {
        std::lock_guard<std::mutex> lock(m_);
        return commits_;
    }

    long long memory_checkpoint_store::take_written()
    {
        std::lock_guard<std::mutex> lock(m_);
        const long long w = written_;
        written_ = 0;
        return w;
    }

    // ---------------------------------------------------------------------------------------

    namespace
    {
        // Overwrites a secret held in a string before the string lets it go: the rounds link no code of the
        // certificates, which wipe_secret() belongs to.
        void wipe_secret(std::string& s)
        {
            volatile char* p = s.empty() ? nullptr : &s[0];
            for (size_t i = 0; i < s.size(); ++i)
                p[i] = 0;
            s.clear();
        }

        const std::string record_magic = "albireo-training checkpoint";
        /*
            Version 3 adds the data of the master, version 4 the tokenizer of the session, version 5 the clipping
            norm that follows the updates, version 8 the computers of the members and of the requests, the
            departures awaited, the computers turned away and the pause, version 9 the groups of the blocks of a
            session that aggregates its adapters exactly, their clipping norms, the secure aggregation with the
            residual of a member and the masked inputs its master keeps, and no longer the generator of the noise
            of a student, version 10 the teachers of a distillation whose students write their dialogues (D25),
            version 11 the scores of the contributions of the members and the members of the updates a round
            took, version 12 the members that sent an update of the round under way and the computers turned
            away for harmful updates (D31), version 13 the seeds of the attempts of secure aggregation whose input
            a member released in its round (0.12.0), version 14 the configuration of the students of the master,
            what each member last told of it, and on a student what it received and told of it (0.14.0), version 15
            the synchronization by fragments of the settings and the state a member of such a session trains
            (0.16.0); a record of an earlier version is read without them.
        */
        const int record_version = 15;
        // The layout the records take, record_version unless a test asks for an earlier one.
        std::atomic<int> written_version(record_version);

        // The values of a record, written and read in the same order.
        // Unqualified, so that the serializations a class of dlib declares as its friends are found.
        template <typename T>
        void put(std::ostream& out, const T& v)
        {
            using dlib::serialize;
            serialize(v, out);
        }

        template <typename T>
        void read_into(std::istream& in, T& v)
        {
            using dlib::deserialize;
            deserialize(v, in);
        }

        template <typename T>
        T get(std::istream& in)
        {
            T v;
            read_into(in, v);
            return v;
        }

        void put_json(std::ostream& out, const json& j)
        {
            put(out, j.dump());
        }

        json get_json(std::istream& in)
        {
            const std::string text = get<std::string>(in);
            const json j = json::parse_or_null(text);
            if (j.is_null() && text != "null")
                throw schema_error("checkpoint: a value of the record is no JSON");
            return j;
        }

        template <typename T>
        std::string to_bytes(const T& item)
        {
            std::ostringstream out;
            put(out, item);
            return out.str();
        }

        template <typename T>
        void from_bytes(const std::string& bytes, T& item)
        {
            std::istringstream in(bytes);
            read_into(in, item);
        }

        std::string floats_to_bytes(const std::vector<float>& v)
        {
            std::string bytes(v.size() * sizeof(float), '\0');
            if (!v.empty())
                std::memcpy(&bytes[0], v.data(), bytes.size());
            return bytes;
        }

        std::vector<float> floats_from_bytes(const std::string& bytes, size_t expected)
        {
            if (bytes.size() != expected * sizeof(float))
                throw schema_error("checkpoint: a vector of another size");
            std::vector<float> v(expected);
            if (expected)
                std::memcpy(v.data(), bytes.data(), bytes.size());
            return v;
        }

        void put_settings(std::ostream& out, const session_settings& s)
        {
            put(out, s.consolidation);
            put(out, s.uplink);
            put(out, s.downlink);
            put(out, s.inner_steps);
            put(out, s.curvature_every);
            put(out, s.round_seconds);
            put(out, s.rounds);
            put(out, s.min_students);
            put(out, s.clip_norm);
            put(out, s.max_cohort);
            put(out, s.round_memory_bytes);
            put(out, s.relay_requests_per_second);
            put(out, s.clip_quantile);
            put(out, s.clip_step);
            put(out, s.clip_noise);
            put_json(out, s.stop.to_json(s.rounds));
            put(out, std::string(s.block_groups.begin(), s.block_groups.end()));
            put(out, s.secure_aggregation);
            put(out, s.secure_stage_seconds);
            put(out, s.secure_noise_limit);
            put(out, s.teachers);
            if (written_version >= 11)
            {
                put(out, s.min_contribution);
                put(out, s.contribution_rounds);
            }
            if (written_version >= 15)
            {
                put(out, s.fragments);
                put(out, s.fragment_mixing);
            }
        }

        session_settings get_settings(std::istream& in, int version)
        {
            session_settings s;
            read_into(in, s.consolidation);
            read_into(in, s.uplink);
            read_into(in, s.downlink);
            s.inner_steps = get<long long>(in);
            s.curvature_every = get<long long>(in);
            s.round_seconds = get<long long>(in);
            s.rounds = get<long long>(in);
            s.min_students = get<long long>(in);
            s.clip_norm = get<double>(in);
            s.max_cohort = get<long long>(in);
            s.round_memory_bytes = get<long long>(in);
            s.relay_requests_per_second = get<double>(in);
            if (version >= 5)
            {
                s.clip_quantile = get<double>(in);
                s.clip_step = get<double>(in);
                s.clip_noise = get<double>(in);
            }
            s.stop = stop_conditions::from_json(get_json(in));
            // The groups of the blocks of a session that aggregates its adapters exactly and its secure
            // aggregation, from version 9.
            if (version >= 9)
            {
                const std::string groups = get<std::string>(in);
                s.block_groups.assign(groups.begin(), groups.end());
                s.secure_aggregation = get<bool>(in);
                s.secure_stage_seconds = get<long long>(in);
                s.secure_noise_limit = get<double>(in);
            }
            if (version >= 10)
                s.teachers = get<bool>(in);
            if (version >= 11)
            {
                s.min_contribution = get<double>(in);
                s.contribution_rounds = get<long long>(in);
            }
            if (version >= 15)
            {
                s.fragments = get<long long>(in);
                s.fragment_mixing = get<double>(in);
            }
            s.check();
            return s;
        }

        void put_envelope(std::ostream& out, const envelope& e)
        {
            put(out, e.session);
            put(out, e.type);
            put(out, e.epoch);
            put(out, e.seq);
            put(out, e.from);
            put(out, e.to);
            put(out, e.time);
            put_json(out, e.body);
        }

        envelope get_envelope(std::istream& in)
        {
            envelope e;
            e.session = get<std::string>(in);
            e.type = get<std::string>(in);
            e.epoch = get<long long>(in);
            e.seq = get<long long>(in);
            e.from = get<std::string>(in);
            e.to = get<std::string>(in);
            e.time = get<long long>(in);
            e.body = get_json(in);
            return e;
        }

        void put_record(std::ostream& out, const round_record& r)
        {
            put(out, r.round);
            put(out, r.accepted);
            put(out, r.step);
            put(out, r.loss);
            put(out, static_cast<long long>(r.updates));
            put(out, static_cast<long long>(r.evaluations));
            put(out, static_cast<long long>(r.refused));
            put(out, static_cast<long long>(r.extensions));
            put(out, r.validated);
            put(out, r.validated_low);
            put(out, r.gain);
            put(out, r.rise);
            put(out, r.diverging);
            put(out, r.clip_norm);
        }

        round_record get_record(std::istream& in, int version)
        {
            round_record r;
            r.round = get<long long>(in);
            r.accepted = get<bool>(in);
            r.step = get<double>(in);
            r.loss = get<double>(in);
            r.updates = static_cast<size_t>(get<long long>(in));
            r.evaluations = static_cast<size_t>(get<long long>(in));
            r.refused = static_cast<size_t>(get<long long>(in));
            r.extensions = static_cast<size_t>(get<long long>(in));
            r.validated = get<double>(in);
            r.validated_low = get<double>(in);
            r.gain = get<double>(in);
            r.rise = get<double>(in);
            r.diverging = get<bool>(in);
            if (version >= 5)
                r.clip_norm = get<double>(in);
            return r;
        }

        // The last refusals alone: the journal keeps the others.
        std::vector<std::string> last_refusals(const std::vector<std::string>& all)
        {
            const size_t keep = 256;
            return all.size() <= keep ? all : std::vector<std::string>(all.end() - keep, all.end());
        }

        void begin_record(std::ostream& out, const std::string& role)
        {
            put(out, record_magic);
            put(out, static_cast<int>(written_version));
            put(out, role);
        }

        // Returns the version of the record.
        int check_record(std::istream& in, const std::string& role)
        {
            if (get<std::string>(in) != record_magic)
                throw schema_error("checkpoint: a record of another kind, version or role");
            const int version = get<int>(in);
            if (version < 2 || version > record_version || get<std::string>(in) != role)
                throw schema_error("checkpoint: a record of another kind, version or role");
            return version;
        }

        void end_record(std::istream& in)
        {
            if (get<std::string>(in) != "end" || in.peek() != std::char_traits<char>::eof())
                throw schema_error("checkpoint: a record cut short or longer than what it holds");
        }

        // Writes the part of a value under the tag of the instance and the revision of its content, unless the
        // store holds it already, and names it in parts.
        template <typename F>
        std::string write_part(checkpoint_store& store, std::vector<std::string>& parts, const std::string& tag,
            const std::string& kind, unsigned long long revision, F bytes)
        {
            const std::string name = tag + "-" + kind + "-" + std::to_string(revision);
            if (!store.has_part(name))
                store.put_part(name, bytes());
            parts.push_back(name);
            return name;
        }

        // Reads a record, and throws schema_error for anything the serialization refuses.
        template <typename F>
        void read_record(checkpoint_store& store, F read)
        {
            std::string record;
            if (!store.load(record))
                throw schema_error("checkpoint: the store holds no checkpoint");
            std::istringstream in(record);
            try
            {
                read(in);
            }
            catch (const dlib::serialization_error& e)
            {
                throw schema_error(std::string("checkpoint: ") + e.what());
            }
        }
    }

    void write_checkpoints_as(int version)
    {
        if (version != 0 && (version < 10 || version > record_version))
            throw std::invalid_argument("checkpoints are written in the layout of version 10 to " +
                std::to_string(record_version));
        written_version = version == 0 ? record_version : version;
    }

    // ---------------------------------------------------------------------------------------

    void relay_outbox::save(std::ostream& out, checkpoint_store& store, std::vector<std::string>& parts) const
    {
        put(out, static_cast<long long>(items_.size()));
        for (const item& i : items_)
        {
            put(out, static_cast<int>(i.k));
            put(out, i.name);
            if (i.k == kind::chunk)
            {
                // A chunk of an object keeps its bytes for as long as the object keeps its name.
                const std::string name = "chunk-" + i.name + "-" + std::to_string(i.index);
                if (!store.has_part(name))
                    store.put_part(name, i.bytes);
                parts.push_back(name);
                put(out, name);
            }
            else
                put(out, i.bytes);
            put(out, i.tag);
            put(out, i.records);
            put(out, static_cast<unsigned long long>(i.index));
            put(out, i.through);
            put(out, i.group);
        }
        put(out, wait_for_room_);
        put(out, group_);
        put(out, next_group_);
        put(out, stored_);
        put(out, expires_);
        put(out, sent_);
        put(out, withdrawn_);
        put(out, uncertain_);
        put(out, unanswered_);
        put(out, static_cast<unsigned long long>(groups_refused_));
        put(out, waiting_until_);
        put(out, random_);
        put(out, revision_);
    }

    void relay_outbox::load(std::istream& in, checkpoint_store& store)
    {
        items_.clear();
        const long long count = get<long long>(in);
        if (count < 0 || count > 10000000)
            throw schema_error("checkpoint: an outbox out of bounds");
        for (long long n = 0; n < count; ++n)
        {
            item i;
            const int k = get<int>(in);
            if (k < static_cast<int>(kind::deposit) || k > static_cast<int>(kind::leave))
                throw schema_error("checkpoint: a sending of an unknown kind");
            i.k = static_cast<kind>(k);
            i.name = get<std::string>(in);
            i.bytes = get<std::string>(in);
            if (i.k == kind::chunk)
                i.bytes = store.get_part(i.bytes);
            i.tag = get<std::string>(in);
            read_into(in, i.records);
            i.index = static_cast<size_t>(get<unsigned long long>(in));
            i.through = get<long long>(in);
            i.group = get<long long>(in);
            items_.push_back(std::move(i));
        }
        wait_for_room_ = get<bool>(in);
        group_ = get<long long>(in);
        next_group_ = get<long long>(in);
        read_into(in, stored_);
        read_into(in, expires_);
        read_into(in, sent_);
        read_into(in, withdrawn_);
        read_into(in, uncertain_);
        read_into(in, unanswered_);
        groups_refused_ = static_cast<unsigned long>(get<unsigned long long>(in));
        waiting_until_ = get<long long>(in);
        random_ = get<unsigned long long>(in);
        revision_ = get<unsigned long long>(in);
    }

    // ---------------------------------------------------------------------------------------

    master_engine::master_engine(relay& r, restore_tag) : relay_(r), outbox_(true, 1)
    {
    }

    void master_engine::checkpoint(checkpoint_store& store)
    {
        std::vector<std::string> parts;
        std::ostringstream out;
        begin_record(out, "master");
        put(out, session_);
        put(out, layout_);
        put_settings(out, settings_);
        // The norm the session opened with, which its bounds come from: a master restored keeps the bounds
        // of its session and not those of the norm of the moment.
        put(out, opening_clip_norm_);
        {
            std::string sign = sign_.private_pem(), agree = agree_.private_pem();
            put(out, sign);
            put(out, agree);
            wipe_secret(sign);
            wipe_secret(agree);
        }
        put(out, content_key_);
        put(out, epoch_);
        put(out, seq_);
        for (const auto* group : {&members_, &joining_})
        {
            put(out, static_cast<long long>(group->size()));
            for (const auto& m : *group)
            {
                put(out, m.first);
                put(out, m.second.sign_der);
                put(out, m.second.agree_der);
                put(out, m.second.seq);
                put(out, m.second.heard_at);
                put(out, m.second.resynced_at);
                put(out, m.second.resyncs);
                put(out, m.second.share);
            }
        }
        put(out, resyncing_);
        put(out, removed_);
        put(out, rules_.automatic);
        put(out, static_cast<unsigned long long>(rules_.max_students));
        put(out, static_cast<unsigned long long>(rules_.max_pending));
        put(out, rules_.min_memory_mb);
        put(out, rules_.gpu);
        put(out, rules_.min_tokens_per_second);
        put(out, static_cast<long long>(pending_.size()));
        for (const subscription_request& q : pending_)
        {
            put(out, q.key_id);
            put(out, q.sign_der);
            put(out, q.agree_der);
            put(out, q.memory_mb);
            put(out, q.gpu_mb);
            put(out, q.tokens_per_second);
            put(out, q.documents);
            put(out, q.tokens);
        }
        put(out, pending_seq_);
        put(out, static_cast<long long>(inbox_.size()));
        for (const auto& m : inbox_)
        {
            put(out, m.first);
            put_envelope(out, m.second);
        }
        put(out, static_cast<long long>(admissions_.size()));
        for (const admission& a : admissions_)
        {
            put(out, a.object_id);
            put(out, a.digest);
            put(out, a.epoch);
            put_json(out, a.manifest);
            put(out, a.waiting);
        }
        put(out, last_position_);
        put(out, lease_at_);
        // The large values, each in a part written once per content.
        put(out, write_part(store, parts, tag_, "state", state_rev_, [this] { return floats_to_bytes(state_); }));
        put(out, write_part(store, parts, tag_, "consolidator", consolidator_rev_,
            [this] { return to_bytes(consolidator_); }));
        put(out, write_part(store, parts, tag_, "downlink", downlink_rev_, [this] { return to_bytes(downlink_); }));
        put(out, write_part(store, parts, tag_, "downlink-saved", saved_downlink_rev_,
            [this] { return to_bytes(downlink_saved_); }));
        put(out, write_part(store, parts, tag_, "direction", direction_rev_,
            [this] { return floats_to_bytes(direction_); }));
        put(out, static_cast<long long>(taken_.size()));
        for (size_t i = 0; i < taken_.size(); ++i)
        {
            put(out, taken_[i].first);
            put(out, write_part(store, parts, tag_, "update-" + std::to_string(taken_[i].first), i + 1,
                [this, i] { return taken_[i].second; }));
        }
        put(out, static_cast<int>(phase_));
        put(out, round_);
        put(out, deadline_);
        put(out, after_);
        put(out, now_);
        put(out, heard_);
        put(out, losses_);
        std::vector<unsigned long long> votes(votes_.begin(), votes_.end());
        put(out, votes);
        put(out, before_);
        put(out, rises_);
        put(out, lowest_loss_);
        put_json(out, direction_manifest_);
        put(out, std::vector<std::string>(directions_.begin(), directions_.end()));
        put(out, discarded_);
        put(out, direction_posted_);
        put(out, rekey_);
        put(out, cohort_all_);
        put(out, cohort_seed_);
        put(out, cohort_below_);
        put(out, selected_);
        put(out, expected_);
        put(out, waiting_room_);
        put(out, fold_seconds_);
        put(out, update_bytes_);
        put(out, update_bytes_round_);
        put(out, acked_master_);
        put(out, acked_all_);
        put(out, std::vector<std::pair<long long, long long>>(floors_.begin(), floors_.end()));
        put(out, started_);
        put(out, contributions_);
        put(out, below_quorum_since_);
        put(out, last_taken_at_);
        put(out, blocked_);
        put(out, end_reason_);
        put(out, steps_);
        put(out, static_cast<long long>(history_.size()));
        for (const round_record& r : history_)
            put_record(out, r);
        put(out, last_refusals(refusals_));
        // The names of the parts go on after a restore: the parts that did not change are not written again.
        put(out, tag_);
        put(out, std::vector<unsigned long long>{state_rev_, consolidator_rev_, downlink_rev_, saved_downlink_rev_,
            direction_rev_});
        // The shares of the data, whose documents never change, each in a part of its own; their keys in the record.
        put(out, static_cast<long long>(data_.size()));
        for (size_t k = 0; k < data_.size(); ++k)
        {
            put(out, write_part(store, parts, tag_, "data-" + std::to_string(k), 1,
                [this, k] { return pack_documents(data_[k].documents); }));
            put(out, data_[k].object_id);
            std::string key = data_[k].key;
            put(out, key);
            wipe_secret(key);
            put_json(out, data_[k].manifest);
            put(out, data_[k].posted_at);
            put(out, data_[k].former_id);
            put(out, data_[k].digest);
        }
        // The tokenizer of the session in a part of its own, and its objects beside the states of the admissions.
        put(out, !tokenizer_.empty());
        if (!tokenizer_.empty())
            put(out, write_part(store, parts, tag_, "tokenizer", 1, [this] { return tokenizer_; }));
        put(out, static_cast<long long>(admissions_.size()));
        for (const admission& a : admissions_)
        {
            put(out, a.tokenizer_object_id);
            put_json(out, a.tokenizer_manifest);
        }
        // The computers of the members, of those joining and of the requests, in the order written above.
        for (const auto* group : {&members_, &joining_})
            for (const auto& m : *group)
            {
                put(out, m.second.identity);
                put(out, m.second.name);
            }
        for (const subscription_request& q : pending_)
        {
            put(out, q.identity);
            put(out, q.name);
        }
        put(out, leaving_);
        put(out, barred_);
        put(out, paused_);
        put(out, paused_since_);
        put(out, group_clip_norms_);
        // The masked inputs the round of secure aggregation under way keeps on the relay, which a master started
        // again drops.
        std::vector<std::string> kept;
        for (const auto& i : secure_inputs_)
            kept.push_back(i.second.manifest.object_id);
        put(out, kept);
        // The teachers of a distillation whose students write their dialogues, the revision of the last
        // assignment, and the teacher and the last report of each member and of each computer about to enter.
        put(out, teacher_rule_);
        put(out, static_cast<long long>(teachers_.size()));
        for (const teacher_entry& t : teachers_)
        {
            put(out, t.model);
            put(out, t.weight);
        }
        put(out, teacher_revision_);
        for (const auto* group : {&members_, &joining_})
            for (const auto& m : *group)
            {
                put(out, m.second.teacher);
                put(out, m.second.teacher_revision);
                put_json(out, m.second.teacher_report);
            }
        /*
            The contribution of each member and of each computer about to enter, the member of each update the
            round took, the members that sent an update of the round under way and the computers turned away for
            harmful updates (D31).
        */
        if (written_version >= 11)
        {
            for (const auto* group : {&members_, &joining_})
                for (const auto& m : *group)
                {
                    put(out, m.second.drawn);
                    put(out, m.second.taken);
                    put(out, m.second.refused);
                    put(out, m.second.aligned);
                    put(out, m.second.reliability);
                    put(out, m.second.validity);
                    put(out, m.second.alignment);
                }
            put(out, taken_members_);
        }
        if (written_version >= 12)
        {
            put(out, sent_);
            put(out, contribution_bars_);
        }
        // The configuration of the students, and what each member and each computer about to enter last told of it.
        if (written_version >= 14)
        {
            put_json(out, managed_);
            for (const auto* group : {&members_, &joining_})
                for (const auto& m : *group)
                    put_json(out, m.second.managed_report);
        }
        outbox_.save(out, store, parts);
        put(out, std::string("end"));
        std::string record = out.str();
        store.commit(record, parts);
        wipe_secret(record);
        saved_ = true;
        saved_revision_ = outbox_.revision();
    }

    std::unique_ptr<master_engine> master_engine::restore(relay& r, checkpoint_store& store)
    {
        std::unique_ptr<master_engine> e(new master_engine(r, restore_tag()));
        read_record(store, [&](std::istream& in) {
            const int version = check_record(in, "master");
            e->session_ = get<std::string>(in);
            read_into(in, e->layout_);
            e->settings_ = get_settings(in, version);
            // A record written before the opening norm was kept gives the norm of its moment, the closest
            // to the bounds of its session this version can read.
            e->set_clip_bounds(version >= 6 ? get<double>(in) : e->settings_.clip_norm);
            {
                std::string sign = get<std::string>(in), agree = get<std::string>(in);
                e->sign_ = key_pair::from_private_pem(sign);
                e->agree_ = key_pair::from_private_pem(agree);
                wipe_secret(sign);
                wipe_secret(agree);
            }
            e->content_key_ = get<std::string>(in);
            e->epoch_ = get<long long>(in);
            e->seq_ = get<long long>(in);
            for (auto* group : {&e->members_, &e->joining_})
            {
                const long long n = get<long long>(in);
                for (long long k = 0; k < n; ++k)
                {
                    const std::string id = get<std::string>(in);
                    member m;
                    m.sign_der = get<std::string>(in);
                    m.agree_der = get<std::string>(in);
                    m.seq = get<long long>(in);
                    m.heard_at = get<long long>(in);
                    m.resynced_at = get<long long>(in);
                    m.resyncs = get<int>(in);
                    if (version >= 3)
                        m.share = get<long long>(in);
                    (*group)[id] = m;
                }
            }
            read_into(in, e->resyncing_);
            read_into(in, e->removed_);
            // A record written when a subscription carried the proof of an organization: read and left.
            if (version < 7)
                get<std::string>(in);
            e->rules_.automatic = get<bool>(in);
            e->rules_.max_students = static_cast<size_t>(get<unsigned long long>(in));
            e->rules_.max_pending = static_cast<size_t>(get<unsigned long long>(in));
            e->rules_.min_memory_mb = get<long long>(in);
            e->rules_.gpu = get<bool>(in);
            e->rules_.min_tokens_per_second = get<double>(in);
            const long long pending = get<long long>(in);
            for (long long k = 0; k < pending; ++k)
            {
                subscription_request q;
                q.key_id = get<std::string>(in);
                q.sign_der = get<std::string>(in);
                q.agree_der = get<std::string>(in);
                q.memory_mb = get<long long>(in);
                q.gpu_mb = get<long long>(in);
                q.tokens_per_second = get<double>(in);
                q.documents = get<long long>(in);
                q.tokens = get<long long>(in);
                e->pending_.push_back(q);
            }
            read_into(in, e->pending_seq_);
            const long long inbox = get<long long>(in);
            for (long long k = 0; k < inbox; ++k)
            {
                const std::string id = get<std::string>(in);
                e->inbox_.push_back(std::make_pair(id, get_envelope(in)));
            }
            const long long admissions = get<long long>(in);
            for (long long k = 0; k < admissions; ++k)
            {
                admission a;
                a.object_id = get<std::string>(in);
                a.digest = get<std::string>(in);
                a.epoch = get<long long>(in);
                a.manifest = get_json(in);
                read_into(in, a.waiting);
                e->admissions_.push_back(a);
            }
            e->last_position_ = get<long long>(in);
            e->lease_at_ = get<long long>(in);
            e->state_ = floats_from_bytes(store.get_part(get<std::string>(in)), e->layout_.size());
            from_bytes(store.get_part(get<std::string>(in)), e->consolidator_);
            from_bytes(store.get_part(get<std::string>(in)), e->downlink_);
            from_bytes(store.get_part(get<std::string>(in)), e->downlink_saved_);
            const std::string direction = store.get_part(get<std::string>(in));
            if (!direction.empty())
                e->direction_ = floats_from_bytes(direction, e->layout_.size());
            const long long taken = get<long long>(in);
            for (long long k = 0; k < taken; ++k)
            {
                const long long base_round = get<long long>(in);
                e->taken_.push_back(std::make_pair(base_round, store.get_part(get<std::string>(in))));
            }
            const int phase = get<int>(in);
            if (phase < static_cast<int>(phase::train) || phase > static_cast<int>(phase::done))
                throw schema_error("checkpoint: a phase of no kind");
            e->phase_ = static_cast<master_engine::phase>(phase);
            e->round_ = get<long long>(in);
            e->deadline_ = get<long long>(in);
            e->after_ = get<long long>(in);
            e->now_ = get<long long>(in);
            read_into(in, e->heard_);
            read_into(in, e->losses_);
            const std::vector<unsigned long long> votes = get<std::vector<unsigned long long>>(in);
            e->votes_.assign(votes.begin(), votes.end());
            read_into(in, e->before_);
            read_into(in, e->rises_);
            read_into(in, e->lowest_loss_);
            e->direction_manifest_ = get_json(in);
            const std::vector<std::string> directions = get<std::vector<std::string>>(in);
            e->directions_.assign(directions.begin(), directions.end());
            read_into(in, e->discarded_);
            e->direction_posted_ = get<bool>(in);
            e->rekey_ = get<bool>(in);
            e->cohort_all_ = get<bool>(in);
            e->cohort_seed_ = get<std::string>(in);
            e->cohort_below_ = get<long long>(in);
            read_into(in, e->selected_);
            read_into(in, e->expected_);
            e->waiting_room_ = get<bool>(in);
            e->fold_seconds_ = get<double>(in);
            e->update_bytes_ = get<long long>(in);
            e->update_bytes_round_ = get<long long>(in);
            e->acked_master_ = get<long long>(in);
            e->acked_all_ = get<long long>(in);
            const auto floors = get<std::vector<std::pair<long long, long long>>>(in);
            e->floors_.assign(floors.begin(), floors.end());
            e->started_ = get<long long>(in);
            e->contributions_ = get<long long>(in);
            e->below_quorum_since_ = get<long long>(in);
            e->last_taken_at_ = get<long long>(in);
            e->blocked_ = get<bool>(in);
            e->end_reason_ = get<std::string>(in);
            read_into(in, e->steps_);
            const long long history = get<long long>(in);
            for (long long k = 0; k < history; ++k)
                e->history_.push_back(get_record(in, version));
            read_into(in, e->refusals_);
            e->tag_ = get<std::string>(in);
            const std::vector<unsigned long long> revisions = get<std::vector<unsigned long long>>(in);
            if (revisions.size() != 5 || e->tag_.size() != 8)
                throw schema_error("checkpoint: the names of the parts out of their form");
            e->state_rev_ = revisions[0];
            e->consolidator_rev_ = revisions[1];
            e->downlink_rev_ = revisions[2];
            e->saved_downlink_rev_ = revisions[3];
            e->direction_rev_ = revisions[4];
            const long long shares = version >= 3 ? get<long long>(in) : 0;
            if (shares < 0 || shares > 100000)
                throw schema_error("checkpoint: shares of data out of bounds");
            for (long long k = 0; k < shares; ++k)
            {
                /*
                    A document that is no text, which the share of a checkpoint of a former version may hold, is
                    taken in its text form (0.19.0): the share then goes again, under its new digest, at its next
                    sending.
                */
                data_share d;
                bool rewritten = false;
                d.documents = unpack_documents(store.get_part(get<std::string>(in)), 10000000, true, &rewritten);
                d.object_id = get<std::string>(in);
                d.key = get<std::string>(in);
                d.manifest = get_json(in);
                d.posted_at = get<long long>(in);
                d.former_id = get<std::string>(in);
                d.digest = get<std::string>(in);
                if (rewritten)
                {
                    d.digest = sha256_hex(pack_documents(d.documents));
                    d.posted_at = -data_refresh_seconds - 1;
                }
                e->data_.push_back(std::move(d));
            }
            // The share of each member names one of the shares, or none.
            for (const auto* group : {&e->members_, &e->joining_})
                for (const auto& g : *group)
                    if (g.second.share < -1 || g.second.share >= shares)
                        throw schema_error("checkpoint: a member with a share out of bounds");
            if (version >= 4)
            {
                if (get<bool>(in))
                {
                    e->tokenizer_ = store.get_part(get<std::string>(in));
                    if (e->tokenizer_.empty() ||
                        static_cast<long long>(e->tokenizer_.size()) > max_session_tokenizer_bytes)
                        throw schema_error("checkpoint: a tokenizer out of bounds");
                    e->tokenizer_digest_ = sha256_hex(e->tokenizer_);
                }
                if (get<long long>(in) != static_cast<long long>(e->admissions_.size()))
                    throw schema_error("checkpoint: the tokenizers of the admissions out of their form");
                for (admission& a : e->admissions_)
                {
                    a.tokenizer_object_id = get<std::string>(in);
                    a.tokenizer_manifest = get_json(in);
                }
            }
            if (version >= 8)
            {
                for (auto* group : {&e->members_, &e->joining_})
                    for (auto& m : *group)
                    {
                        m.second.identity = get<std::string>(in);
                        m.second.name = get<std::string>(in);
                    }
                for (subscription_request& q : e->pending_)
                {
                    q.identity = get<std::string>(in);
                    q.name = get<std::string>(in);
                }
                read_into(in, e->leaving_);
                read_into(in, e->barred_);
                e->paused_ = get<bool>(in);
                e->paused_since_ = get<long long>(in);
                for (const auto& l : e->leaving_)
                    if (!e->members_.count(l.first))
                        throw schema_error("checkpoint: a departure of no member");
            }
            std::vector<std::string> kept;
            if (version >= 9)
            {
                read_into(in, e->group_clip_norms_);
                for (double n : e->group_clip_norms_)
                    if (!(n >= min_clip_norm && n <= max_clip_norm))
                        throw schema_error("checkpoint: a clipping norm of a group out of its bounds");
                read_into(in, kept);
                for (const std::string& id : kept)
                    if (id.size() != 32 || id.find_first_not_of("0123456789abcdef") != std::string::npos)
                        throw schema_error("checkpoint: an object of a secure aggregation out of its form");
            }
            if (version >= 10)
            {
                const std::string rule = get<std::string>(in);
                const long long count = get<long long>(in);
                if (count < 0 || count > 8 || (count == 0) != rule.empty())
                    throw schema_error("checkpoint: teachers out of their bounds");
                std::vector<teacher_entry> teachers(static_cast<size_t>(count));
                for (teacher_entry& t : teachers)
                {
                    t.model = get<std::string>(in);
                    t.weight = get<double>(in);
                }
                if (count > 0)
                {
                    // Checked as the master checks them when its session is created.
                    const long long started = e->started_;
                    e->started_ = 0;
                    try
                    {
                        e->set_teachers(rule, teachers);
                    }
                    catch (const std::invalid_argument&)
                    {
                        throw schema_error("checkpoint: teachers out of their form");
                    }
                    e->started_ = started;
                }
                e->teacher_revision_ = get<long long>(in);
                if (e->teacher_revision_ < 1 || e->teacher_revision_ > (1LL << 53))
                    throw schema_error("checkpoint: a revision of the teachers out of its bounds");
                for (auto* group : {&e->members_, &e->joining_})
                    for (auto& m : *group)
                    {
                        m.second.teacher = get<long long>(in);
                        m.second.teacher_revision = get<long long>(in);
                        m.second.teacher_report = get_json(in);
                        if (m.second.teacher < -1 || m.second.teacher >= count || m.second.teacher_revision < 1 ||
                                m.second.teacher_revision > e->teacher_revision_ ||
                                !(m.second.teacher_report.is_null() || m.second.teacher_report.is_object()))
                            throw schema_error("checkpoint: the teacher of a member out of its bounds");
                    }
            }
            if (version >= 11)
            {
                const auto unit = [](double v) { return v >= 0 && v <= 1; };
                for (auto* group : {&e->members_, &e->joining_})
                    for (auto& m : *group)
                    {
                        m.second.drawn = get<long long>(in);
                        m.second.taken = get<long long>(in);
                        m.second.refused = get<long long>(in);
                        m.second.aligned = get<long long>(in);
                        m.second.reliability = get<double>(in);
                        m.second.validity = get<double>(in);
                        m.second.alignment = get<double>(in);
                        if (m.second.drawn < 0 || m.second.taken < 0 || m.second.refused < 0 || m.second.aligned < 0 ||
                                !unit(m.second.reliability) || !unit(m.second.validity) ||
                                !(m.second.alignment >= -1 && m.second.alignment <= 1))
                            throw schema_error("checkpoint: the contribution of a member out of its bounds");
                    }
                read_into(in, e->taken_members_);
            }
            if (version >= 12)
            {
                read_into(in, e->sent_);
                read_into(in, e->contribution_bars_);
                for (const auto& b : e->contribution_bars_)
                    if (b.first.empty() || b.first.size() > 128 || b.second < 0)
                        throw schema_error("checkpoint: a computer turned away out of its form");
                for (const auto& b : e->contribution_bars_)
                    e->barred_.insert(b.first);
            }
            if (version >= 14)
            {
                const json managed = get_json(in);
                /*
                    As set_managed() checked it, so that no member receives what it would refuse; nothing is sent
                    again. A configuration the schema of this release refuses is left out, whatever it held: the
                    record of the host gives the configuration again (training_host::start_master_runner()), and the
                    rest of the session reads on.
                */
                if (!managed.is_null())
                {
                    try
                    {
                        e->managed_ = checked_managed(managed);
                    }
                    catch (const schema_error&)
                    {
                        e->managed_ = json();
                    }
                }
                /*
                    What a member told is shown alone: a report out of the schema reads as none. The time of the last
                    sending is not kept: the first report after the restore sets it (read_report()).
                */
                for (auto* group : {&e->members_, &e->joining_})
                    for (auto& m : *group)
                    {
                        m.second.managed_report = get_json(in);
                        if (!m.second.managed_report.is_null() && !managed_report_form(m.second.managed_report))
                            m.second.managed_report = json();
                        m.second.managed_sent_at = -1;
                    }
            }
            // The members of the updates a round took: one each, or none for a record that did not keep them.
            if (e->taken_members_.size() != e->taken_.size())
                e->taken_members_.clear();
            e->outbox_.load(in, store);
            end_record(in);
            // The round of secure aggregation that the stop cut short ends here: its masked inputs leave the relay.
            for (const std::string& id : kept)
                e->outbox_.drop_object(id);
        });
        if (e->consolidator_.layout().size() != e->layout_.size())
            throw schema_error("checkpoint: a consolidator of another layout");
        // The updates the round took go back to the consolidator, which proposes again what it proposed: the
        // direction published stays the one restored.
        for (const auto& t : e->taken_)
        {
            std::istringstream in(t.second);
            std::string delta_plain, curvature_plain;
            read_into(in, delta_plain);
            read_into(in, curvature_plain);
            dlib::compressed_delta packed;
            from_bytes(delta_plain, packed);
            dlib::curvature_summary curvature;
            if (!curvature_plain.empty())
                from_bytes(curvature_plain, curvature);
            e->consolidator_.add(packed, 1.0, curvature, t.first);
        }
        // The fragment of the round alone in a session by fragments, as the round consolidated it (0.16.0).
        if (e->phase_ == phase::evaluations && !e->consolidator_.consolidate(e->fragment_selection()))
            throw schema_error("checkpoint: the updates of the round no longer consolidate");
        e->saved_ = true;
        e->saved_revision_ = e->outbox_.revision();
        return e;
    }

    // ---------------------------------------------------------------------------------------

    student_engine::student_engine(relay& r, trainable& model, restore_tag) : relay_(r), model_(model)
    {
    }

    void student_engine::checkpoint(checkpoint_store& store)
    {
        std::vector<std::string> parts;
        std::ostringstream out;
        begin_record(out, "student");
        put(out, session_);
        put(out, master_sign_);
        put(out, master_agree_);
        put_settings(out, settings_);
        put(out, layout_);
        {
            std::string sign = sign_.private_pem(), agree = agree_.private_pem();
            put(out, sign);
            put(out, agree);
            wipe_secret(sign);
            wipe_secret(agree);
        }
        put(out, keys_);
        put(out, seq_);
        put(out, master_seq_);
        put(out, master_seq_own_);
        put(out, after_all_);
        put(out, after_own_);
        put(out, stopped_);
        put(out, end_reason_);
        put(out, heard_at_);
        put(out, reported_at_);
        put(out, trained_tokens_);
        put(out, round_);
        put(out, write_part(store, parts, tag_, "state", state_rev_, [this] { return floats_to_bytes(state_); }));
        put(out, write_part(store, parts, tag_, "uplink", uplink_rev_, [this] { return to_bytes(uplink_); }));
        put(out, write_part(store, parts, tag_, "direction", direction_rev_,
            [this] { return floats_to_bytes(direction_); }));
        put(out, have_state_);
        put(out, direction_round_);
        put(out, trained_round_);
        put(out, evaluated_round_);
        put(out, now_);
        put(out, privacy_.local_data);
        put(out, privacy_.noise_multiplier);
        put(out, privacy_.vote_epsilon);
        put(out, privacy_.max_epsilon);
        put(out, privacy_.delta);
        put(out, spent_);
        put(out, exhausted_);
        put(out, failed_rounds_);
        put(out, stuck_since_);
        put(out, skipped_round_);
        put(out, withdrawn_round_);
        put(out, deadline_);
        put(out, poll_);
        put(out, acked_own_);
        put(out, subscribed_at_);
        put(out, syncing_);
        put(out, resync_at_);
        put(out, static_cast<long long>(unsent_.size()));
        for (const auto& u : unsent_)
        {
            put(out, u.first);
            put(out, u.second.first);
            put(out, write_part(store, parts, tag_, "unsent-" + std::to_string(u.first), 1,
                [&u] { return to_bytes(u.second.second); }));
        }
        put(out, storage_);
        put(out, last_refusals(refusals_));
        put(out, subscribed_);
        put(out, local_loss_);
        put(out, local_round_);
        put(out, tag_);
        put(out, std::vector<unsigned long long>{state_rev_, uplink_rev_, direction_rev_});
        put(out, write_part(store, parts, tag_, "data", data_rev_, [this] {
            return data_ ? pack_documents(*data_) : pack_documents(std::vector<std::string>());
        }));
        put(out, data_revision_);
        put(out, data_rev_);
        put(out, data_digest_);
        put(out, static_cast<bool>(tokenizer_));
        if (tokenizer_)
            put(out, write_part(store, parts, tag_, "tokenizer", tokenizer_rev_, [this] { return *tokenizer_; }));
        put(out, tokenizer_digest_);
        put(out, tokenizer_rev_);
        put(out, write_part(store, parts, tag_, "secure", uplink_rev_,
            [this] { return floats_to_bytes(secure_residual_); }));
        // The teachers of a distillation whose students write their dialogues, and where the generation stands.
        put_json(out, teacher_body_);
        put_json(out, teacher_state_);
        put_json(out, teacher_told_);
        put(out, teacher_told_at_);
        if (written_version >= 13)
        {
            put(out, secure_answered_round_);
            put(out, std::vector<std::string>(secure_answered_.begin(), secure_answered_.end()));
        }
        // The configuration of the students its master gave, and where it stands on this computer.
        if (written_version >= 14)
        {
            put_json(out, managed_body_);
            put_json(out, managed_state_);
            put_json(out, managed_told_);
            put(out, managed_told_at_);
        }
        // The state a member of a session by fragments trains from round to round (0.16.0).
        if (written_version >= 15)
        {
            put(out, write_part(store, parts, tag_, "own", own_rev_, [this] { return floats_to_bytes(own_); }));
            put(out, own_rev_);
        }
        outbox_.save(out, store, parts);
        put(out, std::string("end"));
        std::string record = out.str();
        store.commit(record, parts);
        wipe_secret(record);
        saved_ = true;
        saved_revision_ = outbox_.revision();
    }

    std::string student_engine::spending_of(relay& r, checkpoint_store& store, bool& bounded)
    {
        // A restore with no model behind it: the engine only reads the checkpoint, and nothing trains.
        class no_model : public trainable
        {
        public:
            dlib::parameter_layout layout() override { return dlib::parameter_layout(); }
            void get_parameters(std::vector<float>& out) override { out.clear(); }
            void set_parameters(const std::vector<float>&) override {}
            double train_step(std::vector<float>*) override { throw std::logic_error("no model to train"); }
            double evaluation_loss() override { throw std::logic_error("no model to evaluate"); }
            double tokens_per_step() override { return 0; }
        };
        no_model model;
        const std::unique_ptr<student_engine> e = restore(r, model, store);
        bounded = e->privacy_.local_data && e->privacy_.max_epsilon > 0;
        return e->spending();
    }

    std::unique_ptr<student_engine> student_engine::restore(relay& r, trainable& model, checkpoint_store& store)
    {
        std::unique_ptr<student_engine> e(new student_engine(r, model, restore_tag()));
        read_record(store, [&](std::istream& in) {
            const int version = check_record(in, "student");
            e->session_ = get<std::string>(in);
            e->master_sign_ = get<std::string>(in);
            e->master_agree_ = get<std::string>(in);
            e->settings_ = get_settings(in, version);
            // The norm of the checkpoint is what a restored student measures the rounds to come against.
            e->opening_clip_norm_ = e->settings_.clip_norm;
            read_into(in, e->layout_);
            {
                std::string sign = get<std::string>(in), agree = get<std::string>(in);
                e->sign_ = key_pair::from_private_pem(sign);
                e->agree_ = key_pair::from_private_pem(agree);
                wipe_secret(sign);
                wipe_secret(agree);
            }
            read_into(in, e->keys_);
            e->seq_ = get<long long>(in);
            e->master_seq_ = get<long long>(in);
            e->master_seq_own_ = get<long long>(in);
            e->after_all_ = get<long long>(in);
            e->after_own_ = get<long long>(in);
            e->stopped_ = get<bool>(in);
            e->end_reason_ = get<std::string>(in);
            e->heard_at_ = get<long long>(in);
            e->reported_at_ = get<long long>(in);
            e->trained_tokens_ = get<long long>(in);
            e->round_ = get<long long>(in);
            const std::string state = store.get_part(get<std::string>(in));
            if (!state.empty())
                e->state_ = floats_from_bytes(state, e->layout_.size());
            from_bytes(store.get_part(get<std::string>(in)), e->uplink_);
            const std::string direction = store.get_part(get<std::string>(in));
            if (!direction.empty())
                e->direction_ = floats_from_bytes(direction, e->layout_.size());
            e->have_state_ = get<bool>(in);
            e->direction_round_ = get<long long>(in);
            e->trained_round_ = get<long long>(in);
            e->evaluated_round_ = get<long long>(in);
            e->now_ = get<long long>(in);
            e->privacy_.local_data = get<bool>(in);
            e->privacy_.noise_multiplier = get<double>(in);
            e->privacy_.vote_epsilon = get<double>(in);
            e->privacy_.max_epsilon = get<double>(in);
            e->privacy_.delta = get<double>(in);
            read_into(in, e->spent_);
            e->exhausted_ = get<bool>(in);
            e->failed_rounds_ = get<int>(in);
            e->stuck_since_ = get<long long>(in);
            e->skipped_round_ = get<long long>(in);
            e->withdrawn_round_ = get<long long>(in);
            e->deadline_ = get<long long>(in);
            e->poll_ = get<long long>(in);
            e->acked_own_ = get<long long>(in);
            e->subscribed_at_ = get<long long>(in);
            e->syncing_ = get<bool>(in);
            e->resync_at_ = get<long long>(in);
            const long long unsent = get<long long>(in);
            for (long long k = 0; k < unsent; ++k)
            {
                const long long op = get<long long>(in);
                const long long round = get<long long>(in);
                dlib::compressed_delta packed;
                from_bytes(store.get_part(get<std::string>(in)), packed);
                e->unsent_[op] = std::make_pair(round, packed);
            }
            e->storage_ = get<std::string>(in);
            /*
                The state restored is taken for told once the member is accepted: a restore sends no report of its own
                for it (0.10.0). A request still pending could tell nothing: its first report tells it.
            */
            e->storage_told_ = e->keys_.empty() ? std::string("ok") : e->storage_;
            e->unreported_ = true;
            // The generator of the noise, which a record before version 9 kept and none keeps now.
            if (version < 9)
            {
                dlib::rand former;
                read_into(in, former);
            }
            read_into(in, e->refusals_);
            e->subscribed_ = get<bool>(in);
            e->local_loss_ = get<double>(in);
            e->local_round_ = get<long long>(in);
            e->tag_ = get<std::string>(in);
            const std::vector<unsigned long long> revisions = get<std::vector<unsigned long long>>(in);
            if (revisions.size() != 3 || e->tag_.size() != 8)
                throw schema_error("checkpoint: the names of the parts out of their form");
            e->state_rev_ = revisions[0];
            e->uplink_rev_ = revisions[1];
            e->direction_rev_ = revisions[2];
            if (version >= 3)
            {
                // A document that is no text, which a share of a former version may hold, is taken in its text form.
                std::vector<std::string> documents = unpack_documents(store.get_part(get<std::string>(in)), 10000000,
                    true);
                if (!documents.empty())
                    e->data_ = std::make_shared<const std::vector<std::string>>(std::move(documents));
                e->data_revision_ = get<unsigned long long>(in);
                e->data_rev_ = get<unsigned long long>(in);
                e->data_digest_ = get<std::string>(in);
            }
            if (version >= 4)
            {
                if (get<bool>(in))
                {
                    std::string bytes = store.get_part(get<std::string>(in));
                    if (bytes.empty() || static_cast<long long>(bytes.size()) > max_session_tokenizer_bytes)
                        throw schema_error("checkpoint: a tokenizer out of bounds");
                    e->tokenizer_ = std::make_shared<const std::string>(std::move(bytes));
                }
                e->tokenizer_digest_ = get<std::string>(in);
                e->tokenizer_rev_ = get<unsigned long long>(in);
                if (e->tokenizer_ && sha256_hex(*e->tokenizer_) != e->tokenizer_digest_)
                    throw schema_error("checkpoint: a tokenizer that differs from its digest");
            }
            if (version >= 9)
            {
                const std::string residual = store.get_part(get<std::string>(in));
                if (!residual.empty())
                    e->secure_residual_ = floats_from_bytes(residual, e->layout_.size());
            }
            if (version >= 10)
            {
                e->teacher_body_ = get_json(in);
                e->teacher_state_ = get_json(in);
                e->teacher_told_ = get_json(in);
                e->teacher_told_at_ = get<long long>(in);
                if (!e->teacher_body_.is_null())
                {
                    // As the wire checked it when it came, and for this member.
                    check_body("teacher", e->teacher_body_);
                    if (e->teacher_body_["student"].as_string() != e->sign_.key_id())
                        throw schema_error("checkpoint: the teachers of another student");
                }
                for (const json* j : {&e->teacher_state_, &e->teacher_told_})
                    if (!(j->is_null() || j->is_object()))
                        throw schema_error("checkpoint: a state of the generation out of its form");
            }
            if (version >= 13)
            {
                e->secure_answered_round_ = get<long long>(in);
                const std::vector<std::string> answered = get<std::vector<std::string>>(in);
                if (answered.size() > 4096)
                    throw schema_error("checkpoint: answered attempts out of bounds");
                e->secure_answered_.insert(answered.begin(), answered.end());
            }
            if (version >= 14)
            {
                e->managed_body_ = get_json(in);
                e->managed_state_ = get_json(in);
                e->managed_told_ = get_json(in);
                e->managed_told_at_ = get<long long>(in);
                /*
                    The configuration as the wire checked it when it came, and for this member; one the schema of this
                    release refuses is left out, its master giving it again at the next revision or request of the
                    state. A state out of the schema of a report reads as none, so that no report fails on it.
                */
                if (!e->managed_body_.is_null())
                {
                    bool fits = false;
                    try
                    {
                        check_body("managed", e->managed_body_);
                        fits = e->managed_body_["student"].as_string() == e->sign_.key_id();
                    }
                    catch (const schema_error&)
                    {
                    }
                    if (!fits)
                        e->managed_body_ = json();
                }
                for (json* j : {&e->managed_state_, &e->managed_told_})
                    if (!j->is_null() && !managed_report_form(*j))
                        *j = json();
            }
            if (version >= 15)
            {
                const std::string own = store.get_part(get<std::string>(in));
                if (!own.empty())
                    e->own_ = floats_from_bytes(own, e->layout_.size());
                e->own_rev_ = get<unsigned long long>(in);
            }
            e->outbox_.load(in, store);
            end_record(in);
        });
        if (e->have_state_ && e->state_.size() != e->layout_.size())
            throw schema_error("checkpoint: a state of another layout");
        /*
            A member of a session by fragments whose record kept no state of its own, written before it first trained,
            takes the state of the session, as it would at a resynchronization (0.16.0); a record of an earlier
            version holds no session by fragments, and an own state of another layout fails the restore.
        */
        if (e->settings_.fragments_of(e->layout_).count() > 1 && e->have_state_ &&
                e->own_.size() != e->state_.size())
        {
            e->own_ = e->state_;
            ++e->own_rev_;
        }
        else if (e->settings_.fragments_of(e->layout_).count() <= 1)
            e->own_.clear();
        e->saved_ = true;
        e->saved_revision_ = e->outbox_.revision();
        return e;
    }
}
}
