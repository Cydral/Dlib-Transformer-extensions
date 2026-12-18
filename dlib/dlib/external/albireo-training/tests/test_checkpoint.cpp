// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    Checks the checkpoints of the engines, as a service that stops at any moment restores them:
        test_checkpoint
    A master and three students train the small form of Cygnus through a relay in memory, each
    engine checkpointing before anything it decided leaves. The master and the students are taken
    down and restored from their last checkpoint at every phase of the rounds, between two steps and
    in the middle of a flush that the relay cuts after a few sendings: the session reaches its last
    round, every student holds the state of the master to the last bit, and the loss goes down as in
    the session without restarts, the repetitions of the restored engines being read once. Two sessions
    that aggregate the updates of five students securely reach their last round across the restarts of
    their engines, a master started again in the middle of a round rejecting it and a student started
    again leaving it to the others, every student on the state of its master. A master of a session by
    fragments taken down in the evaluations of its rounds leaves the momentum of the other fragments as it
    was, and a session by fragments reaches its last round across restarts. A store that
    fails keeps every sending of the engine back until it writes again, and a checkpoint writes again
    only the large values that changed, after a restore too. A record cut short or altered is refused.
    A student whose membership the relay failed asks for its subscription again once restored, and
    once only; the local policy of the computer makes the privacy of a restored student stricter. The
    store of the workspace keeps the parts of a master sealed, in an area of their own, readable with
    the key of their record alone. A decision of the administrator taken before a stop is applied by the
    runner of the next start, once; twenty decisions waiting leave under one checkpoint, in two requests to
    the relay, and none while the store refuses that checkpoint. Records written in the layouts of earlier
    versions are restored.
*/

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <dlib/dnn.h>

#include "../../albireo/common/platform.h"
#include "../../albireo/host/crypto.h"
#include "../core/checkpoint_store.h"
#include "../core/journal.h"
#include "../core/keys.h"
#include "../core/round.h"
#include "../core/session_runner.h"
#include "../core/workspace.h"
#include "small_student.h"

using namespace dlib;
using namespace albireo;
using namespace albireo::training;
using namespace test_support;

namespace
{
    int failures = 0;

    void check(bool ok, const std::string& what)
    {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
        if (!ok) ++failures;
    }

    // A relay that stops after a number of writes once armed, as a computer that goes down in the middle of
    // its sendings: what it took before stays taken.
    class cut_relay : public relay
    {
    public:
        explicit cut_relay(memory_relay& inner) : inner_(inner) {}

        void arm(int writes) { left_ = writes; }
        void disarm() { left_ = -1; }
        bool tripped() const { return tripped_; }
        void clear_trip() { tripped_ = false; }

        long long deposit(const std::string& session, const std::string& box, const std::string& blob) override
        {
            take();
            return inner_.deposit(session, box, blob);
        }
        std::vector<std::pair<long long, std::string>> collect(const std::string& session, const std::string& box,
            long long after) override
        {
            return inner_.collect(session, box, after);
        }
        void put_chunk(const std::string& session, const std::string& object_id, size_t index,
            const std::string& bytes) override
        {
            take();
            inner_.put_chunk(session, object_id, index, bytes);
        }
        bool get_chunk(const std::string& session, const std::string& object_id, size_t index,
            std::string& bytes) override
        {
            return inner_.get_chunk(session, object_id, index, bytes);
        }
        void drop_object(const std::string& session, const std::string& object_id) override
        {
            take();
            inner_.drop_object(session, object_id);
        }
        void acknowledge(const std::string& session, const std::string& box, long long through) override
        {
            take();
            inner_.acknowledge(session, box, through);
        }

    private:
        void take()
        {
            if (left_ < 0)
                return;
            if (left_ == 0)
            {
                tripped_ = true;
                throw relay_unavailable("the computer went down");
            }
            --left_;
        }

        memory_relay& inner_;
        int left_ = -1;
        bool tripped_ = false;
    };

    // A store that refuses its writes while it is full.
    class failing_store : public memory_checkpoint_store
    {
    public:
        bool full = false;
        void put_part(const std::string& name, const std::string& bytes) override
        {
            if (full) throw std::runtime_error("the disk is full");
            memory_checkpoint_store::put_part(name, bytes);
        }
        void commit(const std::string& record, const std::vector<std::string>& parts) override
        {
            if (full) throw std::runtime_error("the disk is full");
            memory_checkpoint_store::commit(record, parts);
        }
    };

    session_settings test_settings(long long rounds)
    {
        session_settings settings;
        settings.uplink.bits = 8;
        settings.uplink.keep_fraction = 1;
        settings.downlink.bits = 8;
        settings.downlink.keep_fraction = 1;
        settings.inner_steps = 6;
        settings.rounds = rounds;
        settings.round_seconds = 600;
        settings.stop.plateau_rounds = 0;
        settings.stop.rejected_rounds = 0;
        settings.stop.divergence_rounds = 0;
        settings.stop.empty_days = 0;
        settings.stop.quorum_days = 0;
        return settings;
    }

    struct outcome
    {
        bool finished = false;
        bool same_state = true;
        std::vector<round_record> history;
        int restarts = 0;
        int cuts = 0;
        size_t master_refusals = 0;
        std::vector<std::string> end_reasons;
        std::vector<float> state;
        int evaluations_restored = 0;
        // By fragments: each decided round left the momentum of the other fragments as it was before the round.
        bool momentum_kept = true;
        int rounds_compared = 0;
        size_t nonzero_compared = 0;   // the values compared that a momentum held
    };

    /*
        A session of a master and three students, five when it aggregates their updates securely; with restarts,
        each engine goes down at the steps that the schedule picks, between two steps or in the middle of a
        flush. By fragments (0.16.0), with an outer momentum, the master may also go down once in the
        evaluations of each round, and nothing else.
    */
    outcome session(long long rounds, bool restarts, unsigned long seed, bool secure = false, long long fragments = 1,
        bool in_evaluations = false)
    {
        memory_relay inner;
        cut_relay relay(inner);
        const std::string session = new_identifier();
        session_settings settings = test_settings(rounds);
        settings.secure_aggregation = secure;
        settings.min_students = secure ? 3 : settings.min_students;
        settings.fragments = fragments;
        if (fragments > 1)
            settings.consolidation.outer_momentum = 0.5;
        student_privacy privacy;
        privacy.local_data = false;
        const int count = secure ? 5 : 3;

        std::vector<std::unique_ptr<cygnus_student>> models;
        for (int k = 0; k < count; ++k)
            models.emplace_back(new cygnus_student(texts[k % 3], 11 + k));
        std::vector<float> initial;
        cygnus_student seed_model(texts[0], 99);
        seed_model.get_parameters(initial);

        memory_checkpoint_store master_store;
        std::unique_ptr<master_engine> master(new master_engine(relay, session, seed_model.layout(), initial,
            settings));
        master->set_checkpoint_store(&master_store);
        std::vector<memory_checkpoint_store> stores(static_cast<size_t>(count));
        std::vector<std::unique_ptr<student_engine>> students;
        for (int k = 0; k < count; ++k)
        {
            students.emplace_back(new student_engine(relay, session, master->sign_public(), master->agree_public(),
                *models[static_cast<size_t>(k)], settings, privacy, 5 + k));
            students.back()->set_checkpoint_store(&stores[static_cast<size_t>(k)]);
            students.back()->checkpoint(stores[static_cast<size_t>(k)]);
            master->admit(students.back()->sign_public(), students.back()->agree_public());
        }
        // The service checkpoints the master before it creates its session.
        master->checkpoint(master_store);

        outcome out;
        long long now = 1000;
        dlib::rand draw(seed);
        size_t restored_at = 0;
        /*
            By fragments, the momentum once the round under way opened, compared outside its fragment once the next
            one opens, its own decided: a round enters the history as it opens.
        */
        const dlib::parameter_layout layout = seed_model.layout();
        const size_t none = static_cast<size_t>(-1);
        size_t snapped = none;
        std::vector<float> before;
        for (int iteration = 0; iteration < 200000 && !master->finished(); ++iteration)
        {
            if (fragments > 1)
            {
                const std::vector<round_record>& h = master->history();
                if (snapped != none && snapped >= 1 && h.size() == snapped + 1)
                {
                    const std::vector<bool> blocks = settings.fragment_blocks(layout, h[snapped - 1].round);
                    const std::vector<float>& after = master->momentum();
                    for (size_t b = 0; b < blocks.size(); ++b)
                    {
                        const dlib::parameter_block block = layout.blocks()[b];
                        // A momentum not yet drawn is a zero one.
                        for (size_t i = block.offset; !blocks[b] && i < block.offset + block.size; ++i)
                        {
                            const float held = before.empty() ? 0.0f : before[i];
                            out.momentum_kept = out.momentum_kept && (after.empty() ? 0.0f : after[i]) == held;
                            out.nonzero_compared += held != 0.0f ? 1 : 0;
                        }
                    }
                    ++out.rounds_compared;
                }
                if (snapped == none || h.size() != snapped)
                {
                    snapped = h.size();
                    before = master->momentum();
                }
            }
            // The master goes down once in the evaluations of each round, from the checkpoint it wrote then.
            if (in_evaluations && master->evaluating() && master->history().size() + 1 != restored_at)
            {
                restored_at = master->history().size() + 1;
                master = master_engine::restore(relay, master_store);
                master->set_checkpoint_store(&master_store);
                ++out.evaluations_restored;
            }
            // Which engine goes down at this step, and whether in the middle of its sendings.
            const int victim = restarts && draw.get_random_32bit_number() % (secure ? 9 : 3) == 0 ?
                static_cast<int>(draw.get_random_32bit_number() % static_cast<unsigned>(count + 1)) : -1;
            const bool cut = victim >= 0 && draw.get_random_32bit_number() % 3 != 0;
            bool moved = false;
            for (int e = 0; e <= count; ++e)
            {
                if (e == victim && cut)
                    relay.arm(static_cast<int>(draw.get_random_32bit_number() % 4));
                try
                {
                    moved = (e == 0 ? master->step(now) : students[static_cast<size_t>(e - 1)]->step(now)) || moved;
                }
                catch (const relay_unavailable&)
                {
                    // The computer went down before the end of the step.
                }
                relay.disarm();
                if (relay.tripped())
                {
                    relay.clear_trip();
                    ++out.cuts;
                }
                if (e == victim)
                {
                    ++out.restarts;
                    if (e == 0)
                    {
                        master = master_engine::restore(relay, master_store);
                        master->set_checkpoint_store(&master_store);
                    }
                    else
                    {
                        const size_t k = static_cast<size_t>(e - 1);
                        // The worker started anew holds a fresh model, whose parameters the engine sets.
                        models[k].reset(new cygnus_student(texts[k % 3], 31 + iteration));
                        students[k] = student_engine::restore(relay, *models[k], stores[k]);
                        students[k]->set_checkpoint_store(&stores[k]);
                    }
                }
            }
            if (!moved)
                now += 60;
        }
        out.finished = master->finished();
        out.history = master->history();
        out.master_refusals = master->refusals().size();
        out.state = master->state();
        for (auto& s : students)
        {
            // The students read the last decision and the close before they stop.
            for (int k = 0; k < 20 && !s->stopped(); ++k)
                s->step(now += 60);
            out.same_state = out.same_state && s->state() == master->state();
            out.end_reasons.push_back(s->end_reason());
        }
        if (std::getenv("TEST_CHECKPOINT_VERBOSE"))
            for (const std::string& why : master->refusals())
                std::printf("     master refused: %s\n", why.c_str());
        return out;
    }

    double last_validated(const std::vector<round_record>& history)
    {
        for (auto it = history.rbegin(); it != history.rend(); ++it)
            if (std::isfinite(it->validated))
                return it->validated;
        return NAN;
    }

    double first_loss(const std::vector<round_record>& history)
    {
        for (const round_record& r : history)
            if (std::isfinite(r.loss))
                return r.loss;
        return NAN;
    }

    void restarts()
    {
        const outcome calm = session(8, false, 1);
        check(calm.finished && calm.same_state && calm.history.size() == 8,
            "the session without restarts reaches its last round, the students on the state of the master");
        int restarted = 0, cut = 0;
        bool finished = true, same = true, closed = true, lower = true, taken = true;
        std::string losses;
        for (unsigned long seed : {7ul, 8ul, 9ul, 10ul})
        {
            const outcome rough = session(8, true, seed);
            restarted += rough.restarts;
            cut += rough.cuts;
            finished = finished && rough.finished && rough.history.size() == 8;
            same = same && rough.same_state;
            for (const std::string& r : rough.end_reasons)
                closed = closed && r == "objective_reached";
            const double before = first_loss(rough.history), after = last_validated(rough.history);
            lower = lower && std::isfinite(before) && std::isfinite(after) && after < before;
            losses += " " + std::to_string(before) + " to " + std::to_string(after) + ";";
            size_t accepted = 0;
            for (const round_record& r : rough.history)
                accepted += r.accepted ? 1 : 0;
            taken = taken && accepted >= 6;
        }
        check(restarted >= 30 && cut >= 8, "the engines of four sessions went down " + std::to_string(restarted) +
            " times, " + std::to_string(cut) + " of them in the middle of their sendings");
        check(finished, "each session with restarts reaches its last round");
        check(same, "every student restored holds the state of the master to the last bit");
        check(closed, "every student ends with the close of its session");
        check(lower, "the loss goes down across the restarts:" + losses);
        check(taken, "the rounds take their steps across the restarts, six of eight at least");

        // A session that aggregates the updates of five students securely: a master started again in the
        // middle of a round rejects it, a student started again leaves it to the others, and the session goes
        // on to its last round, every student on the state of its master.
        int secure_restarts = 0;
        bool secure_finished = true, secure_same = true;
        size_t secure_accepted = 0;
        for (unsigned long seed : {21ul, 22ul})
        {
            const outcome rough = session(8, true, seed, true);
            secure_restarts += rough.restarts;
            secure_finished = secure_finished && rough.finished && rough.history.size() == 8;
            secure_same = secure_same && rough.same_state;
            for (const round_record& r : rough.history)
                secure_accepted += r.accepted ? 1 : 0;
        }
        check(secure_restarts >= 10 && secure_finished && secure_same && secure_accepted >= 4, "two sessions of "
            "secure aggregation reach their last round across " + std::to_string(secure_restarts) + " restarts of "
            "their engines, " + std::to_string(secure_accepted) + " rounds of sixteen accepted, every student on "
            "the state of its master");

        /*
            A session by fragments with an outer momentum (0.16.0): a master taken down in the evaluations of each
            round consolidates the fragment of the round alone again, so that the decision leaves the momentum of
            every other fragment as it was; with restarts of every engine, the session goes on to its last round,
            every student on the state of its master.
        */
        const outcome taken_down = session(6, false, 31, false, 3, true);
        if (std::getenv("TEST_CHECKPOINT_VERBOSE"))
            std::printf("     by fragments: finished %d restored %d compared %d momentum kept %d same %d\n",
                taken_down.finished ? 1 : 0, taken_down.evaluations_restored, taken_down.rounds_compared,
                taken_down.momentum_kept ? 1 : 0, taken_down.same_state ? 1 : 0);
        check(taken_down.finished && taken_down.evaluations_restored >= 4 && taken_down.rounds_compared >= 4 &&
            taken_down.momentum_kept && taken_down.nonzero_compared > 0 && taken_down.same_state, "a master by "
            "fragments taken down in the evaluations of " + std::to_string(taken_down.evaluations_restored) +
            " rounds leaves the momentum of every other fragment as it was before each round (" +
            std::to_string(taken_down.nonzero_compared) + " values of a momentum compared), every student on its "
            "state");
        const outcome fragments_rough = session(8, true, 33, false, 3);
        check(fragments_rough.finished && fragments_rough.same_state && fragments_rough.restarts >= 5 &&
            fragments_rough.momentum_kept,
            "a session by fragments reaches its last round across " + std::to_string(fragments_rough.restarts) +
            " restarts of its engines, every student on the state of its master");
    }

    void failing_store_holds_back()
    {
        memory_relay relay;
        const std::string session = new_identifier();
        const session_settings settings = test_settings(4);
        std::vector<float> initial;
        cygnus_student seed_model(texts[0], 99);
        seed_model.get_parameters(initial);
        failing_store store;
        master_engine master(relay, session, seed_model.layout(), initial, settings);
        master.set_checkpoint_store(&store);
        cygnus_student model(texts[1], 12);
        student_privacy privacy;
        privacy.local_data = false;
        student_engine student(relay, session, master.sign_public(), master.agree_public(), model, settings, privacy,
            3);
        master.admit(student.sign_public(), student.agree_public());
        store.full = true;
        bool refused = false;
        try { master.step(1000); }
        catch (const std::runtime_error&) { refused = true; }
        check(refused && relay.collect(session, "all", 0).empty() &&
              relay.collect(session, "s." + student.key_id(), 0).empty(),
            "a store that fails keeps every sending of the master back");
        store.full = false;
        master.step(1060);
        check(!relay.collect(session, "s." + student.key_id(), 0).empty() && store.commits() >= 1,
            "once the store writes again, the sendings leave after their checkpoint");
    }

    void parts_written_once()
    {
        memory_relay relay;
        const std::string session = new_identifier();
        const session_settings settings = test_settings(4);
        std::vector<float> initial;
        cygnus_student seed_model(texts[0], 99);
        seed_model.get_parameters(initial);
        memory_checkpoint_store store;
        master_engine master(relay, session, seed_model.layout(), initial, settings);
        master.checkpoint(store);
        const long long first = store.take_written();
        master.checkpoint(store);
        const long long second = store.take_written();
        check(first >= static_cast<long long>(initial.size() * sizeof(float)) && second == 0,
            "a checkpoint writes again only the large values that changed (" + std::to_string(first) + " then " +
            std::to_string(second) + " bytes)");
        std::unique_ptr<master_engine> back = master_engine::restore(relay, store);
        check(back->state() == master.state() && back->key_id() == master.key_id() &&
              back->sign_public() == master.sign_public() && back->agree_public() == master.agree_public(),
            "the restored master holds the state and the keys of the master");
        back->checkpoint(store);
        check(store.take_written() == 0, "the restored master names its parts as before and writes none again");

        // A record cut short, or altered, is refused.
        std::string record;
        store.load(record);
        memory_checkpoint_store cut;
        cut.put_part("x", "y");
        cut.commit(record.substr(0, record.size() / 2), std::vector<std::string>());
        bool refused = false;
        try { master_engine::restore(relay, cut); }
        catch (const schema_error&) { refused = true; }
        memory_checkpoint_store empty;
        bool nothing = false;
        try { master_engine::restore(relay, empty); }
        catch (const schema_error&) { nothing = true; }
        check(refused && nothing, "a record cut short, or a store without checkpoint, restores no engine");
    }

    // A relay whose first memberships fail without an answer.
    class flaky_join_relay : public memory_relay
    {
    public:
        int failures = 1;
        void join(const std::string& session, const std::string& key_id) override
        {
            if (failures > 0)
            {
                --failures;
                throw relay_unavailable("no answer");
            }
            memory_relay::join(session, key_id);
        }
    };

    void subscription_after_restore()
    {
        flaky_join_relay relay;
        const std::string session = new_identifier();
        const session_settings settings = test_settings(4);
        std::vector<float> initial;
        cygnus_student seed_model(texts[0], 99);
        seed_model.get_parameters(initial);
        master_engine master(relay, session, seed_model.layout(), initial, settings);
        subscription_rules rules;
        rules.automatic = false;
        master.set_subscription_rules(rules);
        cygnus_student model(texts[1], 12);
        student_privacy privacy;
        privacy.local_data = false;
        memory_checkpoint_store store;
        {
            // The keys reach the store, then the membership fails: the service stops there.
            student_engine student(relay, session, master.sign_public(), master.agree_public(), model, settings,
                privacy, 3);
            student.set_checkpoint_store(&store);
            student.checkpoint(store);
            bool failed = false;
            try { student.subscribe(subscription_offer()); }
            catch (const unavailable&) { failed = true; }
            check(failed && !student.subscribed(), "a membership the relay fails leaves the student unsubscribed");
        }
        std::unique_ptr<student_engine> back = student_engine::restore(relay, model, store);
        back->set_checkpoint_store(&store);
        check(!back->subscribed(), "the student restored knows that its subscription did not leave");
        back->subscribe(subscription_offer());
        master.step(1000);
        check(back->subscribed() && master.pending().size() == 1 && master.pending()[0].key_id == back->key_id(),
            "the subscription asked again reaches the master");
        std::unique_ptr<student_engine> again = student_engine::restore(relay, model, store);
        check(again->subscribed(), "a student restored once its subscription left does not ask again");
        privacy_rules floor;
        floor.noise_multiplier = 1.5;
        floor.max_epsilon = 4;
        floor.delta = 1e-7;
        again->restrict_privacy(floor);
        privacy_rules looser;
        looser.noise_multiplier = 0.5;
        looser.max_epsilon = 8;
        looser.delta = 1e-5;
        again->restrict_privacy(looser);
        check(again->privacy().noise_multiplier == 1.5 && again->privacy().max_epsilon == 4 &&
              again->privacy().delta == 1e-7 && again->privacy().vote_epsilon > 0,
            "the local policy makes the privacy of a restored student stricter, never looser");
    }

    void sealed_parts()
    {
        const std::string root = "checkpoint-store-" + to_hex(random_bytes(4));
        const std::string install = to_hex(random_bytes(16));
        albireo::make_dirs(root);
        {
            workspace::create(albireo::join_path(root, "workspace"), install);
            journal j(albireo::join_path(root, "training.db"));
            workspace ws(albireo::join_path(root, "workspace"), install, j, 1LL << 30);
            const auto seal = [](const std::string& plain) { return "sealed:" + plain; };
            const auto open = [](const std::string& sealed) {
                if (sealed.compare(0, 7, "sealed:") != 0)
                    throw std::runtime_error("not sealed here");
                return sealed.substr(7);
            };
            const std::string session = new_identifier();
            const std::string area = master_area(session);
            check(area.size() == 32 && area != session &&
                  area.find_first_not_of("0123456789abcdef") == std::string::npos,
                "the master keeps its parts in an area of its own, derived from its session");
            memory_relay relay;
            std::vector<float> initial;
            cygnus_student seed_model(texts[0], 99);
            seed_model.get_parameters(initial);
            master_engine master(relay, session, seed_model.layout(), initial, test_settings(4));
            const std::string record_path = albireo::join_path(root, "master.checkpoint");
            workspace_checkpoint_store store(ws, j, area, record_path, seal, open);
            master.checkpoint(store);
            const std::vector<file_entry> files = j.files(area);
            bool sealed = !files.empty() && j.files(session).empty();
            std::string name;
            for (const file_entry& f : files)
            {
                std::string raw;
                albireo::read_file(albireo::join_path(albireo::join_path(root, "workspace"), f.path), raw, 1LL << 30);
                name = f.path.substr(f.path.find("checkpoint-") + 11);
                const std::string plain = store.get_part(name);
                // Neither the part nor any 64 bytes of it appear on the disk.
                sealed = sealed && raw != plain &&
                    (plain.size() < 64 || raw.find(plain.substr(0, 64)) == std::string::npos);
            }
            check(sealed, "the parts of a checkpoint reach the disk sealed (" + std::to_string(files.size()) +
                " parts)");
            workspace_checkpoint_store other(ws, j, area, albireo::join_path(root, "other.checkpoint"), seal, open);
            bool refused = false;
            try { other.get_part(name); }
            catch (const schema_error&) { refused = true; }
            check(refused, "a part opens with the key of its record alone");
            workspace_checkpoint_store again(ws, j, area, record_path, seal, open);
            std::unique_ptr<master_engine> back = master_engine::restore(relay, again);
            check(back->state() == master.state(), "the master restored from the workspace holds its state");
            again.erase();
            check(j.files(area).empty() && !albireo::file_exists(record_path),
                "the erasure removes the record and every part");
        }
        albireo::remove_tree(root);
    }

    void orders_survive_a_stop()
    {
        memory_relay relay;
        const std::string session = new_identifier();
        const session_settings settings = test_settings(4);
        std::vector<float> initial;
        cygnus_student seed_model(texts[0], 99);
        seed_model.get_parameters(initial);
        std::unique_ptr<master_engine> master(new master_engine(relay, session, seed_model.layout(), initial,
            settings));
        subscription_rules rules;
        rules.automatic = false;
        master->set_subscription_rules(rules);
        memory_checkpoint_store store;
        master->set_checkpoint_store(&store);
        cygnus_student model(texts[1], 12);
        student_privacy privacy;
        privacy.local_data = false;
        student_engine student(relay, session, master->sign_public(), master->agree_public(), model, settings,
            privacy, 3);
        student.subscribe(subscription_offer());
        master->step(1000);
        master->checkpoint(store);
        const std::string orders = "checkpoint-orders-" + to_hex(random_bytes(4)) + ".json";
        // The file of the decisions goes on every way out of the test.
        struct removed_at_end
        {
            std::string path;
            ~removed_at_end() { albireo::remove_file(path); }
        } cleanup{orders};
        master_session ms;
        ms.orders_path = orders;
        ms.poll_seconds = 1;
        ms.retry_seconds = 1;
        const auto clock = [] {
            return static_cast<long long>(std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count());
        };
        bool waiting = false;
        {
            // The decision is taken, and the service stops before the runner applied it.
            master_runner first(std::move(master), store, ms, clock);
            first.accept(student.key_id());
            waiting = albireo::file_exists(orders) && first.snapshot().orders == 1;
        }
        std::unique_ptr<master_engine> restored = master_engine::restore(relay, store);
        const bool still_pending = restored->pending().size() == 1;
        master_runner second(std::move(restored), store, ms, clock);
        check(waiting && still_pending && second.snapshot().orders == 1,
            "a decision taken before a stop waits for the runner of the next start, the request still pending");
        second.start();
        for (int k = 0; k < 300 && (second.snapshot().orders > 0 || second.snapshot().members == 0); ++k)
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        const master_runner::status st = second.snapshot();
        second.stop();
        check(st.orders == 0 && st.members == 1 && st.pending.empty() && !albireo::file_exists(orders),
            "the runner of the next start applies it once, and it leaves the file");
    }

    /*
        The decisions waiting are taken together (0.10.0): twenty exclusions queued before a start leave under one
        checkpoint, their messages in one request and the removals of their keys in another; while the store
        refuses the checkpoint of the batch, every decision stays in the queue and nothing leaves.
    */
    void orders_in_one_batch()
    {
        struct batch_relay : public memory_relay
        {
            std::mutex m;
            std::set<std::string> watched;
            int alone = 0, keys_alone = 0;
            std::vector<size_t> batches, removals;
            long long deposit(const std::string& s, const std::string& box, const std::string& blob) override
            {
                {
                    std::lock_guard<std::mutex> lock(m);
                    if (watched.count(box))
                        ++alone;
                }
                return memory_relay::deposit(s, box, blob);
            }
            void deposit_many(const std::string& s, const std::vector<std::pair<std::string, std::string>>& r)
                override
            {
                size_t to_watched = 0;
                {
                    std::lock_guard<std::mutex> lock(m);
                    for (const auto& x : r)
                        to_watched += watched.count(x.first);
                    if (to_watched > 0)
                        batches.push_back(to_watched);
                }
                for (const auto& x : r)
                    memory_relay::deposit(s, x.first, x.second);
            }
            void leave(const std::string&, const std::string&) override
            {
                std::lock_guard<std::mutex> lock(m);
                ++keys_alone;
            }
            void leave_many(const std::string&, const std::vector<std::string>& keys) override
            {
                std::lock_guard<std::mutex> lock(m);
                removals.push_back(keys.size());
            }
        } relay;
        // A store whose record the disk refuses while fail is set.
        struct refusing_store : public checkpoint_store
        {
            memory_checkpoint_store& inner;
            std::atomic<bool> fail{false};
            std::atomic<int> refused{0};
            explicit refusing_store(memory_checkpoint_store& s) : inner(s) {}
            bool has_part(const std::string& name) override { return inner.has_part(name); }
            void put_part(const std::string& name, const std::string& bytes) override { inner.put_part(name, bytes); }
            std::string get_part(const std::string& name) override { return inner.get_part(name); }
            void commit(const std::string& record, const std::vector<std::string>& parts) override
            {
                if (fail)
                {
                    ++refused;
                    throw std::runtime_error("the disk refuses the record");
                }
                inner.commit(record, parts);
            }
            bool load(std::string& record) override { return inner.load(record); }
        };
        const std::string session = new_identifier();
        const session_settings settings = test_settings(4);
        std::vector<float> initial;
        cygnus_student seed_model(texts[0], 99);
        seed_model.get_parameters(initial);
        std::unique_ptr<master_engine> master(new master_engine(relay, session, seed_model.layout(), initial,
            settings));
        memory_checkpoint_store memory;
        refusing_store store(memory);
        master->set_checkpoint_store(&store);
        // Twenty-one members, the session paused so that no round opens while the test runs.
        std::vector<std::string> ids;
        for (int k = 0; k < 21; ++k)
        {
            const key_pair sign = key_pair::generate(), agree = key_pair::generate();
            master->admit(sign.public_der(), agree.public_der());
            ids.push_back(sign.key_id());
        }
        master->pause();
        master->step(1000);
        const bool joined = master->members() == 21;
        {
            std::lock_guard<std::mutex> lock(relay.m);
            for (int k = 0; k < 20; ++k)
                relay.watched.insert("s." + ids[k]);
        }
        const std::string orders = "checkpoint-batch-" + to_hex(random_bytes(4)) + ".json";
        struct removed_at_end
        {
            std::string path;
            ~removed_at_end() { albireo::remove_file(path); }
        } cleanup{orders};
        master_session ms;
        ms.orders_path = orders;
        ms.poll_seconds = 1;
        ms.retry_seconds = 0.1;
        ms.retry_ceiling_seconds = 0.4;
        // The time of the session goes on from its first step: no member falls silent while the test runs.
        const auto origin = std::chrono::steady_clock::now();
        const auto clock = [origin] {
            return 1000 + static_cast<long long>(std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::steady_clock::now() - origin).count());
        };
        master_runner runner(std::move(master), store, ms, clock);
        for (int k = 0; k < 20; ++k)
            runner.exclude(ids[k]);
        const bool queued = runner.snapshot().orders == 20;
        store.fail = true;
        runner.start();
        for (int k = 0; k < 200 && store.refused < 3; ++k)
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        const master_runner::status held = runner.snapshot();
        bool nothing = false;
        {
            std::lock_guard<std::mutex> lock(relay.m);
            nothing = relay.alone == 0 && relay.keys_alone == 0 && relay.batches.empty() && relay.removals.empty();
        }
        check(joined && queued && store.refused >= 3 && held.orders == 20 && albireo::file_exists(orders) &&
            nothing && !held.last_error.empty(),
            "while the store refuses the checkpoint of a batch of decisions, each stays in the queue and nothing "
            "leaves");
        const unsigned long before = memory.commits();
        store.fail = false;
        for (int k = 0; k < 300 && (runner.snapshot().orders > 0 || runner.snapshot().members != 1); ++k)
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        // The step that follows the checkpoint sends what the batch decided.
        for (int k = 0; k < 100; ++k)
        {
            {
                std::lock_guard<std::mutex> lock(relay.m);
                if (!relay.removals.empty())
                    break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        const master_runner::status st = runner.snapshot();
        runner.stop();
        const unsigned long commits = memory.commits() - before;
        check(st.orders == 0 && st.members == 1 && !albireo::file_exists(orders) && commits >= 1 && commits <= 2,
            "twenty exclusions queued before a start leave under " + std::to_string(commits) + " checkpoint(s)");
        std::lock_guard<std::mutex> lock(relay.m);
        check(relay.batches == std::vector<size_t>{20} && relay.removals == std::vector<size_t>{20} &&
            relay.alone == 0 && relay.keys_alone == 0,
            "their messages leave in one request and the removals of their keys in another");
    }

    /*
        The records of earlier versions: a master and a student checkpointed in the layouts of versions 10 to 14
        are restored by this code, the master with the contributions of its members from version 11 on.
    */
    void earlier_records()
    {
        memory_relay relay;
        const std::string session = new_identifier();
        const session_settings settings = test_settings(4);
        student_privacy privacy;
        privacy.local_data = false;
        std::vector<float> initial;
        cygnus_student seed_model(texts[0], 99);
        seed_model.get_parameters(initial);
        master_engine master(relay, session, seed_model.layout(), initial, settings);
        std::vector<std::unique_ptr<cygnus_student>> models;
        std::vector<std::unique_ptr<student_engine>> students;
        for (int k = 0; k < 3; ++k)
        {
            models.emplace_back(new cygnus_student(texts[k], static_cast<unsigned long>(11 + k)));
            students.emplace_back(new student_engine(relay, session, master.sign_public(), master.agree_public(),
                *models.back(), settings, privacy, static_cast<unsigned long>(5 + k)));
            master.admit(students.back()->sign_public(), students.back()->agree_public());
        }
        // Two rounds decided, the third under way.
        long long now = 1000;
        for (int iteration = 0; iteration < 200000 && master.history().size() < 3; ++iteration)
        {
            bool moved = master.step(now);
            for (auto& st : students)
                moved = st->step(now) || moved;
            if (!moved)
                now += 60;
        }
        // The layout of the version goes back to the current one on every way out of the test.
        struct current_layout_at_end
        {
            ~current_layout_at_end() { write_checkpoints_as(0); }
        } reset;
        const std::vector<master_engine::member_state> scored = master.pool();
        bool restored = true, contributions = true;
        for (int version : {10, 11, 12, 13, 14})
        {
            write_checkpoints_as(version);
            memory_checkpoint_store master_store, student_store;
            master.checkpoint(master_store);
            students[0]->checkpoint(student_store);
            write_checkpoints_as(0);
            std::unique_ptr<master_engine> back = master_engine::restore(relay, master_store);
            cygnus_student model(texts[0], 77);
            std::unique_ptr<student_engine> student = student_engine::restore(relay, model, student_store);
            const std::vector<master_engine::member_state> read = back->pool();
            restored = restored && read.size() == scored.size() && back->state() == master.state() &&
                student->state() == students[0]->state() && student->round() == students[0]->round();
            for (size_t k = 0; k < read.size() && k < scored.size(); ++k)
                contributions = contributions && (version >= 11 ? read[k].drawn == scored[k].drawn &&
                    read[k].taken == scored[k].taken : read[k].drawn == 0 && read[k].taken == 0);
        }
        bool drawn = !scored.empty();
        for (const master_engine::member_state& m : scored)
            drawn = drawn && m.drawn >= 2;
        bool refused = false;
        try { write_checkpoints_as(9); }
        catch (const std::invalid_argument&) { refused = true; }
        check(restored && contributions && drawn && refused, "records written in the layouts of versions 10 to 14 are "
            "restored, the contributions of the members read from version 11 on");
    }
}

int main()
{
    try
    {
        parts_written_once();
        failing_store_holds_back();
        subscription_after_restore();
        sealed_parts();
        orders_survive_a_stop();
        orders_in_one_batch();
        earlier_records();
        restarts();
    }
    catch (const std::exception& e)
    {
        std::printf("FAIL unexpected exception: %s\n", e.what());
        ++failures;
    }
    std::printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
