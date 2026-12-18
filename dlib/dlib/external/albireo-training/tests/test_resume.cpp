// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    Checks that the operations of the engines survive the failures of the relay and the changes of
    their cohort:
        test_resume
    On a trainable of 64 parameters, a relay fails once at a chosen sending or reading: the reading
    of the curvature of an update, the deposit of an update, the message that gives the content key
    of a new epoch to the members that stay, the acceptance of a member that joins. Each time every
    update still arrives, no student trains a round twice and every member ends with the state of
    the master. Members admitted after a change of epoch open their state; a key the master
    excluded is not taken again when its request is replayed; departures cost the master their
    exclusions and one batch of keys whatever the size of the cohort; a student out of budget leaves
    and no round waits for it; and the relay keeps the directions of the last rounds only.
    Under saturation: a round draws as many members as the relay has room for, or max_cohort, and the
    others wait for its end; an update refused for lack of room waits for the pause of the relay and
    goes before the deadline once room comes back, or returns to the residual at the deadline without
    any abandonment; a member keeps one report waiting at most; the messages read leave the relay; a
    member that missed rounds whose messages left it leaves; the pauses of the runners grow with the
    failures, drawn at random, never below the pause the relay gave.
*/

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "../../albireo/host/crypto.h"
#include "../core/keys.h"
#include "../core/pacing.h"
#include "../core/round.h"

using namespace albireo;
using namespace albireo::training;

namespace
{
    int failures = 0;

    std::vector<float> initial_state()
    {
        return std::vector<float>(64, 0.0f);
    }

    void check(bool ok, const std::string& what)
    {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
        if (!ok) ++failures;
    }

    class toy : public trainable
    {
    public:
        // blocks: the 64 values in that many blocks of equal sizes, a divisor of 8.
        explicit toy(unsigned long seed, long blocks = 1) : p_(64, 0.0f), r_(seed), blocks_(blocks) {}
        dlib::parameter_layout layout() override
        {
            dlib::parameter_layout l;
            for (long b = 0; b < blocks_; ++b)
                l.add_block(8 / blocks_, 8);
            return l;
        }
        void get_parameters(std::vector<float>& out) override { out = p_; }
        void set_parameters(const std::vector<float>& in) override { p_ = in; }
        double train_step(std::vector<float>* squares) override
        {
            ++steps;
            for (size_t i = 0; i < p_.size(); ++i)
            {
                const float g = (p_[i] - 1.0f) + 0.05f * static_cast<float>(r_.get_random_gaussian());
                p_[i] -= 0.2f * g;
                if (squares) (*squares)[i] += g * g;
            }
            return evaluation_loss();
        }
        double evaluation_loss() override
        {
            double s = 0;
            for (float x : p_) s += (x - 1) * (x - 1);
            return s;
        }
        double tokens_per_step() override { return 1; }
        size_t steps = 0;

    private:
        std::vector<float> p_;
        dlib::rand r_;
        long blocks_ = 1;
    };

    // A failure that a later attempt would meet again, as a worker without memory gives it.
    class failed_for_good : public unavailable
    {
    public:
        explicit failed_for_good(const std::string& what) : unavailable(what) {}
        bool transient() const override { return false; }
    };

    // A refusal of the relay for lack of room.
    class relay_full : public relay_unavailable
    {
    public:
        relay_full() : relay_unavailable("the relay holds its quota") {}
        bool transient() const override { return false; }
        bool full() const override { return true; }
    };

    // A trainable whose every training fails for good.
    class broken : public toy
    {
    public:
        explicit broken(unsigned long seed) : toy(seed) {}
        double train_steps(long long, long long, std::vector<float>*) override
        {
            throw failed_for_good("the worker failed: std::bad_alloc");
        }
    };

    // A relay in memory that fails once where the test says, and counts the deposits.
    class failing_relay : public memory_relay
    {
    public:
        // Called with the operation ("deposit", "chunk", "get", "drop", "join", "leave") and its box or
        // object; true makes this call fail as a relay that does not answer.
        std::function<bool(const std::string&, const std::string&)> fail;
        bool full = false;   // the failures are refusals for lack of room
        int fired = 0;
        long long deposits = 0, to_master = 0, to_all = 0, batches = 0, batched = 0;

        long long deposit(const std::string& s, const std::string& box, const std::string& blob) override
        {
            maybe("deposit", box);
            ++deposits;
            to_master += box == "master" ? 1 : 0;
            to_all += box == "all" ? 1 : 0;
            return memory_relay::deposit(s, box, blob);
        }
        void put_chunk(const std::string& s, const std::string& o, size_t i, const std::string& b) override
        {
            maybe("chunk", o);
            memory_relay::put_chunk(s, o, i, b);
        }
        // One request of the relay of the website, whatever the number of its messages.
        void deposit_many(const std::string& s, const std::vector<std::pair<std::string, std::string>>& r) override
        {
            maybe("batch", std::string());
            ++batches;
            batched += static_cast<long long>(r.size());
            for (const auto& m : r)
                memory_relay::deposit(s, m.first, m.second);
        }
        bool get_chunk(const std::string& s, const std::string& o, size_t i, std::string& b) override
        {
            maybe("get", o);
            return memory_relay::get_chunk(s, o, i, b);
        }
        void drop_object(const std::string& s, const std::string& o) override
        {
            maybe("drop", o);
            memory_relay::drop_object(s, o);
        }

    private:
        void maybe(const std::string& op, const std::string& name)
        {
            if (fail && fail(op, name))
            {
                ++fired;
                if (full)
                    throw relay_full();
                throw relay_unavailable("the relay does not answer");
            }
        }
    };

    session_settings base_settings()
    {
        session_settings s;
        s.uplink.bits = 8;
        s.uplink.keep_fraction = 1;
        s.downlink.bits = 8;
        s.downlink.keep_fraction = 1;
        s.inner_steps = 2;
        s.rounds = 6;
        s.min_students = 1;
        s.round_seconds = 600;
        // The tests of the other operations run their rounds to the end: ending_conditions() checks the
        // conditions that end a session sooner.
        s.stop.plateau_rounds = 0;
        s.stop.rejected_rounds = 0;
        s.stop.divergence_rounds = 0;
        s.stop.empty_days = 0;
        s.stop.quorum_days = 0;
        return s;
    }

    dlib::parameter_layout layout_of(long blocks = 1)
    {
        return toy(0, blocks).layout();
    }

    struct cohort
    {
        std::vector<std::unique_ptr<toy>> models;
        std::vector<std::unique_ptr<student_engine>> students;
        long blocks = 1;    // the blocks of the models of the members

        student_engine* add(relay& r, const std::string& session, master_engine& m, const session_settings& s,
            const student_privacy& p, unsigned long seed)
        {
            models.emplace_back(new toy(seed, blocks));
            students.emplace_back(new student_engine(r, session, m.sign_public(), m.agree_public(), *models.back(), s,
                p, seed));
            return students.back().get();
        }
    };

    // Steps the master and the students as the service does, a failure of the relay waiting for the
    // next pass; between() runs after each pass.
    void drive(master_engine& master, cohort& c, long long& now, int passes, const std::function<void()>& between)
    {
        for (int i = 0; i < passes && !master.finished(); ++i)
        {
            bool moved = false;
            try { moved = master.step(now) || moved; }
            catch (const unavailable&) { moved = true; }
            for (auto& s : c.students)
            {
                try { moved = s->step(now) || moved; }
                catch (const unavailable&) { moved = true; }
            }
            between();
            if (!moved)
                now += 60;
        }
        // What remains to send leaves once the relay answers.
        for (int i = 0; i < 100 && master.queued() > 0; ++i)
        {
            try { master.step(now); }
            catch (const unavailable&) {}
        }
    }

    bool all_with_master(const cohort& c, const master_engine& master, size_t from = 0)
    {
        for (size_t k = from; k < c.students.size(); ++k)
            if (!c.students[k]->stopped() || c.students[k]->state() != master.state())
                return false;
        return true;
    }

    size_t updates_from(const master_engine& master, long long round)
    {
        size_t n = 0;
        for (const round_record& r : master.history())
            if (r.round >= round)
                n += r.updates;
        return n;
    }

    void curvature_read()
    {
        // Once the first update is deposited, the second object read, its curvature, fails once.
        failing_relay relay;
        const std::string session = new_identifier();
        session_settings s = base_settings();
        s.rounds = 2;
        master_engine master(relay, session, layout_of(), initial_state(), s);
        student_privacy p;
        p.local_data = false;
        cohort c;
        for (int k = 0; k < 3; ++k)
        {
            student_engine* st = c.add(relay, session, master, s, p, 10 + k);
            master.admit(st->sign_public(), st->agree_public());
        }
        std::string first;
        int distinct = 0;
        relay.fail = [&](const std::string& op, const std::string& name) {
            if (op != "get" || relay.fired || relay.to_master == 0)
                return false;
            if (name != first)
            {
                first = name;
                ++distinct;
            }
            return distinct == 2;
        };
        long long now = 1000;
        drive(master, c, now, 20000, [] {});
        check(relay.fired == 1 && master.finished() && master.history()[0].updates == 3 && master.refusals().empty() &&
              all_with_master(c, master), "a failure while the master reads a curvature loses no update");
    }

    void update_deposit()
    {
        // The first update a student deposits fails once: it is sent again, not trained again.
        failing_relay relay;
        const std::string session = new_identifier();
        session_settings s = base_settings();
        s.rounds = 3;
        master_engine master(relay, session, layout_of(), initial_state(), s);
        student_privacy p;
        p.local_data = false;
        cohort c;
        student_engine* st = c.add(relay, session, master, s, p, 21);
        master.admit(st->sign_public(), st->agree_public());
        relay.fail = [&](const std::string& op, const std::string& box) {
            return op == "deposit" && box == "master" && relay.fired == 0;
        };
        long long now = 1000;
        drive(master, c, now, 20000, [] {});
        check(relay.fired == 1 && master.finished() && updates_from(master, 0) == 3 &&
              c.models[0]->steps == 3 * static_cast<size_t>(s.inner_steps) && all_with_master(c, master),
            "a failed deposit of an update sends it again without training the round twice");
    }

    void epoch_message()
    {
        // A member leaves, and the message that gives the key of the new epoch to the others fails once.
        failing_relay relay;
        const std::string session = new_identifier();
        session_settings s = base_settings();
        master_engine master(relay, session, layout_of(), initial_state(), s);
        student_privacy p;
        p.local_data = false;
        cohort c;
        for (int k = 0; k < 3; ++k)
        {
            student_engine* st = c.add(relay, session, master, s, p, 30 + k);
            master.admit(st->sign_public(), st->agree_public());
        }
        bool armed = false, left = false;
        relay.fail = [&](const std::string& op, const std::string& box) {
            if (armed && op == "deposit" && box == "all")
            {
                armed = false;
                return true;
            }
            return false;
        };
        long long now = 1000;
        drive(master, c, now, 40000, [&] {
            if (!left && master.history().size() >= 2)
            {
                armed = true;
                c.students[0]->unsubscribe("student_left");
                left = true;
            }
        });
        bool kept = true;
        for (const round_record& r : master.history())
            if (r.round >= 2)
                kept = kept && r.updates == 2;
        check(relay.fired == 1 && master.finished() && master.members() == 2 && kept && all_with_master(c, master, 1),
            "a failure of the message of a new epoch cuts no member off the session");
    }

    void acceptance()
    {
        // Three members join at once and the first acceptance deposited fails once, alone or in its batch.
        failing_relay relay;
        const std::string session = new_identifier();
        session_settings s = base_settings();
        s.rounds = 3;
        master_engine master(relay, session, layout_of(), initial_state(), s);
        student_privacy p;
        p.local_data = false;
        cohort c;
        for (int k = 0; k < 3; ++k)
            c.add(relay, session, master, s, p, 40 + k);
        subscription_offer offer;
        for (auto& st : c.students)
            st->subscribe(offer);
        relay.fail = [&](const std::string& op, const std::string& box) {
            return (op == "batch" || (op == "deposit" && box.compare(0, 2, "s.") == 0)) && relay.fired == 0;
        };
        long long now = 1000;
        drive(master, c, now, 20000, [] {});
        check(relay.fired == 1 && master.finished() && master.members() == 3 && master.history()[0].updates == 3 &&
              all_with_master(c, master), "a failure of an acceptance loses none of the members that join");
    }

    void join_after_epoch()
    {
        // Two members wait for a quorum of three; one leaves, then two others join.
        memory_relay relay;
        const std::string session = new_identifier();
        session_settings s = base_settings();
        s.rounds = 3;
        s.min_students = 3;
        master_engine master(relay, session, layout_of(), initial_state(), s);
        student_privacy p;
        p.local_data = false;
        cohort c;
        for (int k = 0; k < 4; ++k)
            c.add(relay, session, master, s, p, 50 + k);
        subscription_offer offer;
        c.students[0]->subscribe(offer);
        c.students[1]->subscribe(offer);
        long long now = 1000;
        int pass = 0;
        drive(master, c, now, 20000, [&] {
            ++pass;
            if (pass == 5)
                c.students[0]->unsubscribe("student_left");
            if (pass == 10)
            {
                c.students[2]->subscribe(offer);
                c.students[3]->subscribe(offer);
            }
        });
        size_t refusals = 0;
        for (size_t k = 1; k < 4; ++k)
            refusals += c.students[k]->refusals().size();
        check(master.finished() && master.history()[0].updates == 3 && refusals == 0 && all_with_master(c, master, 1),
            "members that join after a change of epoch open their state and contribute");
    }

    void replayed_subscription()
    {
        memory_relay relay;
        const std::string session = new_identifier();
        session_settings s = base_settings();
        s.rounds = 1000;
        master_engine master(relay, session, layout_of(), initial_state(), s);
        student_privacy p;
        p.local_data = false;
        cohort c;
        student_engine* st = c.add(relay, session, master, s, p, 60);
        subscription_offer offer;
        st->subscribe(offer);
        // The request as the relay holds it, which a relay could deposit again.
        const auto request = relay.collect(session, "master", 0);
        long long now = 1000;
        for (int i = 0; i < 200 && master.history().size() < 2; ++i)
        {
            master.step(now);
            st->step(now);
            now += 60;
        }
        const size_t before = master.members();
        master.exclude(st->key_id(), "harmful_updates");
        for (const auto& b : request)
            relay.deposit(session, "master", b.second);
        for (int i = 0; i < 50; ++i)
        {
            master.step(now);
            st->step(now);
            now += 60;
        }
        check(before == 1 && master.members() == 0 && st->stopped(),
            "a key the master excluded is not taken again when its request is replayed");
    }

    void departures()
    {
        // Forty members, ten of them excluded: each exclusion costs the master its message of exclusion,
        // and the ten lead to one new epoch before the next content to all, whose key goes to the thirty
        // members that stay in one batch, each copy in the box of its member. The admissions of the forty left
        // in batches of their own (0.10.0).
        failing_relay relay;
        const std::string session = new_identifier();
        session_settings s = base_settings();
        s.rounds = 1000;
        master_engine master(relay, session, layout_of(), initial_state(), s);
        student_privacy p;
        p.local_data = false;
        cohort c;
        const int n = 40;
        for (int k = 0; k < n; ++k)
        {
            student_engine* st = c.add(relay, session, master, s, p, 100 + k);
            master.admit(st->sign_public(), st->agree_public());
        }
        long long now = 1000;
        for (int i = 0; i < 20 && master.history().empty(); ++i)
            master.step(now);
        const long long before = relay.deposits, batches = relay.batches, batched = relay.batched;
        for (int k = 0; k < 10; ++k)
            master.exclude(c.students[static_cast<size_t>(k)]->key_id(), "harmful_updates");
        const bool messages = relay.deposits - before == 10 && relay.batches == batches;
        for (int i = 0; i < 50 && relay.batches == batches; ++i)
        {
            for (auto& st : c.students)
                st->step(now);
            master.step(now);
            now += 600;
        }
        check(messages && relay.batches == batches + 1 && relay.batched - batched == 30,
            "departures cost the master their exclusions and one batch of keys for the members that stay");
    }

    void large_cohort()
    {
        // Three hundred members, one of them excluded: the key of the new epoch goes to the 299 members that
        // stay in one batch, each copy in the box of its member, which reads it alone and ends the session
        // with the state of the master.
        failing_relay relay;
        const std::string session = new_identifier();
        session_settings s = base_settings();
        s.rounds = 3;
        master_engine master(relay, session, layout_of(), initial_state(), s);
        student_privacy p;
        p.local_data = false;
        cohort c;
        const size_t n = 300;
        for (size_t k = 0; k < n; ++k)
        {
            student_engine* st = c.add(relay, session, master, s, p, 1000 + static_cast<unsigned long>(k));
            master.admit(st->sign_public(), st->agree_public());
        }
        long long now = 1000;
        bool excluded = false;
        long long batches = 0, batched = 0;
        drive(master, c, now, 20000, [&] {
            if (!excluded && !master.history().empty() && master.history().front().accepted)
            {
                master.exclude(c.students[0]->key_id(), "harmful_updates");
                excluded = true;
                batches = relay.batches;
                batched = relay.batched;
            }
        });
        batches = relay.batches - batches;
        batched = relay.batched - batched;
        std::printf("     %lld batch of %lld keys for the exclusion of one member of %zu\n", batches, batched, n);
        check(master.finished() && batches == 1 && batched == static_cast<long long>(n - 1) &&
              master.members() == n - 1 && c.students[0]->stopped() && all_with_master(c, master, 1),
            "the key of a new epoch reaches each of 299 members in their own boxes, in one batch");
    }

    void quorum_wait()
    {
        // Two members wait eight days for the third member that the quorum asks: their daily reports
        // keep them in the session, which then runs its rounds with the three.
        memory_relay relay;
        const std::string session = new_identifier();
        session_settings s = base_settings();
        s.min_students = 3;
        s.rounds = 3;
        master_engine master(relay, session, layout_of(), initial_state(), s);
        student_privacy p;
        p.local_data = false;
        cohort c;
        for (int k = 0; k < 2; ++k)
        {
            student_engine* st = c.add(relay, session, master, s, p, 300 + k);
            master.admit(st->sign_public(), st->agree_public());
        }
        long long now = 1000;
        for (int hour = 0; hour < 8 * 24; ++hour, now += 3600)
        {
            master.step(now);
            for (auto& st : c.students)
                st->step(now);
        }
        const bool waited = master.members() == 2 && master.history().empty();
        student_engine* third = c.add(relay, session, master, s, p, 302);
        master.admit(third->sign_public(), third->agree_public());
        drive(master, c, now, 20000, [] {});
        check(waited && master.finished() && master.members() == 3 && all_with_master(c, master),
            "members waiting eight days for their quorum stay in the session and then train");
    }

    void master_away()
    {
        // A master away for eight days after a decision finds its members again: their daily reports
        // tell it they are still there, and the session goes on to its last round.
        memory_relay relay;
        const std::string session = new_identifier();
        session_settings s = base_settings();
        s.rounds = 6;
        master_engine master(relay, session, layout_of(), initial_state(), s);
        student_privacy p;
        p.local_data = false;
        cohort c;
        for (int k = 0; k < 3; ++k)
        {
            student_engine* st = c.add(relay, session, master, s, p, 310 + k);
            master.admit(st->sign_public(), st->agree_public());
        }
        long long now = 1000;
        for (int i = 0; i < 20000 && !(master.history().size() >= 2 && master.history()[0].accepted); ++i)
        {
            bool moved = master.step(now);
            for (auto& st : c.students)
                moved = st->step(now) || moved;
            if (!moved)
                now += 60;
        }
        const size_t decided = master.history().size();
        for (int hour = 0; hour < 8 * 24; ++hour, now += 3600)
            for (auto& st : c.students)
                st->step(now);
        drive(master, c, now, 20000, [] {});
        check(decided >= 2 && master.finished() && master.members() == 3 && all_with_master(c, master),
            "a master away for eight days keeps the members that reported meanwhile");
    }

    // The relay of the master, which notes the objects it posts on the relay of everyone.
    class posting_relay : public relay
    {
    public:
        explicit posting_relay(memory_relay& base) : base_(base) {}
        std::vector<std::string> posted;

        long long deposit(const std::string& s, const std::string& box, const std::string& blob) override
        {
            return base_.deposit(s, box, blob);
        }
        std::vector<std::pair<long long, std::string>> collect(const std::string& s, const std::string& box,
            long long after) override
        {
            return base_.collect(s, box, after);
        }
        void put_chunk(const std::string& s, const std::string& o, size_t i, const std::string& b) override
        {
            if (posted.empty() || posted.back() != o)
                posted.push_back(o);
            base_.put_chunk(s, o, i, b);
        }
        bool get_chunk(const std::string& s, const std::string& o, size_t i, std::string& b) override
        {
            return base_.get_chunk(s, o, i, b);
        }
        void drop_object(const std::string& s, const std::string& o) override
        {
            dropped.push_back(o);
            base_.drop_object(s, o);
        }
        std::vector<std::string> dropped;

    private:
        memory_relay& base_;
    };

    void object_of_the_master()
    {
        // A member knows the identifiers of the directions of its master and holds their keys: an update
        // that names one is refused, and the master drops none of its objects for it.
        memory_relay relay;
        posting_relay to_master(relay);
        const std::string session = new_identifier();
        session_settings s = base_settings();
        s.rounds = 4;
        master_engine master(to_master, session, layout_of(), initial_state(), s);
        student_privacy p;
        p.local_data = false;
        cohort c;
        for (int k = 0; k < 2; ++k)
        {
            student_engine* st = c.add(relay, session, master, s, p, 320 + k);
            master.admit(st->sign_public(), st->agree_public());
        }
        const key_pair sign = key_pair::generate(), agree = key_pair::generate();
        master.admit(sign.public_der(), agree.public_der());
        long long now = 1000;
        bool sent = false, kept = false;
        size_t refused = 0;
        drive(master, c, now, 20000, [&] {
            if (sent || master.history().size() < 2 || !master.history()[0].accepted || to_master.posted.empty())
                return;
            // The last object the master posted is the direction of the decision before this round.
            object_manifest m;
            m.object_id = to_master.posted.back();
            m.kind = "delta";
            m.size = 1000;
            m.chunk_size = 1000;
            m.chunks.push_back(to_hex(sha256("chunk")));
            m.wrapped_key = base64_encode(random_bytes(100));
            envelope e;
            e.session = session;
            e.type = "update";
            e.epoch = 1;
            e.seq = 1;
            e.to = master.key_id();
            e.time = now;
            e.body = json::object();
            e.body["round"] = master.history().back().round;
            e.body["digest"] = master.digest();
            e.body["delta"] = m.to_json();
            relay.deposit(session, "master", seal_for_key(sign_envelope(e, sign), master.agree_public(), session));
            const size_t before = master.refusals().size();
            master.step(now);
            refused = master.refusals().size() - before;
            std::string chunk;
            kept = relay.get_chunk(session, m.object_id, 0, chunk);
            sent = true;
        });
        check(sent && refused == 1 && kept && master.finished() && all_with_master(c, master),
            "an update that names an object of the master is refused and the object stays");
    }

    // A relay that counts what each uploader stores and refuses beyond a quota, giving back what a dropped
    // object held.
    class quota_relay : public memory_relay
    {
    public:
        explicit quota_relay(size_t cap) : cap_(cap) {}
        std::string current;   // the uploader of the calls that follow
        std::map<std::string, size_t> stored;

        bool full = false;   // the refusals are for lack of room, as the relay of the website gives them

        void put_chunk(const std::string& s, const std::string& o, size_t i, const std::string& b) override
        {
            if (stored[current] + b.size() > cap_)
            {
                if (full)
                    throw relay_full();
                throw relay_unavailable("the member holds its quota");
            }
            stored[current] += b.size();
            owner_[o].first = current;
            owner_[o].second += b.size();
            memory_relay::put_chunk(s, o, i, b);
        }
        void drop_object(const std::string& s, const std::string& o) override
        {
            const auto it = owner_.find(o);
            if (it != owner_.end())
            {
                stored[it->second.first] -= it->second.second;
                owner_.erase(it);
            }
            memory_relay::drop_object(s, o);
        }

    private:
        size_t cap_;
        std::map<std::string, std::pair<std::string, size_t>> owner_;
    };

    void refused_flood()
    {
        // A member that sends fifty updates to be refused in one round has the master drop the objects of
        // one of them: it cannot spend the requests of the master on removals.
        memory_relay relay;
        posting_relay to_master(relay);
        const std::string session = new_identifier();
        session_settings s = base_settings();
        s.rounds = 4;
        master_engine master(to_master, session, layout_of(), initial_state(), s);
        student_privacy p;
        p.local_data = false;
        cohort c;
        for (int k = 0; k < 2; ++k)
        {
            student_engine* st = c.add(relay, session, master, s, p, 380 + k);
            master.admit(st->sign_public(), st->agree_public());
        }
        const key_pair sign = key_pair::generate(), agree = key_pair::generate();
        master.admit(sign.public_der(), agree.public_der());
        long long now = 1000;
        bool sent = false;
        std::vector<std::string> forged;
        drive(master, c, now, 20000, [&] {
            if (sent || master.history().size() < 2)
                return;
            for (long long k = 1; k <= 50; ++k)
            {
                object_manifest m;
                m.object_id = new_identifier();
                forged.push_back(m.object_id);
                m.kind = "delta";
                m.size = 1000;
                m.chunk_size = 1000;
                m.chunks.push_back(to_hex(sha256("chunk")));
                m.wrapped_key = base64_encode(random_bytes(100));
                envelope e;
                e.session = session;
                e.type = "update";
                e.epoch = 1;
                e.seq = k;
                e.to = master.key_id();
                e.time = now;
                e.body = json::object();
                e.body["round"] = master.history().back().round;
                e.body["digest"] = std::string(16, '0');
                e.body["delta"] = m.to_json();
                relay.deposit(session, "master", seal_for_key(sign_envelope(e, sign), master.agree_public(), session));
            }
            master.step(now);
            sent = true;
        });
        size_t drops = 0;
        for (const std::string& id : to_master.dropped)
            drops += std::find(forged.begin(), forged.end(), id) != forged.end() ? 1 : 0;
        std::printf("     %zu of the 50 refused updates had their objects dropped\n", drops);
        check(sent && drops == 1 && master.finished() && all_with_master(c, master),
            "fifty updates to be refused in one round cost the master the removal of one update");
    }

    void late_student()
    {
        // A student whose updates always come after the deadline: the master drops their objects, so that
        // the student never fills its share of the relay and its outbox never waits.
        quota_relay relay(4000);
        const std::string session = new_identifier();
        session_settings s = base_settings();
        s.rounds = 20;
        s.min_students = 2;
        master_engine master(relay, session, layout_of(), initial_state(), s);
        student_privacy p;
        p.local_data = false;
        cohort c;
        for (int k = 0; k < 3; ++k)
        {
            student_engine* st = c.add(relay, session, master, s, p, 330 + k);
            master.admit(st->sign_public(), st->agree_public());
        }
        long long now = 1000;
        size_t most_queued = 0;
        auto pass = [&](int index) {
            bool moved = false;
            relay.current = "master";
            try { moved = master.step(now) || moved; } catch (const unavailable&) { moved = true; }
            for (size_t k = 0; k < 2; ++k)
            {
                relay.current = "student" + std::to_string(k);
                try { moved = c.students[k]->step(now) || moved; } catch (const unavailable&) { moved = true; }
            }
            // The third student steps once every 15 passes: after the deadline of each round.
            if (index % 15 == 0)
            {
                relay.current = "late";
                try { c.students[2]->step(now); } catch (const unavailable&) {}
                most_queued = std::max(most_queued, c.students[2]->queued());
            }
            if (!moved)
                now += 60;
        };
        for (int i = 1; i <= 200000 && !master.finished(); ++i)
            pass(i);
        // What the late student sent after the last decision goes too.
        for (int i = 1; i <= 60; ++i)
            pass(15);
        std::printf("     %zu objects on the relay, %zu bytes held by the late student\n", relay.objects(session),
            relay.stored["late"]);
        check(master.finished() && relay.stored["late"] == 0 && relay.objects(session) <= kept_directions + 1 &&
              most_queued < 8,
            "the objects of the updates that come too late go, and the late student never fills its share");
    }

    void master_frees_its_room()
    {
        // The share of the master on the relay holds eight directions and a half: the oldest goes before
        // the master posts a new one, and the session goes to its end.
        auto run = [](size_t cap, size_t& left) {
            quota_relay relay(cap);
            relay.full = true;
            const std::string session = new_identifier();
            session_settings s = base_settings();
            s.rounds = 14;
            master_engine master(relay, session, layout_of(), initial_state(), s);
            student_privacy p;
            p.local_data = false;
            cohort c;
            for (int k = 0; k < 2; ++k)
            {
                student_engine* st = c.add(relay, session, master, s, p, 390 + k);
                master.admit(st->sign_public(), st->agree_public());
            }
            long long now = 1000;
            for (int i = 0; i < 40000 && !master.finished(); ++i)
            {
                bool moved = false;
                relay.current = "master";
                try { moved = master.step(now) || moved; } catch (const unavailable&) { moved = true; }
                for (size_t k = 0; k < c.students.size(); ++k)
                {
                    relay.current = "student" + std::to_string(k);
                    try { moved = c.students[k]->step(now) || moved; } catch (const unavailable&) { moved = true; }
                }
                if (!moved)
                    now += 60;
            }
            left = relay.stored["master"];
            return master.finished() && all_with_master(c, master);
        };
        size_t kept = 0, left = 0;
        const bool free_run = run(std::numeric_limits<size_t>::max(), kept);
        const bool capped = run(kept + kept / 16, left);
        std::printf("     the master holds %zu bytes of directions, %zu under a share of %zu\n", kept, left,
            kept + kept / 16);
        check(free_run && capped, "a master at the end of its share drops its oldest direction first and goes on");

        // An outbox that waits for room sends the removals it holds behind first, without the chunks of the
        // objects they remove, then the sending that waited.
        struct room_relay : public memory_relay
        {
            bool room = false;
            std::vector<std::string> calls;
            void put_chunk(const std::string& s, const std::string& o, size_t i, const std::string& b) override
            {
                calls.push_back("chunk " + o);
                if (!room)
                    throw relay_full();
                memory_relay::put_chunk(s, o, i, b);
            }
            long long deposit(const std::string& s, const std::string& box, const std::string& blob) override
            {
                calls.push_back("deposit " + box);
                return memory_relay::deposit(s, box, blob);
            }
            void drop_object(const std::string& s, const std::string& o) override
            {
                calls.push_back("drop " + o);
                room = true;
                memory_relay::drop_object(s, o);
            }
        } r;
        relay_outbox waiting(true);
        waiting.put_chunk("new", 0, "bytes");
        waiting.deposit("all", "message");
        waiting.put_chunk("gone", 0, "bytes");
        waiting.drop_object("gone");
        const std::vector<std::string> refused = waiting.flush(r, "s");
        const std::vector<std::string> expected = { "chunk new", "drop gone", "chunk new", "deposit all" };
        check(refused.empty() && waiting.empty() && r.calls == expected,
            "an outbox that waits for room sends first the removals it holds behind");

        // An operation refused in part goes whole: its other sendings are dropped and the objects of
        // which it stored chunks are removed, and what follows it goes.
        struct refusing_relay : public memory_relay
        {
            std::vector<std::string> calls;
            void put_chunk(const std::string& s, const std::string& o, size_t i, const std::string& b) override
            {
                calls.push_back("chunk " + o);
                memory_relay::put_chunk(s, o, i, b);
            }
            long long deposit(const std::string& s, const std::string& box, const std::string& blob) override
            {
                calls.push_back("deposit " + blob);
                if (blob == "update")
                    throw relay_full();
                return memory_relay::deposit(s, box, blob);
            }
            void drop_object(const std::string& s, const std::string& o) override
            {
                calls.push_back("drop " + o);
                memory_relay::drop_object(s, o);
            }
        } q;
        relay_outbox student;
        student.begin_group();
        student.put_chunk("delta", 0, "bytes");
        student.put_chunk("curvature", 0, "bytes");
        student.deposit("master", "update");
        student.end_group();
        student.deposit("master", "report");
        const std::vector<std::string> why = student.flush(q, "s");
        const std::vector<std::string> sent = { "chunk delta", "chunk curvature", "deposit update", "drop curvature",
            "drop delta", "deposit report" };
        bool all_dropped = q.calls.size() == sent.size();
        for (size_t k = 0; k < sent.size() && all_dropped; ++k)
            all_dropped = std::find(q.calls.begin(), q.calls.end(), sent[k]) != q.calls.end();
        check(why.size() == 1 && student.empty() && student.groups_refused() == 1 && all_dropped &&
              q.calls.back() == "deposit report" && q.objects("s") == 0,
            "an operation refused in part goes whole, its stored chunks removed");
    }


    void outbox_under_saturation()
    {
        // With a clock, a sending refused for lack of room waits for the pause of the relay, drawn within
        // half of it, without throwing; the outbox tries nothing before it, then sends.
        struct full_relay : public memory_relay
        {
            bool room = false;
            int calls = 0;
            std::vector<size_t> batches;
            long long deposit(const std::string& s, const std::string& box, const std::string& blob) override
            {
                ++calls;
                if (!room)
                    throw relay_full();
                return memory_relay::deposit(s, box, blob);
            }
            void drop_objects(const std::string& s, const std::vector<std::string>& ids) override
            {
                batches.push_back(ids.size());
                for (const std::string& id : ids)
                    memory_relay::drop_object(s, id);
            }
        } r;
        relay_outbox out(false, 7);
        out.deposit("master", "report 1", "report");
        out.deposit("master", "report 2", "report");
        const bool replaced = out.size() == 1;
        const std::vector<std::string> none = out.flush(r, "s", nullptr, 1000);
        const long long until = out.waiting_until();
        const int tried = r.calls;
        out.flush(r, "s", nullptr, 1001);
        const bool waited = r.calls == tried && none.empty() && out.size() == 1 && until >= 1000 + 30 &&
            until <= 1000 + 90;
        r.room = true;
        out.flush(r, "s", nullptr, until);
        const auto box = r.collect("s", "master", 0);
        check(replaced && waited && out.empty() && box.size() == 1 && box[0].second == "report 2",
            "a sending refused for lack of room waits for the pause of the relay, the latest report alone");

        // An operation not stored before its expiry goes whole, its stored chunks removed, and is reported
        // withdrawn; one stored whole is reported sent.
        r.room = false;
        const long long late = out.begin_group(2000);
        out.put_chunk("delta", 0, "bytes");
        out.deposit("master", "update");
        out.end_group();
        out.flush(r, "s", nullptr, 1500);
        const bool held = out.size() == 1 && r.objects("s") == 1;
        out.flush(r, "s", nullptr, 2000);
        std::vector<long long> sent, withdrawn;
        out.take_finished(sent, withdrawn);
        check(held && withdrawn == std::vector<long long>{late} && sent.empty() && out.empty() && r.objects("s") == 0,
            "an operation not stored before its expiry goes whole, its stored chunks removed");
        r.room = true;
        const long long kept = out.begin_group(5000);
        out.put_chunk("delta2", 0, "bytes");
        out.deposit("master", "update");
        out.end_group();
        out.flush(r, "s", nullptr, 3000);
        out.take_finished(sent, withdrawn);
        check(sent == std::vector<long long>{kept} && withdrawn.empty(), "an operation stored whole is reported sent");

        // Consecutive removals leave in one request; acknowledgments of a box reach the latest position.
        for (int k = 0; k < 5; ++k)
            out.drop_object("object" + std::to_string(k));
        out.acknowledge("master", 7);
        out.acknowledge("master", 3);
        const bool one_ack = out.size() == 6;
        out.flush(r, "s", nullptr, 3001);
        check(one_ack && r.batches == std::vector<size_t>{5} && out.empty(),
            "consecutive removals leave in one request, one acknowledgment for a box");
    }

    // A refusal of the relay for good, as a relay of the website answers it.
    class refused_for_good : public relay_unavailable
    {
    public:
        refused_for_good() : relay_unavailable("the relay refused the batch") {}
        bool transient() const override { return false; }
        bool answered() const override { return true; }
    };

    /*
        The sendings to the boxes of the members and the removals of keys outside any operation leave in two
        requests, the deposits first (0.10.0): a message to all ends the run; a batch refused for good goes one
        sending at a time; 600 deposits leave in two batches.
    */
    void outbox_member_runs()
    {
        struct run_relay : public memory_relay
        {
            std::vector<std::string> calls;
            bool refuse_batch = false;
            long long deposit(const std::string& s, const std::string& box, const std::string& blob) override
            {
                calls.push_back("deposit " + box);
                return memory_relay::deposit(s, box, blob);
            }
            void deposit_many(const std::string& s, const std::vector<std::pair<std::string, std::string>>& r)
                override
            {
                if (refuse_batch)
                    throw refused_for_good();
                calls.push_back("batch " + std::to_string(r.size()));
                for (const auto& m : r)
                    memory_relay::deposit(s, m.first, m.second);
            }
            void leave(const std::string&, const std::string& key) override
            {
                calls.push_back("leave " + key);
            }
            void leave_many(const std::string&, const std::vector<std::string>& keys) override
            {
                calls.push_back("leaves " + std::to_string(keys.size()));
            }
        } r;
        relay_outbox out(true, 7);
        const std::string a = std::string(32, 'a'), b = std::string(32, 'b');
        out.deposit("s." + a, "exclusion of a");
        out.leave(a);
        out.deposit("s." + b, "exclusion of b");
        out.leave(b);
        out.deposit("all", "epoch");
        out.deposit("s." + a, "late");
        out.flush(r, "s", nullptr, 1000);
        const std::vector<std::string> grouped = {"batch 2", "leaves 2", "deposit all", "deposit s." + a};
        check(r.calls == grouped && out.empty() && r.collect("s", "s." + a, 0).size() == 2,
            "deposits to the boxes of members and removals leave in two requests, a message to all ending the run");
        r.calls.clear();
        r.refuse_batch = true;
        out.deposit("s." + a, "one");
        out.deposit("s." + b, "two");
        out.flush(r, "s", nullptr, 1001);
        const std::vector<std::string> alone = {"deposit s." + a, "deposit s." + b};
        check(r.calls == alone && out.empty(), "a batch the relay refuses for good goes one sending at a time");
        r.calls.clear();
        r.refuse_batch = false;
        for (int k = 0; k < 600; ++k)
            out.deposit("s." + a, "message " + std::to_string(k));
        out.flush(r, "s", nullptr, 1002);
        const std::vector<std::string> two = {"batch 512", "batch 88"};
        check(r.calls == two && out.empty(), "600 deposits to the boxes of members leave in two batches");

        // Deposits sent and removals refused for a while: only the removals stay, for the next flush.
        struct removals_fail : public memory_relay
        {
            bool fail = true;
            int batches = 0, removals = 0;
            void deposit_many(const std::string& s, const std::vector<std::pair<std::string, std::string>>& r)
                override
            {
                ++batches;
                for (const auto& m : r)
                    memory_relay::deposit(s, m.first, m.second);
            }
            void leave_many(const std::string&, const std::vector<std::string>& keys) override
            {
                if (fail)
                    throw relay_unavailable("the relay does not answer");
                removals += static_cast<int>(keys.size());
            }
        } partial;
        relay_outbox again(true, 9);
        again.deposit("s." + a, "exclusion of a");
        again.leave(a);
        again.deposit("s." + b, "exclusion of b");
        again.leave(b);
        bool transient = false;
        try { again.flush(partial, "s", nullptr, 2000); }
        catch (const unavailable& e) { transient = e.transient(); }
        const bool removals_left = again.size() == 2 && partial.batches == 1 &&
            partial.collect("s", "s." + a, 0).size() == 1;
        partial.fail = false;
        again.flush(partial, "s", nullptr, 2001);
        check(transient && removals_left && again.empty() && partial.batches == 1 && partial.removals == 2,
            "deposits sent and removals refused for a while leave the removals alone for the next flush");

        // The outbox of a master keeps its chunks and the manifest behind them when the transfers of its day are
        // refused: the refusal is transient there, and the members never read a manifest of chunks it dropped.
        struct spent_day : public memory_relay
        {
            bool spent = true;
            void put_chunk(const std::string& s, const std::string& object, size_t index, const std::string& bytes)
                override
            {
                if (spent)
                    throw quota_refusal("the transfers of the day of this installation are spent", 3600, false);
                memory_relay::put_chunk(s, object, index, bytes);
            }
        } day;
        relay_outbox master_out(true, 11);
        master_out.put_chunk("direction", 0, "first");
        master_out.put_chunk("direction", 1, "second");
        master_out.deposit("all", "manifest of the direction");
        bool kept_back = false;
        try { master_out.flush(day, "s", nullptr, 3000); }
        catch (const unavailable& e) { kept_back = e.transient() && e.quota(); }
        const bool all_kept = master_out.size() == 3 && day.collect("s", "all", 0).empty();
        day.spent = false;
        master_out.flush(day, "s", nullptr, 3001);
        std::string chunk;
        check(kept_back && all_kept && master_out.empty() && day.get_chunk("s", "direction", 1, chunk) &&
            chunk == "second" && day.collect("s", "all", 0).size() == 1,
            "the outbox of a master keeps its chunks and their manifest while the transfers of its day are refused");
    }

    /*
        A relay without room for a round is asked again at the pause it gave, and the master tells its members why
        no round opens (0.10.0).
    */
    void room_asked_at_its_pause()
    {
        struct no_room : public memory_relay
        {
            int asked = 0;
            relay_space space(const std::string& session) override
            {
                ++asked;
                relay_space out = memory_relay::space(session);
                out.members = 0;
                out.retry_after = 120;
                return out;
            }
        } relay;
        const std::string session = new_identifier();
        session_settings s = base_settings();
        master_engine master(relay, session, layout_of(), initial_state(), s);
        student_privacy p;
        p.local_data = false;
        cohort c;
        student_engine* st = c.add(relay, session, master, s, p, 360);
        master.admit(st->sign_public(), st->agree_public());
        long long now = 1000;
        for (int k = 0; k < 60; ++k)
        {
            try { master.step(now); } catch (const unavailable&) {}
            try { st->step(now); } catch (const unavailable&) {}
            now += 10;
        }
        check(relay.asked >= 4 && relay.asked <= 6 && master.history().empty(),
            "a relay without room for a round is asked again at the pause it gave (" + std::to_string(relay.asked) +
            " questions in 600 s)");
    }

    void cohort_of_rounds()
    {
        // Twelve members, four drawn at each round: a round takes the updates of its cohort and waits for no
        // one else, the members left out train nothing, and every member ends with the state of the master.
        memory_relay relay;
        const std::string session = new_identifier();
        session_settings s = base_settings();
        s.rounds = 6;
        s.max_cohort = 4;
        s.round_seconds = 100000;
        master_engine master(relay, session, layout_of(), initial_state(), s);
        student_privacy p;
        p.local_data = false;
        cohort c;
        for (int k = 0; k < 12; ++k)
        {
            student_engine* st = c.add(relay, session, master, s, p, 500 + k);
            master.admit(st->sign_public(), st->agree_public());
        }
        long long now = 1000;
        const long long start = now;
        drive(master, c, now, 20000, [] {});
        bool four = master.history().size() == 6;
        for (const round_record& r : master.history())
            four = four && r.updates == 4 && r.evaluations == 4;
        size_t steps = 0, trained = 0;
        for (const auto& m : c.models)
        {
            steps += m->steps;
            trained += m->steps > 0 ? 1 : 0;
        }
        check(master.finished() && four && steps == 6 * 4 * static_cast<size_t>(s.inner_steps) && trained > 4 &&
              now - start < s.round_seconds && all_with_master(c, master),
            "a round draws its cohort, waits for it alone, and the members left out train nothing");
    }

    void cohort_of_the_room()
    {
        // The relay leaves room for a few updates only: each round draws as many members as fit, so that no
        // update of the cohort is refused, and the session goes to its end.
        memory_relay relay;
        const std::string session = new_identifier();
        session_settings s = base_settings();
        s.rounds = 4;
        const long long update = expected_update_bytes(layout_of(), s, true);
        relay.set_quota(update * 5 + 20000, 30);
        master_engine master(relay, session, layout_of(), initial_state(), s);
        student_privacy p;
        p.local_data = false;
        cohort c;
        for (int k = 0; k < 10; ++k)
        {
            student_engine* st = c.add(relay, session, master, s, p, 520 + k);
            master.admit(st->sign_public(), st->agree_public());
        }
        long long now = 1000;
        drive(master, c, now, 40000, [] {});
        size_t most = 0, refused = 0;
        for (const round_record& r : master.history())
            most = std::max(most, r.updates);
        for (const auto& st : c.students)
            for (const std::string& why : st->refusals())
                refused += why.find("in time") != std::string::npos ? 1 : 0;
        std::printf("     %zu updates at most in a round of 10 members, %lld bytes of room for %lld each\n", most,
            update * 5 + 20000, update);
        check(master.finished() && most >= 1 && most < 10 && refused == 0 && all_with_master(c, master),
            "a round draws as many members as the relay has room for");
    }

    void update_waits_for_room()
    {
        // The relay is full when the student deposits its update: the update waits for the pause of the relay
        // and goes once a foreign object leaves, before the deadline; the round takes it.
        memory_relay relay;
        const std::string session = new_identifier();
        session_settings s = base_settings();
        s.rounds = 2;
        s.round_seconds = 6 * 3600;
        relay.set_quota(400000, 120);
        master_engine master(relay, session, layout_of(), initial_state(), s);
        student_privacy p;
        p.local_data = false;
        cohort c;
        student_engine* st = c.add(relay, session, master, s, p, 540);
        master.admit(st->sign_public(), st->agree_public());
        long long now = 1000;
        for (int i = 0; i < 100 && master.history().empty(); ++i)
        {
            master.step(now);
            now += 10;
        }
        // Another session member fills the relay.
        relay.put_chunk(session, "filler", 0,
            std::string(static_cast<size_t>(400000 - relay.stored(session) - 10), 'f'));
        // The member waits, polling at the pause of the master (60 s) or until the pause the relay gave, drawn
        // between 60 and 180 s, when that comes first.
        long long paused = 0;
        for (int i = 0; i < 20; ++i)
        {
            st->step(now);
            if (st->queued() > 0)
                paused = std::max(paused, st->poll_after(now));
            master.step(now);
            now += 10;
        }
        const bool waiting = st->queued() > 0 && master.history().back().updates == 0 && paused > 0 && paused <= 180;
        relay.drop_object(session, "filler");
        drive(master, c, now, 20000, [] {});
        check(waiting && master.finished() && master.history()[0].updates == 1 && st->refusals().empty() &&
              all_with_master(c, master), "an update refused for lack of room goes once room comes back");
    }

    void update_expires(long long fragments = 1)
    {
        /*
            A round starts with room for its cohort, then another session fills the relay until after the
            deadline: the updates return to the residual, the round waits on without them, its deadline moved,
            and the members stay and train it again once there is room. By fragments (0.16.0), the fragment of
            the round goes back to the state of the session in the own state of each member, the residual alone
            holding the work of the round.
        */
        memory_relay relay;
        const std::string session = new_identifier();
        session_settings s = base_settings();
        s.rounds = 4;
        s.round_seconds = 1200;
        s.fragments = fragments;
        relay.set_quota(400000, 60);
        const long blocks = fragments > 1 ? 4 : 1;
        master_engine master(relay, session, layout_of(blocks), initial_state(), s);
        student_privacy p;
        p.local_data = false;
        cohort c;
        c.blocks = blocks;
        for (int k = 0; k < 2; ++k)
        {
            student_engine* st = c.add(relay, session, master, s, p, 550 + k);
            master.admit(st->sign_public(), st->agree_public());
        }
        long long now = 1000;
        for (int i = 0; i < 20000; ++i)
        {
            bool moved = master.step(now);
            if (master.history().size() >= 2)
                break;
            for (auto& st : c.students)
                moved = st->step(now) || moved;
            if (!moved) now += 60;
        }
        // Round 1 is published and not read yet: a foreign object takes whatever room there is, until after
        // its deadline.
        size_t filler = 0;
        const auto fill = [&] {
            const long long room = 400000 - relay.stored(session) - 10;
            if (room > 0)
            {
                filler += static_cast<size_t>(room);
                relay.put_chunk(session, "filler", 0, std::string(filler, 'f'));
            }
        };
        const auto returned = [&] {
            size_t n = 0;
            for (const auto& st : c.students)
                for (const std::string& why : st->refusals())
                    n += why.find("return to the residual") != std::string::npos ? 1 : 0;
            return n;
        };
        /*
            By fragments, the fragment of round 1, still under way, holds the state of the session in the own state
            of a member once the step that withdrew its update ends.
        */
        const dlib::parameter_layout layout = layout_of(blocks);
        const std::vector<bool> first = s.fragment_blocks(layout, 1);
        bool reset = true;
        size_t resets = 0;
        for (int i = 0; i < 400 && returned() < 2; ++i)
        {
            for (auto& st : c.students)
            {
                fill();
                const size_t before = returned();
                try { st->step(now); } catch (const unavailable&) {}
                if (fragments > 1 && returned() > before)
                {
                    // The fragment of the round goes back, the other one keeps the training of the round.
                    ++resets;
                    bool other_kept = false;
                    for (size_t b = 0; b < first.size(); ++b)
                    {
                        const dlib::parameter_block block = layout.blocks()[b];
                        for (size_t k = block.offset; k < block.offset + block.size; ++k)
                        {
                            const bool same = st->own_state().size() == st->state().size() &&
                                st->own_state()[k] == st->state()[k];
                            if (first[b])
                                reset = reset && same;
                            else
                                other_kept = other_kept || !same;
                        }
                    }
                    reset = reset && other_kept;
                }
            }
            fill();
            try { master.step(now); } catch (const unavailable&) {}
            now += 30;
        }
        reset = reset && (fragments <= 1 || resets == 2);
        const bool stayed = !c.students[0]->stopped() && !c.students[1]->stopped();
        relay.drop_object(session, "filler");
        drive(master, c, now, 20000, [] {});
        check(returned() == 2 && stayed && reset && master.finished() && master.history().size() == 4 &&
              master.history()[1].extensions >= 1 && master.history()[1].updates == 2 &&
              master.history()[3].updates == 2 && all_with_master(c, master),
            std::string("an update not stored before the deadline returns to the residual, and its member trains the "
            "round again") + (fragments > 1 ? ", the fragment of the round back to the state of the session in its "
            "own state" : ""));
    }

    void reports_under_saturation()
    {
        // Three days of a full relay: each member keeps one report waiting, and its next report reaches the
        // master once the relay has room.
        memory_relay relay;
        const std::string session = new_identifier();
        session_settings s = base_settings();
        s.rounds = 1000;
        master_engine master(relay, session, layout_of(), initial_state(), s);
        student_privacy p;
        p.local_data = false;
        cohort c;
        student_engine* st = c.add(relay, session, master, s, p, 560);
        master.admit(st->sign_public(), st->agree_public());
        long long now = 1000;
        for (int i = 0; i < 20000 && master.history().size() < 2; ++i)
        {
            bool moved = master.step(now);
            moved = st->step(now) || moved;
            if (!moved) now += 60;
        }
        // The master is away; the relay is full.
        relay.set_quota(relay.stored(session) + 10, 300);
        size_t most = 0;
        for (int hour = 0; hour < 72; ++hour, now += 3600)
        {
            try { st->step(now); } catch (const unavailable&) {}
            most = std::max(most, st->queued());
        }
        relay.set_quota(0);
        for (int i = 0; i < 20; ++i, now += 600)
            try { st->step(now); } catch (const unavailable&) {}
        check(most == 1 && st->queued() == 0 && !st->stopped(),
            "a member keeps one report waiting while the relay is full");
    }

    void boxes_acknowledged()
    {
        // Twenty rounds: the messages the master read leave its box, and the messages to all before the
        // oldest round a member can follow leave the relay.
        memory_relay relay;
        const std::string session = new_identifier();
        session_settings s = base_settings();
        s.rounds = 20;
        master_engine master(relay, session, layout_of(), initial_state(), s);
        student_privacy p;
        p.local_data = false;
        cohort c;
        for (int k = 0; k < 3; ++k)
        {
            student_engine* st = c.add(relay, session, master, s, p, 570 + k);
            master.admit(st->sign_public(), st->agree_public());
        }
        long long now = 1000;
        drive(master, c, now, 40000, [] {});
        const size_t to_master = relay.held(session, "master"), to_all = relay.held(session, "all");
        size_t own = 0;
        for (const auto& st : c.students)
            own += relay.held(session, "s." + st->key_id());
        std::printf("     after 20 rounds: %zu messages to the master, %zu to all, %zu in the boxes of members\n",
            to_master, to_all, own);
        check(master.finished() && to_master <= 8 && to_all <= 3 * (kept_directions + 2) && own == 0 &&
              all_with_master(c, master), "the messages read and the old messages to all leave the relay");
    }

    void missed_rounds()
    {
        // A member away for more rounds than the master keeps finds the messages of those rounds gone: it asks
        // its master for the state of the session, receives it at the next round boundary and ends the session
        // in step with the others, without leaving it.
        memory_relay relay;
        const std::string session = new_identifier();
        session_settings s = base_settings();
        s.rounds = 30;
        s.min_students = 1;
        master_engine master(relay, session, layout_of(), initial_state(), s);
        student_privacy p;
        p.local_data = false;
        cohort c;
        for (int k = 0; k < 2; ++k)
        {
            student_engine* st = c.add(relay, session, master, s, p, 580 + k);
            master.admit(st->sign_public(), st->agree_public());
        }
        long long now = 1000;
        for (int i = 0; i < 40000 && master.history().size() < 2; ++i)
        {
            bool moved = master.step(now);
            for (auto& st : c.students)
                moved = st->step(now) || moved;
            if (!moved) now += 60;
        }
        // The second member is away while the master runs its rounds with the first.
        for (int i = 0; i < 40000 && master.history().size() < 2 + kept_directions + 4; ++i)
        {
            bool moved = master.step(now);
            moved = c.students[0]->step(now) || moved;
            if (!moved) now += 600;
        }
        const long long away_round = c.students[1]->round();
        drive(master, c, now, 200000, [] {});
        bool asked = false;
        for (const std::string& why : c.students[1]->refusals())
            asked = asked || why.find("asks its master for the state") != std::string::npos;
        std::printf("     the member away at round %lld ended at round %lld with the master\n", away_round,
            c.students[1]->round());
        check(asked && master.finished() && c.students[1]->stopped() &&
              c.students[1]->end_reason() == "objective_reached" && all_with_master(c, master) && master.members() == 2,
            "a member that missed rounds whose messages left the relay receives the state again and stays");
    }

    void pacing_of_runners()
    {
        // The pause after a failure lies between a tenth of the base and a bound that doubles with each
        // failure up to the ceiling, never below the pause the relay gave, a quarter of it at most added at
        // random; a success starts again from the base; a poll lies within a fifth of its pause.
        retry_pacing pacing(60, 1800, 42);
        bool within = true, grows = false;
        double previous_bound = 0;
        for (int n = 1; n <= 10; ++n)
        {
            const double bound = std::min(1800.0, 60.0 * std::pow(2.0, n - 1));
            double highest = 0;
            for (int k = 0; k < 50; ++k)
            {
                retry_pacing p(60, 1800, 1000 + static_cast<uint64_t>(k));
                double w = 0;
                for (int f = 0; f < n; ++f)
                    w = p.after_failure(0);
                within = within && w >= 6 && w <= bound;
                highest = std::max(highest, w);
            }
            grows = grows || highest > previous_bound;
            previous_bound = bound;
        }
        const double given = pacing.after_failure(900);
        bool apart = true;
        double low = 1e9, high = 0;
        for (int k = 0; k < 50; ++k)
        {
            retry_pacing p(60, 1800, 2000 + static_cast<uint64_t>(k));
            const double w = p.after_failure(600);
            apart = apart && w >= 600 && w <= 750;
            low = std::min(low, w);
            high = std::max(high, w);
        }
        apart = apart && high - low > 60;
        pacing.succeeded();
        const double fresh = pacing.after_failure(0);
        bool polls = true;
        for (int k = 0; k < 100; ++k)
        {
            const double w = pacing.poll(600);
            polls = polls && w >= 480 && w <= 720;
        }
        check(within && grows && given >= 900 && given <= 1125 && apart && fresh <= 60 && polls,
            "the pauses of a runner grow with its failures at random, and keep the pause the relay gave, drawn "
            "apart above it");
    }


    // A toy whose losses rise by a step at each round it trains: each student measures a loss above the lowest
    // it measured, round after round.
    class drifting : public toy
    {
    public:
        explicit drifting(unsigned long seed) : toy(seed) {}
        double train_steps(long long count, long long every, std::vector<float>* squares) override
        {
            ++rounds_;
            return toy::train_steps(count, every, squares);
        }
        double evaluation_loss() override { return toy::evaluation_loss() + 10.0 * rounds_; }
    private:
        long long rounds_ = 0;
    };

    // A trainable whose loss is no longer finite once it trained two rounds.
    class blowing_up : public toy
    {
    public:
        explicit blowing_up(unsigned long seed) : toy(seed) {}
        double train_steps(long long count, long long every, std::vector<float>* squares) override
        {
            ++rounds_;
            return toy::train_steps(count, every, squares);
        }
        double evaluation_loss() override
        {
            return rounds_ >= 2 ? std::numeric_limits<double>::quiet_NaN() : toy::evaluation_loss();
        }
    private:
        long long rounds_ = 0;
    };

    // A trainable that claims a loss of zero at every state.
    class lying : public toy
    {
    public:
        explicit lying(unsigned long seed) : toy(seed) {}
        double evaluation_loss() override { return 0; }
    };

    void ending_conditions()
    {
        // Each condition ends a session of three members on its own, with its reason, and the members stop.
        struct outcome
        {
            std::string reason;
            size_t rounds = 0;
            bool members_stopped = false;
        };
        // kind: 0 a toy, 1 a toy whose loss drifts up, 2 a toy whose loss is no longer finite; liar: one
        // more member, which claims a loss of zero at every state.
        const auto run = [](session_settings s, const student_privacy& p, int kind,
            const std::function<void(master_engine&, cohort&, long long&)>& during, bool liar = false) {
            memory_relay relay;
            const std::string session = new_identifier();
            master_engine master(relay, session, layout_of(), initial_state(), s);
            cohort c;
            for (int k = 0; k < (liar ? 4 : 3); ++k)
            {
                if (liar && k == 3)
                    c.models.emplace_back(new lying(600 + k));
                else if (kind == 1)
                    c.models.emplace_back(new drifting(600 + k));
                else if (kind == 2)
                    c.models.emplace_back(new blowing_up(600 + k));
                else
                    c.models.emplace_back(new toy(600 + k));
                c.students.emplace_back(new student_engine(relay, session, master.sign_public(),
                    master.agree_public(), *c.models.back(), s, p, 600 + k));
                master.admit(c.students.back()->sign_public(), c.students.back()->agree_public());
            }
            long long now = 1000;
            drive(master, c, now, 200000, [&] { during(master, c, now); });
            outcome o;
            o.reason = master.end_reason();
            o.rounds = master.history().size();
            o.members_stopped = true;
            for (const auto& st : c.students)
                o.members_stopped = o.members_stopped && st->stopped();
            return o;
        };
        const auto nothing = [](master_engine&, cohort&, long long&) {};
        session_settings base = base_settings();
        base.rounds = 1000;
        student_privacy on_master_data;
        on_master_data.local_data = false;

        session_settings target = base;
        target.stop.target_loss = 20;
        const outcome reached = run(target, on_master_data, 0, nothing);
        check(reached.reason == "target_reached" && reached.rounds < 1000 && reached.members_stopped,
            "a validated loss at the target ends the session");
        // One member that claims a loss of zero among four moves the upper median of no round.
        session_settings low_target = base;
        low_target.inner_steps = 1;
        low_target.consolidation.step_multipliers = {0.25, 0.5};
        low_target.stop.target_loss = 1;
        const outcome honest = run(low_target, on_master_data, 0, nothing);
        const outcome lied = run(low_target, on_master_data, 0, nothing, true);
        std::printf("     a target of 1 reached after %zu rounds, %zu with a member that claims a loss of zero\n",
            honest.rounds, lied.rounds);
        check(honest.reason == "target_reached" && honest.rounds > 3 && lied.reason == "target_reached" &&
              lied.rounds + 1 >= honest.rounds, "a member that lies about its loss does not end the session sooner");

        session_settings plateau = base;
        plateau.stop.plateau_rounds = 8;
        plateau.stop.plateau_fraction = 0.002;
        const outcome flat = run(plateau, on_master_data, 0, nothing);
        check(flat.reason == "converged" && flat.rounds > 8 && flat.rounds < 1000 && flat.members_stopped,
            "steps that gain almost nothing on the data of each student end the session");

        session_settings voting = base;
        voting.stop.rejected_rounds = 5;
        student_privacy on_documents;
        on_documents.local_data = true;
        const outcome rejected = run(voting, on_documents, 0, nothing);
        check(rejected.reason == "converged" && rejected.rounds < 1000 && rejected.members_stopped,
            "rounds that reject every step in a row end a session of votes");

        session_settings drifting_session = base;
        drifting_session.stop.divergence_rounds = 3;
        const outcome diverged = run(drifting_session, on_master_data, 1, nothing);
        check(diverged.reason == "diverged" && diverged.rounds < 20 && diverged.members_stopped,
            "losses above the lowest each student measured, round after round, end the session");
        const outcome blown = run(drifting_session, on_master_data, 2, nothing);
        check(blown.reason == "diverged" && blown.rounds < 6 && blown.members_stopped,
            "losses that are no longer finite end the session");

        session_settings steps = base;
        steps.stop.max_local_steps = 3 * 4 * steps.inner_steps;
        const outcome budget = run(steps, on_master_data, 0, nothing);
        check(budget.reason == "objective_reached" && budget.rounds == 4 && budget.members_stopped,
            "the budget of local steps ends the session");

        session_settings tokens = base;
        tokens.stop.tokens_per_step = 1000;
        tokens.stop.max_tokens = 3 * 2 * tokens.inner_steps * 1000;
        const outcome counted = run(tokens, on_master_data, 0, nothing);
        check(counted.reason == "objective_reached" && counted.rounds == 2, "the budget of tokens ends the session");

        session_settings days = base;
        days.round_seconds = 6 * 3600;
        days.stop.max_days = 1;
        const outcome timed = run(days, on_master_data, 0, [](master_engine&, cohort&, long long& now) {
            now += 600;
        });
        check(timed.reason == "time_limit" && timed.members_stopped, "the days of the session end it");

        session_settings quorum = base;
        quorum.min_students = 3;
        quorum.stop.quorum_days = 2;
        bool left = false;
        const outcome lost = run(quorum, on_master_data, 0, [&](master_engine& m, cohort& c, long long& now) {
            if (!left && m.history().size() >= 2)
            {
                left = true;
                c.students[0]->unsubscribe("student_left");
            }
            if (left)
                now += 600;
        });
        check(lost.reason == "quorum_lost" && lost.rounds >= 2, "a quorum lost for its days ends the session");
    }

    void empty_days_end()
    {
        // The members stop stepping after the first decisions: the round in progress takes no update by its
        // deadline and waits on, its deadline moved and its cohort drawn again, so that no round is spent;
        // the session ends once no update came for the days of the condition.
        memory_relay relay;
        const std::string session = new_identifier();
        session_settings s = base_settings();
        s.rounds = 1000;
        s.stop.empty_days = 1;
        master_engine master(relay, session, layout_of(), initial_state(), s);
        student_privacy p;
        p.local_data = false;
        cohort c;
        for (int k = 0; k < 3; ++k)
        {
            student_engine* st = c.add(relay, session, master, s, p, 620 + static_cast<unsigned long>(k));
            master.admit(st->sign_public(), st->agree_public());
        }
        long long now = 1000;
        for (int i = 0; i < 200000 && master.history().size() < 3; ++i)
        {
            bool moved = master.step(now);
            for (auto& st : c.students)
                moved = st->step(now) || moved;
            if (!moved) now += 60;
        }
        const long long away = now;
        for (int i = 0; i < 200000 && !master.finished(); ++i)
        {
            if (!master.step(now))
                now += 60;
        }
        const std::vector<round_record>& h = master.history();
        std::printf("     %zu rounds, the last one extended %zu times, ended %.1f hours after the members went away\n",
            h.size(), h.back().extensions, (now - away) / 3600.0);
        bool taken = true;
        for (size_t k = 0; k + 1 < h.size(); ++k)
            taken = taken && h[k].updates == 3 && h[k].extensions == 0;
        check(master.finished() && master.end_reason() == "no_contributions" && h.size() <= 4 && taken &&
              h.back().updates == 0 && h.back().extensions >= 100 && now - away > 86400 - 1800 &&
              now - away < 86400 + 1800,
            "a round without updates waits on without spending rounds, and the session ends after the days of the "
            "condition");
    }

    void student_bounds()
    {
        // A master that runs past the days its description announced: its members stop by themselves a day of
        // grace later; a round beyond the rounds announced is not trained.
        memory_relay relay;
        const std::string session = new_identifier();
        session_settings announced = base_settings();
        announced.rounds = 1000;
        announced.stop.max_days = 1;
        session_settings longer = announced;
        longer.stop.max_days = 0;
        // The master waits for a second member it never gets, renewing the lease of the first every day.
        longer.min_students = 2;
        master_engine master(relay, session, layout_of(), initial_state(), longer);
        student_privacy p;
        p.local_data = false;
        cohort c;
        student_engine* st = c.add(relay, session, master, announced, p, 640);
        master.admit(st->sign_public(), st->agree_public());
        long long now = 1000;
        for (int i = 0; i < 200000 && !st->stopped(); ++i)
        {
            bool moved = master.step(now);
            moved = st->step(now) || moved;
            if (!moved) now += 600;
        }
        check(st->stopped() && st->end_reason() == "time_limit" && now - 1000 > 2 * 86400 && now - 1000 < 3 * 86400,
            "a member stops by itself a day after the days the session announced");

        memory_relay relay2;
        session_settings few = base_settings();
        few.rounds = 2;
        session_settings more = few;
        more.rounds = 6;
        master_engine runaway(relay2, session, layout_of(), initial_state(), more);
        cohort c2;
        student_engine* bounded = c2.add(relay2, session, runaway, few, p, 650);
        runaway.admit(bounded->sign_public(), bounded->agree_public());
        long long t = 1000;
        drive(runaway, c2, t, 200000, [] {});
        check(bounded->stopped() && bounded->end_reason() == "objective_reached" && c2.models[0]->steps ==
              2 * static_cast<size_t>(few.inner_steps), "a member trains no round beyond the rounds announced");
    }

    void master_waits_for_room()
    {
        // The relay refuses for lack of room the messages of the master to all for a while: the master
        // waits with them, and its members, which miss none of its decisions, end in step with it.
        failing_relay relay;
        relay.full = true;
        const std::string session = new_identifier();
        session_settings s = base_settings();
        s.rounds = 4;
        master_engine master(relay, session, layout_of(), initial_state(), s);
        student_privacy p;
        p.local_data = false;
        cohort c;
        for (int k = 0; k < 3; ++k)
        {
            student_engine* st = c.add(relay, session, master, s, p, 350 + k);
            master.admit(st->sign_public(), st->agree_public());
        }
        int refusals = 0;
        relay.fail = [&](const std::string& op, const std::string& box) {
            return op == "deposit" && box == "all" && !master.history().empty() && master.history()[0].accepted &&
                   refusals++ < 20;
        };
        long long now = 1000;
        drive(master, c, now, 40000, [] {});
        size_t dropped = 0;
        for (const std::string& why : master.refusals())
            dropped += why.find("refused a sending") != std::string::npos ? 1 : 0;
        check(relay.fired == 20 && dropped == 0 && master.finished() && all_with_master(c, master),
            "a master that the relay refuses for lack of room waits, and its members end in step with it");
    }

    void broken_student()
    {
        // A student whose worker fails every training leaves the session after three rounds, and the
        // others go on to the last round.
        memory_relay relay;
        const std::string session = new_identifier();
        session_settings s = base_settings();
        s.rounds = 8;
        s.min_students = 1;
        master_engine master(relay, session, layout_of(), initial_state(), s);
        student_privacy p;
        p.local_data = false;
        broken model(360);
        cohort c;
        c.students.emplace_back(new student_engine(relay, session, master.sign_public(), master.agree_public(), model,
            s, p, 360));
        master.admit(c.students[0]->sign_public(), c.students[0]->agree_public());
        for (int k = 0; k < 2; ++k)
        {
            student_engine* st = c.add(relay, session, master, s, p, 361 + k);
            master.admit(st->sign_public(), st->agree_public());
        }
        long long now = 1000;
        drive(master, c, now, 40000, [] {});
        size_t taken = 0;
        for (const round_record& r : master.history())
            taken += r.updates;
        check(master.finished() && c.students[0]->stopped() && c.students[0]->end_reason() == "abandoned" &&
              master.members() == 2 && taken == 16 && all_with_master(c, master, 1),
            "a student whose training fails three rounds in a row leaves, and the others go on");
    }

    // The relay as a member sees it that never finds the chunks of an object.
    class blind_relay : public relay
    {
    public:
        explicit blind_relay(memory_relay& base) : base_(base) {}
        long long deposit(const std::string& s, const std::string& box, const std::string& blob) override
        {
            return base_.deposit(s, box, blob);
        }
        std::vector<std::pair<long long, std::string>> collect(const std::string& s, const std::string& box,
            long long after) override
        {
            return base_.collect(s, box, after);
        }
        void put_chunk(const std::string& s, const std::string& o, size_t i, const std::string& b) override
        {
            base_.put_chunk(s, o, i, b);
        }
        bool get_chunk(const std::string&, const std::string&, size_t, std::string&) override { return false; }
        void drop_object(const std::string& s, const std::string& o) override { base_.drop_object(s, o); }

    private:
        memory_relay& base_;
    };

    void stuck_member()
    {
        // A member that never receives the state of its admission keeps reporting every day and asks its
        // master for the state at once, then once a day (0.10.0): its master sends it again three times, then
        // excludes it, which its signature decides, and the others go on.
        memory_relay relay;
        blind_relay blind(relay);
        const std::string session = new_identifier();
        session_settings s = base_settings();
        s.rounds = 60;
        s.round_seconds = 4 * 3600;
        master_engine master(relay, session, layout_of(), initial_state(), s);
        student_privacy p;
        p.local_data = false;
        toy model(370);
        cohort c;
        c.students.emplace_back(new student_engine(blind, session, master.sign_public(), master.agree_public(), model,
            s, p, 370));
        master.admit(c.students[0]->sign_public(), c.students[0]->agree_public());
        for (int k = 0; k < 2; ++k)
        {
            student_engine* st = c.add(relay, session, master, s, p, 371 + k);
            master.admit(st->sign_public(), st->agree_public());
        }
        long long now = 1000;
        long long left_at = 0;
        drive(master, c, now, 100000, [&] {
            if (left_at == 0 && c.students[0]->stopped())
                left_at = now;
        });
        std::printf("     the member without its state was excluded after %.1f days\n", (left_at - 1000) / 86400.0);
        check(master.finished() && c.students[0]->end_reason() == "out_of_sync" && left_at - 1000 > 2 * 86400 &&
              left_at - 1000 < 6 * 86400 && master.members() == 2 && all_with_master(c, master, 1),
            "a member that never receives its state asks for it again, then its master excludes it");
    }

    void budget()
    {
        memory_relay relay;
        const std::string session = new_identifier();
        session_settings s = base_settings();
        s.rounds = 6;
        master_engine master(relay, session, layout_of(), initial_state(), s);
        student_privacy rich, poor;
        rich.local_data = true;
        rich.noise_multiplier = 1.0;
        poor = rich;
        dlib::privacy_accountant one;
        one.add_gaussian(1.0);
        one.add_pure(1.0);
        poor.max_epsilon = one.epsilon(poor.delta) * 1.01;
        cohort c;
        student_engine* a = c.add(relay, session, master, s, rich, 70);
        student_engine* b = c.add(relay, session, master, s, poor, 71);
        master.admit(a->sign_public(), a->agree_public());
        master.admit(b->sign_public(), b->agree_public());
        long long now = 1000;
        drive(master, c, now, 20000, [] {});
        const std::vector<round_record>& h = master.history();
        check(master.finished() && b->stopped() && b->end_reason() == "privacy_budget" && master.members() == 1 &&
              h.size() == 6 && h[0].updates == 2 && h[1].updates == 1 && a->stopped() && a->state() == master.state(),
            "a student out of budget leaves the session and the others go on");
    }

    void kept_directions_only()
    {
        memory_relay relay;
        const std::string session = new_identifier();
        session_settings s = base_settings();
        s.rounds = 20;
        master_engine master(relay, session, layout_of(), initial_state(), s);
        student_privacy p;
        p.local_data = false;
        cohort c;
        for (int k = 0; k < 2; ++k)
        {
            student_engine* st = c.add(relay, session, master, s, p, 80 + k);
            master.admit(st->sign_public(), st->agree_public());
        }
        long long now = 1000;
        drive(master, c, now, 40000, [] {});
        const size_t objects = relay.objects(session);
        std::printf("     %zu objects on the relay after %zu rounds\n", objects, master.history().size());
        check(master.finished() && objects <= kept_directions + 1 && all_with_master(c, master),
            "the relay keeps the directions of the last rounds only");
    }
}

int main()
{
    try
    {
        curvature_read();
        update_deposit();
        epoch_message();
        acceptance();
        join_after_epoch();
        replayed_subscription();
        departures();
        large_cohort();
        quorum_wait();
        master_away();
        object_of_the_master();
        refused_flood();
        late_student();
        master_waits_for_room();
        master_frees_its_room();
        broken_student();
        stuck_member();
        budget();
        kept_directions_only();
        outbox_under_saturation();
        outbox_member_runs();
        room_asked_at_its_pause();
        cohort_of_rounds();
        cohort_of_the_room();
        update_waits_for_room();
        update_expires();
        update_expires(2);
        reports_under_saturation();
        boxes_acknowledged();
        missed_rounds();
        pacing_of_runners();
        ending_conditions();
        empty_days_end();
        student_bounds();
    }
    catch (const std::exception& e)
    {
        check(false, std::string("unexpected exception: ") + e.what());
    }
    std::printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
