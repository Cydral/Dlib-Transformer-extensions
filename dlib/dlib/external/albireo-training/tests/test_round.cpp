// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    Checks the federated round of the core in one process:
        test_round
    A master and three students, each on a text of its own, train a small form of the Cygnus
    network (grouped queries and a mixture of experts) through a relay in memory, every message
    signed and sealed, every update and direction an object sealed in chunks. The loss the
    students measure at the state of each round goes down, every student ends with the state of
    the master to the last bit, and the relay never holds a byte of their texts. A key that is no
    member, a message sealed with another key, a replayed decision and an update on another state
    are each refused, and the rounds go on without them. The method of the plain mean, which
    evaluates no step, takes the same path through the decision alone.
    Students on the documents of their computer send neither loss nor curvature, only clipped
    updates and votes, and stop at the bound of their privacy budget. A rogue master that sends a
    second state, an evaluation without training, another number of local steps or of step
    lengths, or a second evaluation of a round gets no answer to any of them.
*/

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>

#include <dlib/dnn.h>
#include <dlib/tokenizer/bpe_tokenizer.h>

#include "../../albireo/host/crypto.h"
#include "../core/keys.h"
#include "../core/round.h"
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

    // A small form of Cygnus: bytes, two blocks of width 32, four query heads on two, two experts.
    struct run_result
    {
        std::vector<round_record> history;
        bool finished = false;
        std::vector<std::string> end_reasons;
        size_t members = 0;
        bool same_state = true;
        size_t student_refusals = 0;
        size_t master_refusals = 0;
        bool text_in_relay = false;
    };

    // A relay that also lets the test play an intruder.
    run_result run(consolidation_method method, long long rounds, bool attack, const student_privacy& privacy,
        std::vector<double>* spent = nullptr)
    {
        memory_relay relay;
        const std::string session = new_identifier();
        session_settings settings;
        settings.consolidation.method = method;
        if (method != consolidation_method::curvature_consensus)
            settings.consolidation.step_multipliers.clear();
        settings.uplink.bits = 8;
        settings.uplink.keep_fraction = 1;
        settings.downlink.bits = 8;
        settings.downlink.keep_fraction = 1;
        settings.inner_steps = 6;
        settings.rounds = rounds;
        // These sessions run their rounds to the end, or wait for their quorum.
        settings.stop.plateau_rounds = 0;
        settings.stop.rejected_rounds = 0;
        settings.stop.divergence_rounds = 0;
        settings.stop.empty_days = 0;
        settings.stop.quorum_days = 0;

        std::vector<std::unique_ptr<cygnus_student>> models;
        for (int k = 0; k < 3; ++k)
            models.emplace_back(new cygnus_student(texts[k], 11 + k));
        // Every replica starts from the state of the master, whatever the students initialized.
        std::vector<float> initial;
        cygnus_student seed_model(texts[0], 99);
        seed_model.get_parameters(initial);
        master_engine master(relay, session, seed_model.layout(), initial, settings);
        std::vector<std::unique_ptr<student_engine>> students;
        for (int k = 0; k < 3; ++k)
        {
            students.emplace_back(new student_engine(relay, session, master.sign_public(), master.agree_public(),
                *models[static_cast<size_t>(k)], settings, privacy, 5 + k));
            master.admit(students.back()->sign_public(), students.back()->agree_public());
        }

        const key_pair intruder = key_pair::generate();
        long long now = 1000;
        size_t replayed = 0;
        std::string first_decision;
        for (int iteration = 0; iteration < 100000 && !master.finished(); ++iteration)
        {
            bool moved = master.step(now);
            for (auto& s : students)
                moved = s->step(now) || moved;
            if (attack && iteration == 3)
            {
                // An update from a key that is no member, sealed for the master as a member would.
                envelope e;
                e.session = session;
                e.type = "evaluation";
                e.epoch = 1;
                e.seq = 1;
                e.from = intruder.key_id();
                e.to = key_id_of(master.sign_public());
                e.time = now;
                e.body = json::object();
                e.body["round"] = 0;
                e.body["losses"] = json::array();
                e.body["losses"].push_back(0.0);
                relay.deposit(session, "master", seal_for_key(sign_envelope(e, intruder), master.agree_public(),
                    session));
                // A message on the box of the members sealed with a key of its own.
                e.type = "decision";
                e.to = "*";
                e.body = json::object();
                e.body["round"] = 0;
                e.body["accepted"] = true;
                e.body["step"] = 1.0;
                e.body["trust"] = 0.0;
                e.body["digest"] = "0000000000000000";
                relay.deposit(session, "all",
                    seal_for_session(sign_envelope(e, intruder), session, 1, random_bytes(32)));
            }
            if (attack && first_decision.empty())
            {
                // The first decision of the master, replayed later.
                const auto all = relay.collect(session, "all", 0);
                if (all.size() >= 3)
                    first_decision = all[2].second;
            }
            if (attack && replayed == 0 && master.history().size() == 3 && !first_decision.empty())
            {
                relay.deposit(session, "all", first_decision);
                replayed = 1;
            }
            if (!moved)
                now += 60;
        }
        run_result r;
        r.finished = master.finished();
        r.members = master.members();
        r.history = master.history();
        for (auto& s : students)
        {
            r.same_state = r.same_state && s->state() == master.state();
            r.student_refusals += s->refusals().size();
            r.end_reasons.push_back(s->end_reason());
        }
        r.master_refusals = master.refusals().size();
        if (spent)
            for (auto& s : students)
                spent->push_back(s->exhausted() ? -s->epsilon_spent() : s->epsilon_spent());
        if (std::getenv("TEST_ROUND_VERBOSE"))
        {
            for (const std::string& why : master.refusals())
                std::printf("     master refused: %s\n", why.c_str());
            for (auto& s : students)
                for (const std::string& why : s->refusals())
                    std::printf("     student refused: %s\n", why.c_str());
        }
        // The texts never reach the relay: every blob is sealed.
        const auto all = relay.collect(session, "all", 0);
        const auto up = relay.collect(session, "master", 0);
        for (int k = 0; k < 3; ++k)
            for (const auto& b : all)
                r.text_in_relay = r.text_in_relay || b.second.find("summer") != std::string::npos;
        for (const auto& b : up)
            r.text_in_relay = r.text_in_relay || b.second.find("summer") != std::string::npos ||
                b.second.find("\"update\"") != std::string::npos;
        return r;
    }

    // Students that enter and leave a session of an organization through their requests.
    void subscriptions()
    {
        memory_relay relay;
        const std::string session = new_identifier();
        const organization_keys org = derive_organization_keys(random_bytes(32));
        const organization_keys other = derive_organization_keys(random_bytes(32));
        session_settings settings;
        settings.uplink.bits = 8;
        settings.uplink.keep_fraction = 1;
        settings.downlink.bits = 8;
        settings.downlink.keep_fraction = 1;
        settings.inner_steps = 4;
        settings.rounds = 6;
        settings.min_students = 2;
        settings.round_seconds = 600;
        std::vector<float> initial;
        cygnus_student seed_model(texts[0], 99);
        seed_model.get_parameters(initial);
        master_engine master(relay, session, seed_model.layout(), initial, settings);
        subscription_rules rules;
        rules.proof_key = org.proof_key;
        rules.min_memory_mb = 1024;
        master.set_subscription_rules(rules);

        // The description opens with the key of the organization only, a public one without key.
        session_description d;
        d.title = "Session of the test";
        const std::string stored = master.description(d, org.description_key);
        const envelope desc = open_description(stored, org.description_key, session);
        check(desc.session == session && base64_decode(desc.body["keys"]["sign"].as_string()) == master.sign_public() &&
              base64_decode(desc.body["keys"]["agree"].as_string()) == master.agree_public() &&
              desc.body["visibility"].as_string() == "organization",
            "the description gives the keys of the master to its organization");
        bool closed = false;
        try { open_description(stored, other.description_key, session); }
        catch (const schema_error&) { closed = true; }
        std::string altered = stored;
        altered[altered.size() / 2] ^= 1;
        bool refused = false;
        try { open_description(altered, org.description_key, session); }
        catch (const schema_error&) { refused = true; }
        const envelope open = open_description(master.description(d, std::string()), std::string(), session);
        bool elsewhere = false;
        try { open_description(stored, org.description_key, new_identifier()); }
        catch (const schema_error&) { elsewhere = true; }
        check(closed && refused && elsewhere && open.body["visibility"].as_string() == "public",
            "another organization opens nothing, an altered description or one served for another session is "
            "refused, a public one opens without key");
        // A student reads from the description the settings it needs, as the master set them.
        const session_settings read = session_settings::from_description(desc.body);
        check(read.inner_steps == settings.inner_steps && read.rounds == settings.rounds &&
              read.min_students == settings.min_students && read.round_seconds == settings.round_seconds &&
              read.uplink.bits == 8 && read.uplink.keep_fraction == 1 && read.downlink.bits == 8 &&
              read.clip_norm == settings.clip_norm && read.curvature_every == settings.curvature_every &&
              read.consolidation.step_multipliers == settings.consolidation.step_multipliers &&
              read.stop.empty_days == settings.stop.empty_days &&
              read.stop.plateau_rounds == settings.stop.plateau_rounds,
            "a student reads the settings of the session from its description");

        student_privacy privacy;
        privacy.local_data = false;
        std::vector<std::unique_ptr<cygnus_student>> models;
        std::vector<std::unique_ptr<student_engine>> students;
        const auto add = [&](int k) {
            models.emplace_back(new cygnus_student(texts[k % 3], 11 + k));
            students.emplace_back(new student_engine(relay, session, master.sign_public(), master.agree_public(),
                *models.back(), settings, privacy, 5 + k));
            return students.back().get();
        };
        subscription_offer offer;
        offer.memory_mb = 4096;
        offer.tokens_per_second = 100;
        student_engine* first = add(0);
        student_engine* second = add(1);
        student_engine* outsider = add(2);
        student_engine* weak = add(2);
        student_engine* late = add(2);
        first->subscribe(offer, org.proof_key);
        second->subscribe(offer, org.proof_key);
        outsider->subscribe(offer, other.proof_key);
        subscription_offer small = offer;
        small.memory_mb = 512;
        weak->subscribe(small, org.proof_key);
        // A proof of the organization made for another session.
        {
            const key_pair k = key_pair::generate();
            envelope e;
            e.session = session;
            e.type = "subscribe";
            e.seq = 1;
            e.to = master.key_id();
            e.time = 1000;
            e.body = json::object();
            e.body["sign"] = base64_encode(k.public_der());
            e.body["agree"] = base64_encode(key_pair::generate().public_der());
            e.body["hardware"] = json::object();
            e.body["hardware"]["memory_mb"] = 4096;
            e.body["hardware"]["gpu_mb"] = 0;
            e.body["hardware"]["tokens_per_second"] = 100.0;
            e.body["volumes"] = json::object();
            e.body["volumes"]["documents"] = 0;
            e.body["volumes"]["tokens"] = 0;
            e.body["proof"] = membership_proof(org.proof_key, new_identifier(), master.key_id(), k.key_id());
            relay.deposit(session, "master", seal_for_key(sign_envelope(e, k), master.agree_public(), session));
        }

        long long now = 1000;
        bool late_sent = false, left = false;
        for (int iteration = 0; iteration < 100000 && !master.finished(); ++iteration)
        {
            bool moved = master.step(now);
            for (auto& s : students)
                moved = s->step(now) || moved;
            if (!late_sent && master.history().size() >= 2)
            {
                late->subscribe(offer, org.proof_key);
                late_sent = true;
            }
            if (!left && master.history().size() >= 4)
            {
                second->unsubscribe("student_left");
                left = true;
            }
            if (!moved)
                now += 60;
        }
        size_t without_proof = 0;
        for (const std::string& why : master.refusals())
            without_proof += why.find("without the proof") != std::string::npos ? 1 : 0;
        check(master.finished() && master.history().size() == 6, "the session of the organization runs its rounds");
        check(without_proof == 2 && !outsider->accepted() && !outsider->stopped(),
            "a request without the proof of the organization, or with the proof of another session, gets no answer");
        check(weak->stopped() && weak->end_reason() == "excluded" && !weak->accepted(),
            "a request below the requirements is declined");
        check(first->state() == master.state() && late->state() == master.state() && late->accepted(),
            "the student that joined late ends with the state of the master, to the last bit");
        bool joined_late = master.history()[2].updates == 3 && master.history()[1].updates == 2;
        check(joined_late, "the late student contributes from the round that follows its request");
        check(second->stopped() && second->end_reason() == "student_left" && master.members() == 2 &&
              master.history()[4].updates == 2,
            "the student that leaves is no member any more, the others go on");
        // The members that stay receive the content key of the new epoch in their own boxes, a copy wrapped
        // for each of them: they read and acknowledge it, their boxes end empty, and they follow the rounds
        // of the new epoch to the end, which the one that left follows none of.
        const size_t own_first = relay.collect(session, "s." + first->key_id(), 0).size();
        const size_t own_second = relay.collect(session, "s." + second->key_id(), 0).size();
        const size_t own_late = relay.collect(session, "s." + late->key_id(), 0).size();
        check(own_first == 0 && own_late == 0 && own_second == 0 && second->state() != master.state() &&
              first->state() == master.state(),
            "a new epoch reaches the members that stay only, each in its own box, read and acknowledged");

        check(first->stopped() && first->end_reason() == "objective_reached" && late->stopped(),
            "the members stop when the master closes the session at its last round");

        // A master that decides on each request: one accepted, one declined, then the accepted one excluded.
        memory_relay relay2;
        const std::string session2 = new_identifier();
        session_settings two = settings;
        two.min_students = 1;
        two.rounds = 3;
        master_engine judge(relay2, session2, seed_model.layout(), initial, two);
        subscription_rules manual;
        manual.automatic = false;
        judge.set_subscription_rules(manual);
        cygnus_student m1(texts[0], 31), m2(texts[1], 32);
        student_engine s1(relay2, session2, judge.sign_public(), judge.agree_public(), m1, two, privacy, 41);
        student_engine s2(relay2, session2, judge.sign_public(), judge.agree_public(), m2, two, privacy, 42);
        s1.subscribe(offer, std::string());
        s2.subscribe(offer, std::string());
        judge.step(now);
        check(judge.pending().size() == 2 && judge.members() == 0 && judge.history().empty(),
            "the requests wait for the decision of the master");
        check(judge.accept(s1.key_id()) && judge.decline(s2.key_id()) && !judge.accept(s2.key_id()),
            "the master accepts one request and declines the other");
        bool excluded = false;
        for (int iteration = 0; iteration < 100000 && !judge.finished(); ++iteration)
        {
            bool moved = judge.step(now);
            moved = s1.step(now) || moved;
            moved = s2.step(now) || moved;
            if (!excluded && judge.history().size() == 2)
            {
                excluded = judge.exclude(s1.key_id(), "harmful_updates");
                for (int k = 0; k < 50; ++k)
                {
                    judge.step(now);
                    s1.step(now);
                    now += 700;
                }
                break;
            }
            if (!moved)
                now += 60;
        }
        check(s2.stopped() && s2.end_reason() == "excluded" && !s2.accepted(), "the declined student is told so");
        check(excluded && s1.stopped() && s1.end_reason() == "harmful_updates" && judge.members() == 0 &&
              judge.history().size() == 2 && !judge.finished(),
            "the excluded student stops, and the session waits for its quorum");

        // A dissolution reaches the members at once; a master silent for the length of the lease loses them.
        for (int silent = 0; silent < 2; ++silent)
        {
            memory_relay relay3;
            const std::string session3 = new_identifier();
            master_engine short_master(relay3, session3, seed_model.layout(), initial, two);
            cygnus_student m3(texts[2], 33);
            student_engine s3(relay3, session3, short_master.sign_public(), short_master.agree_public(), m3, two,
                privacy, 43);
            short_master.admit(s3.sign_public(), s3.agree_public());
            long long t = 5000;
            for (int iteration = 0; iteration < 1000 && short_master.history().size() < 2; ++iteration)
            {
                // Both engines step at each iteration, whatever the master did.
                const bool master_moved = short_master.step(t);
                const bool student_moved = s3.step(t);
                const bool moved = master_moved || student_moved;
                if (!moved)
                    t += 60;
            }
            if (silent)
            {
                // The master stops sending anything; its lease is renewed no more.
                s3.step(t + (lease_days - 1) * 86400);
                const bool kept = !s3.stopped();
                s3.step(t + (lease_days + 1) * 86400);
                check(kept && s3.stopped() && s3.end_reason() == "lease_expired",
                    "a member that hears nothing of its master for the length of the lease stops");
            }
            else
            {
                short_master.dissolve();
                s3.step(t);
                check(short_master.finished() && s3.stopped() && s3.end_reason() == "master_stopped",
                    "the dissolution of the session stops its members");
            }
        }
    }

    // A relay whose chunks fail now and then, as a network does: the engines read their messages again.
    class flaky_relay : public memory_relay
    {
    public:
        bool get_chunk(const std::string& session, const std::string& object_id, size_t index,
            std::string& bytes) override
        {
            if (++calls_ % 5 == 0)
                throw relay_unavailable("the relay does not answer");
            return memory_relay::get_chunk(session, object_id, index, bytes);
        }
        size_t calls() const { return calls_; }

    private:
        size_t calls_ = 0;
    };

    // A relay whose room for the objects of the members runs out while tight is set.
    class tight_relay : public memory_relay
    {
    public:
        relay_space space(const std::string& session) override
        {
            relay_space out = memory_relay::space(session);
            if (tight)
                out.members = 0;
            return out;
        }
        bool tight = false;
    };

    // A cohort gone silent holds no one out of the session: the student that subscribes meanwhile, as a
    // computer whose checkpoint was lost subscribes again, is admitted at the next extension of the round,
    // contributes to it, and the session goes on with it to its last round. With a relay out of room at that
    // extension, the cohort is drawn within the other bounds of the session (max_cohort, 0 for none), and the
    // round takes the updates of the cohort it published.
    void silent_cohort(bool tight, long long max_cohort = 0)
    {
        tight_relay relay;
        const std::string session = new_identifier();
        session_settings settings;
        settings.uplink.bits = 8;
        settings.uplink.keep_fraction = 1;
        settings.downlink.bits = 8;
        settings.downlink.keep_fraction = 1;
        settings.inner_steps = 4;
        settings.rounds = 3;
        settings.min_students = 1;
        settings.round_seconds = 600;
        settings.max_cohort = max_cohort;
        std::vector<float> initial;
        cygnus_student seed_model(texts[0], 99);
        seed_model.get_parameters(initial);
        master_engine master(relay, session, seed_model.layout(), initial, settings);
        student_privacy privacy;
        privacy.local_data = false;
        subscription_offer offer;
        offer.memory_mb = 4096;
        offer.tokens_per_second = 100;
        // The first student subscribes and is never heard again: its engine is gone.
        cygnus_student lost_model(texts[0], 21), again_model(texts[1], 22);
        student_engine lost(relay, session, master.sign_public(), master.agree_public(), lost_model, settings,
            privacy, 7);
        lost.subscribe(offer, std::string());
        student_engine again(relay, session, master.sign_public(), master.agree_public(), again_model, settings,
            privacy, 8);
        long long now = 1000;
        bool sent = false;
        for (int iteration = 0; iteration < 20000 && !master.finished(); ++iteration)
        {
            bool moved = master.step(now);
            // The other student subscribes once the round runs with the silent cohort; the room of the relay comes
            // back once it is admitted.
            if (!sent && master.members() == 1 && !master.history().empty())
            {
                again.subscribe(offer, std::string());
                sent = true;
                relay.tight = tight;
            }
            if (relay.tight && master.members() == 2)
                relay.tight = false;
            if (sent)
                moved = again.step(now) || moved;
            if (!moved)
                now += 60;
        }
        size_t outside = 0;
        for (const std::string& why : master.refusals())
            outside += why.find("outside the cohort") != std::string::npos ? 1 : 0;
        check(sent && master.finished() && master.history().size() == 3 && master.history()[0].extensions >= 1 &&
              master.history()[0].updates == 1 && again.accepted() && again.state() == master.state() && outside == 0,
            max_cohort > 0 ? "with a cohort of one member at most, drawn without room, the round takes its cohort" :
            tight ? "with the relay out of room at that extension, the round takes the update of that student" :
                "a student that subscribes while the cohort is silent joins at the next extension of the round");
    }

    // A relay without room at the extension of a round: the draw stays within the cohort the round published. A
    // round announced to one member takes one update, whichever member the draws name, the students admitted at
    // its extension included.
    void bounded_extension()
    {
        tight_relay relay;
        const std::string session = new_identifier();
        session_settings settings;
        settings.uplink.bits = 8;
        settings.uplink.keep_fraction = 1;
        settings.downlink.bits = 8;
        settings.downlink.keep_fraction = 1;
        settings.inner_steps = 4;
        settings.rounds = 3;
        settings.min_students = 1;
        settings.round_seconds = 600;
        std::vector<float> initial;
        cygnus_student seed_model(texts[0], 99);
        seed_model.get_parameters(initial);
        master_engine master(relay, session, seed_model.layout(), initial, settings);
        student_privacy privacy;
        privacy.local_data = false;
        subscription_offer offer;
        offer.memory_mb = 4096;
        offer.tokens_per_second = 100;
        // The first student is never heard; two others subscribe once the round runs, and the relay has no room
        // until the round takes an update.
        cygnus_student silent_model(texts[0], 41), first_model(texts[1], 42), second_model(texts[2], 43);
        student_engine silent(relay, session, master.sign_public(), master.agree_public(), silent_model, settings,
            privacy, 7);
        student_engine first(relay, session, master.sign_public(), master.agree_public(), first_model, settings,
            privacy, 8);
        student_engine second(relay, session, master.sign_public(), master.agree_public(), second_model, settings,
            privacy, 9);
        silent.subscribe(offer, std::string());
        long long now = 1000;
        bool sent = false;
        for (int iteration = 0; iteration < 40000 && !master.finished(); ++iteration)
        {
            bool moved = master.step(now);
            if (!sent && master.members() == 1 && !master.history().empty())
            {
                first.subscribe(offer, std::string());
                second.subscribe(offer, std::string());
                sent = true;
                relay.tight = true;
            }
            if (relay.tight && master.history()[0].updates > 0)
                relay.tight = false;
            if (sent)
            {
                moved = first.step(now) || moved;
                moved = second.step(now) || moved;
            }
            if (!moved)
                now += 60;
        }
        size_t outside = 0;
        for (const std::string& why : master.refusals())
            outside += why.find("outside the cohort") != std::string::npos ? 1 : 0;
        check(sent && master.finished() && master.history().size() == 3 && master.history()[0].updates == 1 &&
              master.history()[0].extensions >= 1 && outside == 0,
            "without room at its extension, a round announced to one member takes one update (" +
            std::to_string(master.history().empty() ? 0 : master.history()[0].updates) + ")");
    }

    // A relay that keeps a copy of everything written to it, to look for a text in clear.
    class watching_relay : public memory_relay
    {
    public:
        long long deposit(const std::string& session, const std::string& box, const std::string& blob) override
        {
            written += blob;
            return memory_relay::deposit(session, box, blob);
        }
        void put_chunk(const std::string& session, const std::string& object_id, size_t index,
            const std::string& bytes) override
        {
            written += bytes;
            memory_relay::put_chunk(session, object_id, index, bytes);
        }
        std::string written;
    };

    // A public session on the data of its master: each student receives a share of its own, sealed for it, trains
    // on it alone, and the session reaches its last round; the relay holds none of the texts in clear.
    void master_data_session()
    {
        watching_relay relay;
        const std::string session = new_identifier();
        session_settings settings;
        settings.uplink.bits = 8;
        settings.uplink.keep_fraction = 1;
        settings.downlink.bits = 8;
        settings.downlink.keep_fraction = 1;
        settings.inner_steps = 4;
        settings.rounds = 4;
        settings.min_students = 2;
        settings.round_seconds = 600;
        std::vector<float> initial;
        cygnus_student seed_model(texts[0], 99);
        seed_model.get_parameters(initial);
        master_engine master(relay, session, seed_model.layout(), initial, settings);
        // The documents of the master: the three texts, the first twice as long, in two shares of close sizes.
        std::vector<std::string> documents = {std::string(texts[0]) + " " + texts[0], texts[1], texts[2]};
        const std::vector<std::vector<std::string>> shares = split_documents(documents, 2);
        check(shares.size() == 2 && shares[0].size() == 1 && shares[1].size() == 2 &&
              split_documents(documents, 5).size() == 3 && split_documents(std::vector<std::string>(), 2).empty(),
            "the documents of the master go to shares of close sizes, none empty");
        master.set_data(shares);
        bool twice = false;
        try { master.set_data(shares); }
        catch (const std::logic_error&) { twice = true; }
        session_description d;
        d.title = "Session on the data of its master";
        const envelope desc = open_description(master.description(d, std::string()), std::string(), session);
        check(twice && desc.body["rules"]["master_data"].as_bool(false) && desc.body["data"]["shares"].as_int() == 2 &&
              desc.body["data"]["largest_mb"].as_int() == 1,
            "the description tells that the session brings its data, and the size of its largest share");

        student_privacy privacy;
        privacy.local_data = false;
        subscription_offer offer;
        offer.memory_mb = 4096;
        offer.tokens_per_second = 100;
        std::vector<std::unique_ptr<cygnus_student>> models;
        std::vector<std::unique_ptr<student_engine>> students;
        std::vector<std::string> received(3);
        for (int k = 0; k < 3; ++k)
        {
            // A model without a text of its own: the share of its master gives it one. The third student takes
            // no data of a master.
            models.emplace_back(new cygnus_student(std::string(), 11 + k));
            students.emplace_back(new student_engine(relay, session, master.sign_public(), master.agree_public(),
                *models.back(), seed_model.layout(), settings, privacy, 5 + k));
            cygnus_student& m = *models.back();
            students.back()->set_data_limit(k < 2 ? 1 << 20 : 0);
            students.back()->set_expects_data(true);
            students.back()->set_data_receiver([&m, &received, k](student_engine::documents_ptr share) {
                std::string text;
                for (const std::string& document : *share)
                    text += document + "\n";
                m.set_text(text);
                received[k] = text;
            });
            students.back()->subscribe(offer, std::string());
        }
        long long now = 1000;
        for (int iteration = 0; iteration < 100000 && !master.finished(); ++iteration)
        {
            bool moved = master.step(now);
            for (auto& s : students)
                moved = s->step(now) || moved;
            if (!moved)
                now += 60;
        }
        const std::vector<round_record>& h = master.history();
        bool both = h.size() == 4;
        for (const round_record& r : h)
            both = both && r.updates == 2;
        check(master.finished() && both && h.back().loss < h.front().loss,
            "the session runs its rounds on the shares, two updates in each, the loss going down");
        check(!received[0].empty() && !received[1].empty() && received[0] != received[1] && received[2].empty() &&
              (received[0] == shares[0][0] + "\n" || received[1] == shares[0][0] + "\n"),
            "each student receives a share of its own, and the one that takes no data of a master none");
        check(students[0]->state() == master.state() && students[1]->state() == master.state() &&
              students[0]->data() && students[0]->data_revision() == 1,
            "the students end with the state of the master and keep their share");
        check(relay.written.find("darling buds") == std::string::npos &&
              relay.written.find("marriage of true minds") == std::string::npos,
            "the relay holds none of the texts of the master in clear");
        // The checkpoints keep the shares: a master and a student restored hold what they held.
        memory_checkpoint_store master_store, student_store;
        master.checkpoint(master_store);
        students[0]->checkpoint(student_store);
        const std::unique_ptr<master_engine> master_again = master_engine::restore(relay, master_store);
        const std::unique_ptr<student_engine> student_again = student_engine::restore(relay, *models[0],
            student_store);
        check(master_again->data_shares() == 2 && student_again->data() &&
              *student_again->data() == *students[0]->data() && student_again->data_revision() == 1,
            "a master and a student restored from their checkpoints keep the shares of the data");
    }

    // The tokenizer of a session: the master gives it beside the state, the description names it, a student that
    // expects another one refuses the state, and the checkpoints keep it.
    void session_tokenizer()
    {
        watching_relay relay;
        const std::string session = new_identifier();
        session_settings settings;
        settings.inner_steps = 4;
        settings.rounds = 2;
        settings.min_students = 1;
        settings.round_seconds = 600;
        std::vector<float> initial;
        cygnus_student seed_model(texts[0], 99);
        seed_model.get_parameters(initial);
        master_engine master(relay, session, seed_model.layout(), initial, settings);
        dlib::bpe_tokenizer bpe;
        bpe.train(std::string(texts[0]) + "\n" + texts[1] + "\n" + texts[2], 320, 0, false);
        std::ostringstream out;
        serialize(bpe, out);
        const std::string serialized = out.str();
        master.set_tokenizer(serialized);
        bool twice = false;
        try { master.set_tokenizer(serialized); }
        catch (const std::logic_error&) { twice = true; }
        session_description d;
        d.title = "Session with a tokenizer";
        const envelope desc = open_description(master.description(d, std::string()), std::string(), session);
        const std::string digest = desc.body["tokenizer"]["digest"].as_string();
        check(twice && digest == sha256_hex(serialized) && desc.body["tokenizer"]["bytes"].as_int() ==
              static_cast<long long>(serialized.size()) && master.tokenizer_digest() == digest,
            "the description names the tokenizer of the session by its SHA-256 and its size");

        student_privacy privacy;
        subscription_offer offer;
        offer.memory_mb = 4096;
        offer.tokens_per_second = 100;
        std::vector<std::unique_ptr<cygnus_student>> models;
        std::vector<std::unique_ptr<student_engine>> students;
        std::vector<int> received(2, 0);
        for (int k = 0; k < 2; ++k)
        {
            models.emplace_back(new cygnus_student(texts[k], 21 + k));
            students.emplace_back(new student_engine(relay, session, master.sign_public(), master.agree_public(),
                *models.back(), seed_model.layout(), settings, privacy, 7 + k));
            // The second student expects another tokenizer than the one its master gives.
            students.back()->set_expected_tokenizer(k == 0 ? digest : std::string(64, '0'));
            students.back()->set_tokenizer_receiver([&received, k](student_engine::tokenizer_ptr) { ++received[k]; });
            students.back()->subscribe(offer, std::string());
        }
        long long now = 1000;
        for (int iteration = 0; iteration < 100000 && !master.finished(); ++iteration)
        {
            bool moved = master.step(now);
            for (auto& s : students)
                moved = s->step(now) || moved;
            if (!moved)
                now += 60;
        }
        bool refused = false;
        for (const std::string& r : students[1]->refusals())
            refused = refused || r.find("tokenizer other than") != std::string::npos;
        check(master.finished() && students[0]->tokenizer() && *students[0]->tokenizer() == serialized &&
              received[0] == 1 && students[0]->state() == master.state(),
            "a student receives the tokenizer beside the state, once, and ends with the state of the master");
        check(!students[1]->tokenizer() && received[1] == 0 && refused,
            "a student that expects another tokenizer refuses the state that brings this one");
        check(relay.written.find(serialized.substr(0, 64)) == std::string::npos,
            "the relay holds the tokenizer sealed");
        memory_checkpoint_store master_store, student_store;
        master.checkpoint(master_store);
        students[0]->checkpoint(student_store);
        const std::unique_ptr<master_engine> master_again = master_engine::restore(relay, master_store);
        const std::unique_ptr<student_engine> student_again = student_engine::restore(relay, *models[0],
            student_store);
        check(master_again->tokenizer_digest() == digest && student_again->tokenizer() &&
              *student_again->tokenizer() == serialized,
            "a master and a student restored from their checkpoints keep the tokenizer of the session");
    }

    void flaky_network()
    {
        flaky_relay relay;
        const std::string session = new_identifier();
        session_settings settings;
        settings.uplink.bits = 8;
        settings.uplink.keep_fraction = 1;
        settings.downlink.bits = 8;
        settings.downlink.keep_fraction = 1;
        settings.inner_steps = 4;
        settings.rounds = 4;
        std::vector<float> initial;
        cygnus_student seed_model(texts[0], 99);
        seed_model.get_parameters(initial);
        master_engine master(relay, session, seed_model.layout(), initial, settings);
        student_privacy privacy;
        privacy.local_data = false;
        cygnus_student m1(texts[0], 21), m2(texts[1], 22);
        student_engine s1(relay, session, master.sign_public(), master.agree_public(), m1, settings, privacy, 51);
        student_engine s2(relay, session, master.sign_public(), master.agree_public(), m2, settings, privacy, 52);
        master.admit(s1.sign_public(), s1.agree_public());
        master.admit(s2.sign_public(), s2.agree_public());
        size_t failures_met = 0;
        long long now = 1000;
        for (int iteration = 0; iteration < 100000 && !master.finished(); ++iteration)
        {
            bool moved = false;
            for (int k = 0; k < 3; ++k)
            {
                try
                {
                    moved = (k == 0 ? master.step(now) : k == 1 ? s1.step(now) : s2.step(now)) || moved;
                }
                catch (const relay_unavailable&)
                {
                    ++failures_met;
                    moved = true;
                }
            }
            if (!moved)
                now += 60;
        }
        bool complete = master.finished() && master.history().size() == 4;
        for (const round_record& r : master.history())
            complete = complete && r.updates == 2 && r.evaluations == 2;
        check(complete && failures_met > 3 && s1.state() == master.state() && s2.state() == master.state() &&
              s1.refusals().empty() && s2.refusals().empty() && master.refusals().empty(),
            "the failures of the network lose no message: every update and evaluation arrives");
    }

    std::string digest_of(const std::vector<float>& v)
    {
        const dlib::uint64 d = dlib::parameter_digest(v);
        std::string bytes(8, '\0');
        for (int i = 0; i < 8; ++i)
            bytes[i] = static_cast<char>((d >> (56 - 8 * i)) & 0xff);
        return to_hex(bytes);
    }

    // A master that tries to query a student on its data, message by message.
    void rogue_master(bool steps_off)
    {
        memory_relay relay;
        const std::string session = new_identifier();
        session_settings settings;
        settings.inner_steps = 6;
        if (steps_off)
            settings.consolidation.step_multipliers.clear();
        cygnus_student model(texts[0], 21);
        student_privacy privacy;   // the documents of its computer, without bound
        const key_pair sign = key_pair::generate(), agree = key_pair::generate();
        student_engine student(relay, session, sign.public_der(), agree.public_der(), model, settings, privacy, 3);
        const std::string content = random_bytes(32);
        long long seq = 0;
        auto publish = [&](const std::string& type, const json& body) {
            envelope e;
            e.session = session;
            e.type = type;
            e.epoch = 1;
            e.seq = ++seq;
            e.to = "*";
            e.time = 1000;
            e.body = body;
            relay.deposit(session, "all", seal_for_session(sign_envelope(e, sign), session, 1, content));
        };
        auto object = [&](const std::string& kind, const std::string& data) {
            const std::string id = new_identifier();
            const sealed_object so = seal_object(data, kind, id, object_key_for(content, id));
            for (size_t i = 0; i < so.chunks.size(); ++i)
                relay.put_chunk(session, id, i, so.chunks[i]);
            return so.manifest.to_json();
        };
        long long read_up_to = 0;
        auto answers = [&]() {
            std::vector<envelope> out;
            for (const auto& b : relay.collect(session, "master", read_up_to))
            {
                read_up_to = b.first;
                out.push_back(open_signed(open_for_key(b.second, agree, session), student.sign_public()));
            }
            return out;
        };

        // Acceptance and the state of the session, in the box of the student.
        auto to_student = [&](const std::string& type, const json& body) {
            envelope a;
            a.session = session;
            a.type = type;
            a.epoch = 1;
            a.seq = ++seq;
            a.to = student.key_id();
            a.time = 1000;
            a.body = body;
            relay.deposit(session, "s." + student.key_id(), seal_for_key(sign_envelope(a, sign),
                student.agree_public(), session));
        };
        json accepted = json::object();
        accepted["student"] = student.key_id();
        accepted["epoch"] = 1;
        accepted["key"] = base64_encode(wrap_for(student.agree_public(), content, "content\n" + session));
        to_student("acceptance", accepted);
        std::vector<float> state;
        model.get_parameters(state);
        std::string bytes(state.size() * sizeof(float), '\0');
        std::memcpy(&bytes[0], state.data(), bytes.size());
        json body = json::object();
        body["round"] = 0;
        body["digest"] = digest_of(state);
        body["object"] = object("state", bytes);
        to_student("state", body);
        student.step(1000);
        check(student.state() == state, "the rogue master sets the first state");

        // An evaluation before any training, then a training with other local steps.
        auto round_body = [&](long long inner) {
            json b = json::object();
            b["round"] = 0;
            b["digest"] = digest_of(state);
            b["inner_steps"] = inner;
            b["deadline"] = 5000;
            return b;
        };
        std::vector<float> direction(state.size(), 0.0f);
        direction[0] = 1.0f;   // a direction on one coordinate, the shape of a query
        dlib::delta_encoder enc(settings.downlink);
        dlib::compressed_delta packed;
        enc.encode(model.layout(), direction, packed);
        std::ostringstream sout;
        dlib::serialize(packed, sout);
        json evaluate = round_body(6);
        evaluate["direction"] = object("delta", sout.str());
        evaluate["steps"] = json::array();
        for (double m : settings.consolidation.step_multipliers)
            evaluate["steps"].push_back(m);
        evaluate["trust"] = 0.0;
        if (steps_off)
        {
            // A session that evaluates no step: the student trains and never votes.
            publish("round", round_body(6));
            student.step(1001);
            const size_t updates = answers().size();
            publish("round", evaluate);
            student.step(1002);
            bool refused = false;
            for (const auto& r : student.refusals())
                refused = refused || r.find("evaluates no step") != std::string::npos;
            check(updates == 1 && answers().empty() && refused,
                "in a session without step lengths, an evaluation gets no answer");
            return;
        }
        publish("round", evaluate);
        publish("round", round_body(1));
        student.step(1001);
        check(answers().empty() && student.refusals().size() == 2,
            "no evaluation before training, no training with other local steps");

        // The training of the round: an update without loss and without curvature.
        publish("round", round_body(6));
        student.step(1002);
        std::vector<envelope> got = answers();
        check(got.size() == 1 && got[0].type == "update" && !got[0].body.contains("loss") &&
              !got[0].body.contains("curvature") && !got[0].body.contains("weight"),
            "on local documents an update carries neither weight, loss nor curvature");
        publish("round", round_body(6));
        student.step(1003);
        check(answers().empty(), "a round is trained once");

        // A second state, an evaluation of other step lengths, then the evaluation: a vote alone.
        json second = json::object();
        second["round"] = 0;
        second["digest"] = digest_of(direction);
        second["object"] = object("state", std::string(state.size() * sizeof(float), '\0'));
        to_student("state", second);
        json odd = evaluate;
        odd["steps"].push_back(4.0);
        publish("round", odd);
        publish("round", evaluate);
        publish("round", evaluate);
        student.step(1004);
        got = answers();
        check(got.size() == 1 && got[0].type == "evaluation" && got[0].body.contains("vote") &&
              !got[0].body.contains("losses"), "one evaluation per round, a vote without losses");
        check(student.state() == state, "the second state is refused");
        bool reasons = true;
        for (const char* why : {"only before its first round", "another number of step lengths",
                                "second evaluation"})
        {
            bool found = false;
            for (const auto& r : student.refusals())
                found = found || r.find(why) != std::string::npos;
            reasons = reasons && found;
        }
        check(reasons, "each query is refused with its reason");
    }
}

int main()
{
    try
    {
        student_privacy master_data;
        master_data.local_data = false;
        const run_result cc = run(consolidation_method::curvature_consensus, 8, true, master_data);
        size_t accepted = 0;
        for (const round_record& r : cc.history)
        {
            std::printf("     round %lld  loss %.4f  %s  step %.2f  updates %zu  evaluations %zu  refused %zu\n",
                r.round, r.loss, r.accepted ? "accepted" : "rejected", r.step, r.updates, r.evaluations, r.refused);
            accepted += r.accepted ? 1 : 0;
        }
        check(cc.finished && cc.history.size() == 8 && accepted >= 4, "the rounds take their steps");
        check(cc.history.back().loss < 0.85 * cc.history.front().loss,
            "the loss the students measure at the state of each round goes down");
        check(cc.same_state, "every student ends with the state of the master, to the last bit");
        check(cc.master_refusals >= 1, "the master refuses the key that is no member");
        check(cc.student_refusals >= 6, "the students refuse the foreign seal and the replayed decision");
        check(!cc.text_in_relay, "the relay holds no text and no readable envelope");
        for (const round_record& r : cc.history)
            if (r.updates != 3)
                check(false, "round " + std::to_string(r.round) + " missed an update");

        const run_result avg = run(consolidation_method::average, 4, false, master_data);
        check(avg.finished && avg.history.size() == 4 && avg.history.back().loss < avg.history.front().loss &&
            avg.same_state &&
            avg.student_refusals == 0 && avg.master_refusals == 0,
            "the plain mean takes its steps through the decision alone");

        // On the documents of their computers: votes, clipped updates, no loss and no curvature.
        const run_result local = run(consolidation_method::curvature_consensus, 4, false, student_privacy());
        size_t voted = 0;
        for (const round_record& r : local.history)
            voted += (r.updates == 3 && r.evaluations == 3 && r.loss == 0) ? 1 : 0;
        check(local.finished && voted == 4 && local.same_state && local.student_refusals == 0,
            "students on local documents vote and keep the state of the master");

        // A budget that holds two rounds: the students leave before the third, and the session waits for
        // its quorum.
        student_privacy bounded;
        bounded.noise_multiplier = 1.0;
        bounded.vote_epsilon = 1.0;
        dlib::privacy_accountant two, three;
        for (int k = 0; k < 2; ++k)
        {
            two.add_gaussian(1.0);
            two.add_pure(1.0);
        }
        three = two;
        three.add_gaussian(1.0);
        three.add_pure(1.0);
        bounded.max_epsilon = (two.epsilon(bounded.delta) + three.epsilon(bounded.delta)) / 2;
        std::vector<double> spent;
        const run_result budget = run(consolidation_method::curvature_consensus, 4, false, bounded, &spent);
        bool stopped = spent.size() == 3;
        for (double value : spent)
            stopped = stopped && value < 0 && std::abs(-value - two.epsilon(bounded.delta)) < 1e-9;
        for (const std::string& why : budget.end_reasons)
            stopped = stopped && why == "privacy_budget";
        // The round the students all left waits for its deadline before each extension: the time of the test holds
        // about 1700 deadlines of one hour, where a round extended at every step would count 100,000 extensions.
        check(stopped && !budget.finished && budget.members == 0 && budget.history.size() == 3 &&
              budget.history[1].updates == 3 && budget.history[2].updates == 0 && budget.same_state &&
              budget.history[2].extensions < 2000,
            "the students leave at the bound of their privacy budget and no round waits for them (" +
            std::to_string(budget.history.size()) + " rounds, " +
            std::to_string(budget.history.empty() ? 0 : budget.history.back().extensions) + " extensions, " +
            (budget.finished ? "finished" : "open") + ")");

        rogue_master(false);
        rogue_master(true);
        subscriptions();
        silent_cohort(false);
        silent_cohort(true);
        silent_cohort(true, 1);
        bounded_extension();
        master_data_session();
        session_tokenizer();
        flaky_network();
    }
    catch (const std::exception& e)
    {
        check(false, std::string("unexpected exception: ") + e.what());
    }
    std::printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
