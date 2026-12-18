// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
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
    updates and votes, and stop at the bound of their privacy budget, which goes on from what earlier
    sessions of the same schema spent. A rogue master that sends a
    second state, an evaluation without training, another number of local steps or of step
    lengths, or a second evaluation of a round gets no answer to any of them.
    Sessions of secure aggregation sum the updates of their survivors when students are away or drop
    out after their boxes, with and without noise; a student whose policy asks more noise than the
    limit of such a session leaves it, and a master describes none whose rules ask more of all.
*/

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <sstream>
#include <string>

#include <dlib/dnn.h>
#include <dlib/tokenizer/bpe_tokenizer.h>

#include "../../albireo/host/crypto.h"
#include "../core/checkpoint_store.h"
#include "../core/dialogue.h"
#include "../core/keys.h"
#include "../core/policy.h"
#include "../core/round.h"
#include "../core/wire.h"
#include "../common/version.h"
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

    void put_u32(std::string& out, uint32_t v)
    {
        for (int shift = 24; shift >= 0; shift -= 8)
            out += static_cast<char>((v >> shift) & 0xff);
    }

    // A message signed by signer whatever its envelope and its body, as a changed program could send it.
    std::string raw_signed(const key_pair& signer, const json& envelope_text)
    {
        const std::string text = envelope_text.dump();
        const std::string sig = signer.sign(text);
        std::string out = "ATS1";
        put_u32(out, static_cast<uint32_t>(text.size()));
        out += text;
        out += static_cast<char>((sig.size() >> 8) & 0xff);
        out += static_cast<char>(sig.size() & 0xff);
        out += sig;
        return out;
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
        std::vector<double>* spent = nullptr, double clip_quantile = 0, double clip_noise = 1,
        const std::string& prior_spending = std::string())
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
        // A session that moves its clipping norm: its students answer on it, noised on their documents.
        settings.clip_quantile = clip_quantile;
        settings.clip_noise = clip_noise;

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
            students.back()->set_prior_spending(prior_spending);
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

    // Students that enter and leave the session of their master through their requests.
    void subscriptions()
    {
        memory_relay relay;
        const std::string session = new_identifier();
        // The identity of the master of this infrastructure, and one of another infrastructure.
        const key_pair identity = key_pair::generate(), stranger = key_pair::generate();
        const identity_state pinned = follow_acts(fingerprint_of(identity.public_der()),
            std::vector<std::string>());
        const identity_state elsewhere_pinned = follow_acts(fingerprint_of(stranger.public_der()),
            std::vector<std::string>());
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
        master.set_identity(identity.private_pem());
        subscription_rules rules;
        rules.automatic = true;
        rules.min_memory_mb = 1024;
        master.set_subscription_rules(rules);

        /*
            The description carries the keys of the session and the identity that signed them: a student
            opens it against the fingerprint it pinned, and against nothing else.
        */
        session_description d;
        d.title = "Session of the test";
        const std::string stored = master.description(d);
        const envelope desc = open_description(stored, session, pinned);
        check(desc.session == session && base64_decode(desc.body["keys"]["sign"].as_string()) == master.sign_public() &&
              base64_decode(desc.body["keys"]["agree"].as_string()) == master.agree_public() &&
              fingerprint_of(base64_decode(desc.body["identity"]["key"].as_string())) == pinned.fingerprint,
            "the description gives the keys of the session, signed by the identity of its master");
        bool another = false;
        try { open_description(stored, session, elsewhere_pinned); }
        catch (const schema_error&) { another = true; }
        std::string altered = stored;
        altered[altered.size() / 2] ^= 1;
        bool refused = false;
        try { open_description(altered, session, pinned); }
        catch (const schema_error&) { refused = true; }
        bool elsewhere = false;
        try { open_description(stored, new_identifier(), pinned); }
        catch (const schema_error&) { elsewhere = true; }
        // A master that signs with another identity than the one this student pinned.
        const std::string theirs_session = new_identifier();
        master_engine impostor(relay, theirs_session, seed_model.layout(), initial, settings);
        impostor.set_identity(stranger.private_pem());
        bool forged = false;
        try { open_description(impostor.description(d), theirs_session, pinned); }
        catch (const schema_error&) { forged = true; }
        check(another && refused && elsewhere && forged,
            "a description of another identity, an altered one, one served for another session and one a "
            "stranger signed are each refused");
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
        student_engine* weak = add(2);
        student_engine* late = add(2);
        first->subscribe(offer);
        second->subscribe(offer);
        subscription_offer band = offer;
        band.memory_mb = 512;
        weak->subscribe(band);

        long long now = 1000;
        bool late_sent = false, left = false;
        for (int iteration = 0; iteration < 100000 && !master.finished(); ++iteration)
        {
            bool moved = master.step(now);
            for (auto& s : students)
                moved = s->step(now) || moved;
            if (!late_sent && master.history().size() >= 2)
            {
                late->subscribe(offer);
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
        check(master.finished() && master.history().size() == 6, "the session of the master runs its rounds");
        // The count of the updates a student seals, and the bytes of the last one and of its summary of curvature,
        // on the data of its master (0.12.0); a request declined seals none.
        check(first->upload_count() >= 6 && first->upload_round() >= 1 && first->upload_bytes() > 0 &&
              first->upload_curvature_bytes() > 0 && weak->upload_count() == 0 && weak->upload_round() == -1 &&
              weak->upload_bytes() == 0 && weak->upload_curvature_bytes() == 0,
            "a student counts the updates it seals and keeps the bytes of the last one and of its summary of "
            "curvature, a declined one none");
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
        s1.subscribe(offer);
        s2.subscribe(offer);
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

        /*
            A member whose program was changed sends its master messages that no program sends, signed by it: past
            max_member_faults within an hour, its master excludes it. Messages that only claim its key, signed by
            another, count against no one.
        */
        {
            memory_relay relay4;
            const std::string session4 = new_identifier();
            session_settings four = settings;
            four.min_students = 2;
            master_engine guard(relay4, session4, seed_model.layout(), initial, four);
            const key_pair rogue_sign = key_pair::generate(), rogue_agree = key_pair::generate();
            const key_pair forger = key_pair::generate();
            guard.admit(rogue_sign.public_der(), rogue_agree.public_der());
            long long t = 7000;
            guard.step(t);
            long long seq = 0;
            // Evaluations addressed to another recipient: a type members send, which their master never takes so.
            const auto send = [&](const key_pair& signer, int count) {
                for (int k = 0; k < count; ++k)
                {
                    envelope e;
                    e.session = session4;
                    e.type = "evaluation";
                    e.epoch = 1;
                    e.seq = ++seq;
                    e.from = rogue_sign.key_id();
                    e.to = forger.key_id();
                    e.time = t;
                    e.body = json::object();
                    e.body["round"] = 0;
                    e.body["losses"] = json::array();
                    e.body["losses"].push_back(0.0);
                    relay4.deposit(session4, "master", seal_for_key(sign_envelope(e, signer), guard.agree_public(),
                        session4));
                }
            };
            send(forger, 3 * max_member_faults);
            guard.step(t);
            const bool forged_kept = guard.members() == 1;
            send(rogue_sign, max_member_faults);
            guard.step(t);
            const bool kept = guard.members() == 1;
            // An hour later the count starts again: its bound is reached anew before the member goes.
            t += 3601;
            send(rogue_sign, max_member_faults);
            guard.step(t);
            const bool kept_later = guard.members() == 1;
            send(rogue_sign, 1);
            guard.step(t);
            bool said = false;
            for (const std::string& why : guard.refusals())
                said = said || why.find("excluded: more than") != std::string::npos;
            check(forged_kept && kept && kept_later && guard.members() == 0 && said,
                "a member that sends its master messages no program sends is excluded past its bound within an "
                "hour, and messages that only claim its key count against no one");
            // Raw messages signed by a member: a version of the protocol or a type of another program counts
            // against no one; a body out of its schema, or a message without a version, counts.
            memory_relay relay5;
            const std::string session5 = new_identifier();
            master_engine guard5(relay5, session5, seed_model.layout(), initial, four);
            guard5.admit(rogue_sign.public_der(), rogue_agree.public_der());
            guard5.step(t);
            long long seq5 = 0;
            // same: the relay brings one text again count times.
            const auto send_raw = [&](int count, long long protocol, const std::string& type, bool bad_body,
                bool same) {
                std::string text;
                for (int k = 0; k < count; ++k)
                {
                    if (!same || text.empty())
                    {
                        json e = json::object();
                        if (protocol >= 0)
                            e["v"] = protocol;
                        e["session"] = session5;
                        e["type"] = type;
                        e["epoch"] = 1;
                        e["seq"] = ++seq5;
                        e["from"] = rogue_sign.key_id();
                        e["to"] = key_id_of(guard5.sign_public());
                        e["time"] = t;
                        json body = json::object();
                        body["round"] = bad_body ? json("not a number") : json(0);
                        body["losses"] = json::array();
                        body["losses"].push_back(0.0);
                        e["body"] = body;
                        text = raw_signed(rogue_sign, e);
                    }
                    relay5.deposit(session5, "master", seal_for_key(text, guard5.agree_public(), session5));
                }
            };
            send_raw(2 * max_member_faults, ALBIREO_TRAINING_PROTOCOL + 1, "evaluation", false, false);
            send_raw(2 * max_member_faults, ALBIREO_TRAINING_PROTOCOL, "heartbeat", false, false);
            guard5.step(t);
            const bool other_kept = guard5.members() == 1;
            send_raw(2 * max_member_faults, ALBIREO_TRAINING_PROTOCOL, "evaluation", true, true);
            guard5.step(t);
            const bool again_kept = guard5.members() == 1;
            send_raw(max_member_faults / 2, -1, "evaluation", false, false);
            guard5.step(t);
            const bool unversioned_kept = guard5.members() == 1;
            send_raw(max_member_faults / 2, ALBIREO_TRAINING_PROTOCOL, "evaluation", true, false);
            guard5.step(t);
            check(other_kept && again_kept && unversioned_kept && guard5.members() == 0,
                "a version or a type of another program counts against no member; a body out of its schema, or a "
                "message without a version, counts, a text the relay brings again once");
        }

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

    /*
        The computers behind the requests, their departures and the pause. The durable identity of a
        computer signs the keys of each of its subscriptions, and the master lists the computer, under the
        name its administrator gave it, with each request; a computer that subscribes again takes the place
        of its former request, and a computer its administrator turned away is told so at once. A member
        asked to leave while its round waits for its update sends that update, which the round
        consolidates, then leaves and stops. A paused session opens no round until it resumes, and its
        checkpoint keeps the computers, the computers turned away and the pause.
    */
    void computers_and_departures()
    {
        memory_relay relay;
        const std::string session = new_identifier();
        session_settings settings;
        settings.uplink.bits = 8;
        settings.uplink.keep_fraction = 1;
        settings.downlink.bits = 8;
        settings.downlink.keep_fraction = 1;
        settings.inner_steps = 4;
        settings.rounds = 5;
        settings.min_students = 2;
        settings.round_seconds = 600;
        // A day without an update taken ends a session that runs; a pause of two days ends nothing.
        settings.stop.empty_days = 1;
        settings.stop.quorum_days = 0;
        std::vector<float> initial;
        cygnus_student seed_model(texts[0], 99);
        seed_model.get_parameters(initial);
        master_engine master(relay, session, seed_model.layout(), initial, settings);
        subscription_rules manual;
        manual.automatic = false;
        master.set_subscription_rules(manual);
        student_privacy privacy;
        privacy.local_data = false;

        const key_pair c1 = key_pair::generate(), c2 = key_pair::generate(), c3 = key_pair::generate();
        const key_pair turned_away = key_pair::generate(), late = key_pair::generate();
        master.bar(fingerprint_of(turned_away.public_der()));
        std::vector<std::unique_ptr<cygnus_student>> models;
        std::vector<std::unique_ptr<student_engine>> students;
        const auto add = [&](int k, const key_pair& computer, const std::string& name) {
            models.emplace_back(new cygnus_student(texts[k % 3], 51 + k));
            students.emplace_back(new student_engine(relay, session, master.sign_public(), master.agree_public(),
                *models.back(), settings, privacy, 61 + k));
            subscription_offer offer;
            offer.memory_mb = 4096;
            offer.identity_pem = computer.private_pem();
            offer.name = name;
            students.back()->subscribe(offer);
            return students.back().get();
        };
        add(0, c1, "PC-A");
        student_engine* b = add(1, c2, "PC-B");
        student_engine* a = add(0, c1, "PC-A");     // the same computer, its first key lost
        student_engine* c = add(2, c3, "PC-C");
        student_engine* away = add(1, turned_away, "PC-X");
        long long now = 1000;
        master.step(now);
        away->step(now);
        std::map<std::string, std::string> listed;
        for (const subscription_request& q : master.pending())
            listed[q.identity] = q.key_id + " " + q.name;
        check(listed.size() == 3 && listed[fingerprint_of(c1.public_der())] == a->key_id() + " PC-A" &&
              listed[fingerprint_of(c2.public_der())] == b->key_id() + " PC-B" &&
              listed[fingerprint_of(c3.public_der())] == c->key_id() + " PC-C",
            "each request names its computer, and a computer that subscribes again keeps one place");
        check(away->stopped() && away->end_reason() == "excluded" && !away->accepted(),
            "a computer its administrator turned away is told so at once");
        check(master.accept(a->key_id()) && master.accept(b->key_id()) && master.accept(c->key_id()),
            "the master assigns the three computers");

        // The rounds run until the second one is announced and every member has sent its update, which the
        // master has not read yet.
        for (int iteration = 0; iteration < 100000 && master.history().size() < 2; ++iteration)
        {
            bool moved = master.step(now);
            if (master.history().size() < 2)
                for (student_engine* s : {a, b, c})
                    moved = s->step(now) || moved;
            if (!moved)
                now += 60;
        }
        for (student_engine* s : {a, b, c})
            s->step(now);
        bool leaving = false;
        check(master.exclude(c->key_id(), "excluded") && master.members() == 3,
            "a member asked to leave during its round stays until its update is read");
        for (const master_engine::member_state& m : master.pool())
            leaving = leaving || (m.key_id == c->key_id() && m.leaving && m.name == "PC-C");
        c->step(now);
        master.step(now);
        check(leaving && c->stopped() && c->end_reason() == "excluded" && master.members() == 2,
            "the member sends its update, then leaves and stops");
        for (int iteration = 0; iteration < 100000 && master.history().size() < 3; ++iteration)
        {
            bool moved = master.step(now);
            for (student_engine* s : {a, b})
                moved = s->step(now) || moved;
            if (!moved)
                now += 60;
        }
        check(master.history().size() == 3 && master.history()[1].updates == 3,
            "the round consolidates the update of the member that left");

        // The pause: the round under way ends, no other one opens for two days, the checkpoint keeps it.
        master.pause();
        for (int iteration = 0; iteration < 300; ++iteration)
        {
            master.step(now);
            for (student_engine* s : {a, b})
                s->step(now);
            now += 600;
        }
        const size_t rounds_paused = master.history().size();
        memory_checkpoint_store store;
        master.checkpoint(store);
        std::unique_ptr<master_engine> back = master_engine::restore(relay, store);
        bool kept = back->paused() && back->pool().size() == 2;
        for (const master_engine::member_state& m : back->pool())
            kept = kept && (m.identity == fingerprint_of(c1.public_der()) ||
                m.identity == fingerprint_of(c2.public_der()));
        check(kept && rounds_paused == 3 && !master.finished() && master.history().back().evaluations > 0,
            "a paused session decides the round under way and opens no other one for two days, and its "
            "checkpoint keeps the pause and the computers of its members");
        student_engine* again = add(1, turned_away, "PC-X");
        back->step(now);
        again->step(now);
        check(again->stopped() && again->end_reason() == "excluded",
            "the checkpoint keeps the computers turned away");
        back->resume();
        // A request that comes during the last rounds and that the master leaves waiting.
        student_engine* waiting = add(2, late, "PC-D");
        for (int iteration = 0; iteration < 100000 && !back->finished(); ++iteration)
        {
            bool moved = back->step(now);
            for (student_engine* s : {a, b, waiting})
                moved = s->step(now) || moved;
            if (!moved)
                now += 60;
        }
        check(back->finished() && back->history().size() == 5 && a->state() == back->state() &&
              back->end_reason() == "objective_reached",
            "resumed, the session runs its last rounds");
        for (int k = 0; k < 4; ++k)
            waiting->step(now);
        check(waiting->stopped() && waiting->end_reason() == "objective_reached" && !waiting->accepted(),
            "the end of the session reaches a request its master left waiting");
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
        lost.subscribe(offer);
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
                again.subscribe(offer);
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
        silent.subscribe(offer);
        long long now = 1000;
        bool sent = false;
        for (int iteration = 0; iteration < 40000 && !master.finished(); ++iteration)
        {
            bool moved = master.step(now);
            if (!sent && master.members() == 1 && !master.history().empty())
            {
                first.subscribe(offer);
                second.subscribe(offer);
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

    /*
        A session by fragments (0.16.0): each round synchronizes one fragment of the parameters, the next round the
        next one; the members end on the state of the master, keep states of their own that differ from it, and the
        relay carries fewer bytes than for the same session that synchronizes every parameter at every round. A
        member taken up from its checkpoint keeps its own state, and a member whose program counts other fragments,
        which sends values out of the fragment of its round, is refused.
    */
    struct fragments_result
    {
        bool finished = false, same_state = true, own_states = true, own_kept = true, outside_refused = false;
        bool described = false, last_synced = true, last_mixed = true, other_fragment_refused = false;
        size_t bytes = 0, master_refusals = 0;
        double loss = 0;
    };

    // The second member counts changed_fragments fragments in place of those of the session when above 0.
    fragments_result fragments_run(long long fragments, double mixing, long long changed_fragments = 0)
    {
        const std::string whole = std::string(texts[0]) + " " + texts[1] + " " + texts[2];
        watching_relay relay;
        const std::string session = new_identifier();
        session_settings settings;
        settings.uplink.bits = 8;
        settings.uplink.keep_fraction = 1;
        settings.downlink.bits = 8;
        settings.downlink.keep_fraction = 1;
        settings.inner_steps = 6;
        settings.rounds = 9;
        settings.min_students = 2;
        settings.round_seconds = 600;
        settings.fragments = fragments;
        settings.fragment_mixing = mixing;
        settings.consolidation.outer_momentum = 0.5;
        settings.stop.plateau_rounds = 0;
        settings.stop.rejected_rounds = 0;
        settings.stop.divergence_rounds = 0;
        std::vector<float> initial;
        cygnus_student seed_model(whole, 123);
        seed_model.get_parameters(initial);
        master_engine master(relay, session, seed_model.layout(), initial, settings);
        master.set_data(split_documents({texts[0], std::string(texts[1]) + " " + texts[2]}, 2));
        // The students read the settings from the description their master signed, the fragments among them.
        const key_pair identity = key_pair::generate();
        master.set_identity(identity.private_pem());
        const identity_state pinned = follow_acts(fingerprint_of(identity.public_der()), std::vector<std::string>());
        session_description d;
        d.title = "Session by fragments";
        const session_settings read = session_settings::from_description(open_description(master.description(d),
            session, pinned).body);
        fragments_result r;
        r.described = read.fragments == settings.fragments && read.fragment_mixing == settings.fragment_mixing;
        student_privacy privacy;
        privacy.local_data = false;
        subscription_offer offer;
        offer.memory_mb = 4096;
        offer.tokens_per_second = 100;
        std::vector<std::unique_ptr<cygnus_student>> models;
        std::vector<std::unique_ptr<student_engine>> students;
        memory_checkpoint_store store;
        for (int k = 0; k < 2; ++k)
        {
            session_settings own_settings = read;
            if (k == 1 && changed_fragments > 0)
                own_settings.fragments = changed_fragments;
            models.emplace_back(new cygnus_student(std::string(), 61 + k));
            students.emplace_back(new student_engine(relay, session, master.sign_public(), master.agree_public(),
                *models.back(), seed_model.layout(), own_settings, privacy, 31 + k));
            cygnus_student& m = *models.back();
            students.back()->set_data_limit(1 << 20);
            students.back()->set_expects_data(true);
            students.back()->set_data_receiver([&m](student_engine::documents_ptr share) {
                std::string text;
                for (const std::string& document : *share)
                    text += document + "\n";
                m.set_text(text);
            });
            students.back()->subscribe(offer);
        }
        long long now = 1000;
        bool restored = false;
        // The own state of each member before the last step that changed it: before its last merge, at the end.
        std::vector<std::vector<float>> before_last(students.size());
        for (int iteration = 0; iteration < 100000 && !master.finished(); ++iteration)
        {
            bool moved = master.step(now);
            for (size_t k = 0; k < students.size(); ++k)
            {
                const std::vector<float> own = students[k]->own_state();
                moved = students[k]->step(now) || moved;
                if (students[k]->own_state() != own)
                    before_last[k] = own;
            }
            // Halfway, the first member stops and is taken up from its checkpoint, its own state with it.
            if (!restored && master.history().size() == 5)
            {
                restored = true;
                const std::vector<float> own = students[0]->own_state();
                students[0]->checkpoint(store);
                std::unique_ptr<student_engine> again = student_engine::restore(relay, *models[0], store);
                r.own_kept = again->own_state() == own;
                cygnus_student& m = *models[0];
                again->set_data_receiver([&m](student_engine::documents_ptr share) {
                    std::string text;
                    for (const std::string& document : *share)
                        text += document + "\n";
                    m.set_text(text);
                });
                students[0] = std::move(again);
            }
            if (!moved)
                now += 60;
        }
        r.finished = master.finished();
        // The fragment of the last round, which each member merged into its own state at its decision.
        const dlib::parameter_layout layout = seed_model.layout();
        const std::vector<bool> last = settings.fragment_blocks(layout,
            master.history().empty() ? 0 : master.history().back().round);
        for (size_t k = 0; k < students.size(); ++k)
        {
            const std::unique_ptr<student_engine>& s = students[k];
            r.same_state = r.same_state && s->state() == master.state();
            r.own_states = r.own_states && (fragments > 1 ? s->own_state().size() == master.state().size() &&
                s->own_state() != master.state() : s->own_state().empty());
            if (fragments > 1 && s->own_state().size() == master.state().size())
                for (size_t b = 0; b < last.size(); ++b)
                {
                    const dlib::parameter_block block = layout.blocks()[b];
                    for (size_t i = block.offset; last[b] && i < block.offset + block.size; ++i)
                    {
                        r.last_synced = r.last_synced && s->own_state()[i] == master.state()[i];
                        const double merged = before_last[k].size() == master.state().size() ?
                            mixing * before_last[k][i] + (1 - mixing) * master.state()[i] : NAN;
                        r.last_mixed = r.last_mixed && std::abs(s->own_state()[i] - merged) <=
                            1e-6 * (1 + std::abs(merged));
                    }
                }
            for (const std::string& why : s->refusals())
                r.other_fragment_refused = r.other_fragment_refused ||
                    why.find("round of a fragment that its number does not name") != std::string::npos;
        }
        r.bytes = relay.written.size();
        r.master_refusals = master.refusals().size();
        for (const std::string& why : master.refusals())
            r.outside_refused = r.outside_refused ||
                why.find("an update that moves a fragment its round does not synchronize") != std::string::npos;
        cygnus_student consolidated(whole, 789);
        consolidated.set_parameters(master.state());
        r.loss = consolidated.evaluation_loss();
        return r;
    }

    void fragments_session()
    {
        const fragments_result plain = fragments_run(1, 0);
        const fragments_result streamed = fragments_run(3, 0);
        const fragments_result mixed = fragments_run(3, 0.5);
        check(plain.finished && streamed.finished && mixed.finished && plain.same_state && streamed.same_state &&
            mixed.same_state && plain.own_states && streamed.own_states && mixed.own_states && streamed.own_kept &&
            mixed.own_kept && streamed.master_refusals == 0 && mixed.master_refusals == 0 &&
            std::isfinite(streamed.loss) && streamed.bytes < plain.bytes && streamed.described && mixed.described,
            "a session by fragments ends on the state of its master, its members keeping "
            "states of their own across a checkpoint, with fewer bytes on the relay (" +
            std::to_string(streamed.bytes) + " against " + std::to_string(plain.bytes) + ", losses " +
            std::to_string(streamed.loss) + " and " + std::to_string(plain.loss) + ")");
        // A member merges the fragment of a round whole without mixing, and keeps half of its own values with it.
        check(streamed.last_synced && !mixed.last_synced && streamed.last_mixed && mixed.last_mixed,
            "a member takes the fragment its round synchronized, and keeps its own share of it as the mixing asks");
        // A member that counts two fragments in a session of four sends half the model at the rounds it reads as its
        // own, a fragment of four never holding the fragment of two of the same number.
        const fragments_result changed = fragments_run(4, 0, 2);
        check(changed.outside_refused && !plain.outside_refused && !streamed.outside_refused &&
            changed.other_fragment_refused && !streamed.other_fragment_refused,
            "a member that sends values out of the fragment of its round is refused, and a member refuses a round "
            "whose command names another fragment than its number");
    }

    // A session on the data of its master: each student receives a share of its own, sealed for it, trains
    // on it alone, and the session reaches its last round; the relay holds none of the texts in clear.
    void master_data_session()
    {
        /*
            A share holds text alone (0.19.0): a document of bytes outside UTF-8 or holding a NUL character, which no
            collector gives, refuses the share whole; the other control characters of a text stay, as in a document
            of a computer.
        */
        {
            const std::vector<std::string> fine = {"a text\fwith a page", "\xc3\xa9t\xc3\xa9", "dialogue\x1e\x1f"};
            bool whole = unpack_documents(pack_documents(fine)) == fine;
            bool refused = true;
            for (const std::string& bad : {std::string("a\0b", 3), std::string("\xff\xfe"), std::string("\xc0\x80"),
                    std::string("\xed\xa0\x80"), std::string("\xf4\x90\x80\x80")})
            {
                try
                {
                    unpack_documents(pack_documents({"a text", bad}));
                    refused = false;
                }
                catch (const schema_error&)
                {
                }
            }
            check(whole && refused, "a share holds text: a document of bytes outside UTF-8 or with a NUL refuses it");
            // A checkpoint of a former version gives such a document in its text form (as_text).
            bool rewritten = false, untouched = false;
            const std::vector<std::string> former = unpack_documents(pack_documents({"a text", std::string("a\0b", 3),
                std::string("\xff")}), 10, true, &rewritten);
            unpack_documents(pack_documents(fine), 10, true, &untouched);
            check(rewritten && !untouched && former.size() == 3 && former[0] == "a text" &&
                former[1] == "a\xef\xbf\xbd" "b" && former[2] == "\xef\xbf\xbd",
                "a share of a former checkpoint takes a document that is no text in its text form");
        }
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
        {
            // A document of the master that is no text refuses its data, its students refusing such a share (0.19.0).
            master_engine binary(relay, new_identifier(), seed_model.layout(), initial, settings);
            bool refused = false;
            try { binary.set_data({{texts[1], std::string("a\0b", 3)}}); }
            catch (const std::invalid_argument&) { refused = true; }
            check(refused, "a master refuses a document of its data that is no text");
        }
        {
            /*
                A share whose document is no text, which a changed master could seal (0.19.0): its digest checked,
                each student refuses it; one that trains on the share alone leaves the session, and one that does
                not fetches it no more when the master sends it again.
            */
            class counting_relay : public memory_relay
            {
            public:
                bool get_chunk(const std::string& session_id, const std::string& object_id, size_t index,
                    std::string& bytes) override
                {
                    ++fetched;
                    return memory_relay::get_chunk(session_id, object_id, index, bytes);
                }
                long long fetched = 0;
            };
            student_privacy own;
            own.local_data = false;
            for (int alone = 0; alone < 2; ++alone)
            {
                counting_relay rogue_relay;
                const std::string rogue_session = new_identifier();
                const key_pair rogue_sign = key_pair::generate(), rogue_agree = key_pair::generate();
                cygnus_student rogue_model(std::string(), 21);
                student_engine victim(rogue_relay, rogue_session, rogue_sign.public_der(), rogue_agree.public_der(),
                    rogue_model, seed_model.layout(), settings, own, 9);
                victim.set_data_limit(1 << 20);
                victim.set_expects_data(alone == 1);
                const std::string packed = pack_documents({"a text", std::string("a\0b", 3)});
                const std::string object_id = new_identifier(), key = random_bytes(32);
                const sealed_object so = seal_object(packed, "corpus", object_id, key);
                for (size_t i = 0; i < so.chunks.size(); ++i)
                    rogue_relay.put_chunk(rogue_session, object_id, i, so.chunks[i]);
                const std::string to = key_id_of(victim.sign_public());
                long long seq = 0;
                const auto send_share = [&](long long t) {
                    json body = json::object();
                    body["student"] = to;
                    body["share"] = 0;
                    body["digest"] = sha256_hex(packed);
                    body["object"] = so.manifest.to_json();
                    body["key"] = base64_encode(wrap_for(victim.agree_public(), key,
                        "data\n" + rogue_session + "\n" + object_id));
                    json e = json::object();
                    e["v"] = ALBIREO_TRAINING_PROTOCOL;
                    e["session"] = rogue_session;
                    e["type"] = "data";
                    e["epoch"] = 0;
                    e["seq"] = ++seq;
                    e["from"] = rogue_sign.key_id();
                    e["to"] = to;
                    e["time"] = t;
                    e["body"] = body;
                    rogue_relay.deposit(rogue_session, "s." + to, seal_for_key(raw_signed(rogue_sign, e),
                        victim.agree_public(), rogue_session));
                };
                send_share(7000);
                victim.step(7000);
                const long long fetched = rogue_relay.fetched;
                send_share(7060);
                victim.step(7060);
                size_t no_text = 0, not_again = 0;
                for (const std::string& r : victim.refusals())
                {
                    no_text += r.find("a document that is no text") != std::string::npos ? 1 : 0;
                    not_again += r.find("is not fetched again") != std::string::npos ? 1 : 0;
                }
                const bool ended = alone == 1 ? victim.stopped() && victim.end_reason() == "abandoned" &&
                    not_again == 0 : !victim.stopped() && not_again == 1;
                check(fetched > 0 && rogue_relay.fetched == fetched && no_text == 1 && ended,
                    alone == 1 ? "a student that trains on the share of its master alone leaves a session whose share "
                    "holds a document that is no text" : "a student refuses a share of its master that holds a "
                    "document that is no text, and fetches it no more");
            }
        }
        master.set_data(shares);
        bool twice = false;
        try { master.set_data(shares); }
        catch (const std::logic_error&) { twice = true; }
        session_description d;
        d.title = "Session on the data of its master";
        const key_pair who = key_pair::generate();
        master.set_identity(who.private_pem());
        const envelope desc = open_description(master.description(d), session,
            follow_acts(fingerprint_of(who.public_der()), std::vector<std::string>()));
        check(twice && desc.body["rules"]["master_data"].as_bool(false) && desc.body["data"]["shares"].as_int() == 2 &&
              desc.body["data"]["largest_mb"].as_int() == 1,
            "the description tells that the session brings its data, and the size of its largest share");
        {
            // Shares that hold a dialogue with the probabilities of its teacher say so, for a member to know (0.17.0).
            const std::string scored_id = new_identifier();
            master_engine scored(relay, scored_id, seed_model.layout(), initial, settings);
            dialogue_turn question{"question", "Why?"}, answer{"answer", "Because."};
            answer.scores = encode_teacher_scores({8}, {-0.5f});
            scored.set_data(split_documents({encode_dialogue({question, answer}), texts[1]}, 2));
            scored.set_identity(who.private_pem());
            const envelope scored_desc = open_description(scored.description(d), scored_id,
                follow_acts(fingerprint_of(who.public_der()), std::vector<std::string>()));
            check(!desc.body["data"].contains("scores") && scored_desc.body["data"]["scores"].as_bool(false),
                "the description of shares that hold the probabilities of the teachers says so, the others not");
        }
        {
            // The number of the resets of the datasets its students keep, once its master asked one (D15).
            json body = desc.body;
            json schema = json::object();
            schema["name"] = "default";
            schema["default"] = true;
            schema["version"] = 2;
            schema["lineage"] = session;
            schema["data_epoch"] = 2;
            body["schema"] = schema;
            bool taken = true, zero = false, foreign = false;
            try { check_body("description", body); }
            catch (const schema_error&) { taken = false; }
            body["schema"]["data_epoch"] = 0;
            try { check_body("description", body); }
            catch (const schema_error&) { zero = true; }
            body["schema"]["data_epoch"] = 1;
            body["schema"]["data_reset"] = true;
            try { check_body("description", body); }
            catch (const schema_error&) { foreign = true; }
            check(taken && zero && foreign, "a description carries the number of the resets its master asked for the "
                "datasets of its students, from 1 on, and nothing else in its schema");
        }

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
            students.back()->subscribe(offer);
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

    /*
        What a session gives its students: each of the two learns on its share of the data of their
        master and on nothing else, and the model the session consolidates is measured on the whole of
        that data.  It has to come out ahead of a student that learned alone on one share for as many
        steps, since reaching the data of the others without seeing it is what the federation is for.
        The measure against a student that learned alone on the whole of the data is reported as well:
        the release criterion of five per cent is measured on the models of the series and on a real
        corpus, out of reach of a model of this size with the uplink held at eight bits.
    */
    void federated_against_alone()
    {
        const std::string whole = std::string(texts[0]) + " " + texts[1] + " " + texts[2];
        watching_relay relay;
        const std::string session = new_identifier();
        session_settings settings;
        settings.uplink.bits = 8;
        settings.uplink.keep_fraction = 1;
        settings.downlink.bits = 8;
        settings.downlink.keep_fraction = 1;
        settings.inner_steps = 8;
        settings.rounds = 8;
        settings.min_students = 2;
        settings.round_seconds = 600;
        std::vector<float> initial;
        cygnus_student seed_model(whole, 123);
        seed_model.get_parameters(initial);
        // The student that learns alone on the whole of the data, for as many steps as the session takes.
        cygnus_student alone(whole, 456);
        alone.set_parameters(initial);
        for (long long i = 0; i < settings.rounds * settings.inner_steps * settings.min_students; ++i)
            alone.train_step(nullptr);
        const double learned_alone = alone.evaluation_loss();
        // The student that learns on its share only, for as many steps as it takes inside the session,
        // and that is measured, like the session, on the whole of the data.
        cygnus_student on_its_own(std::string(texts[0]), 456);
        on_its_own.set_parameters(initial);
        for (long long i = 0; i < settings.rounds * settings.inner_steps; ++i)
            on_its_own.train_step(nullptr);
        on_its_own.set_text(whole);
        const double learned_on_one_share = on_its_own.evaluation_loss();

        master_engine master(relay, session, seed_model.layout(), initial, settings);
        std::vector<std::string> documents = {texts[0], std::string(texts[1]) + " " + texts[2]};
        master.set_data(split_documents(documents, 2));
        student_privacy privacy;
        privacy.local_data = false;
        subscription_offer offer;
        offer.memory_mb = 4096;
        offer.tokens_per_second = 100;
        std::vector<std::unique_ptr<cygnus_student>> models;
        std::vector<std::unique_ptr<student_engine>> students;
        for (int k = 0; k < 2; ++k)
        {
            models.emplace_back(new cygnus_student(std::string(), 51 + k));
            students.emplace_back(new student_engine(relay, session, master.sign_public(), master.agree_public(),
                *models.back(), seed_model.layout(), settings, privacy, 21 + k));
            cygnus_student& m = *models.back();
            students.back()->set_data_limit(1 << 20);
            students.back()->set_expects_data(true);
            students.back()->set_data_receiver([&m](student_engine::documents_ptr share) {
                std::string text;
                for (const std::string& document : *share)
                    text += document + "\n";
                m.set_text(text);
            });
            students.back()->subscribe(offer);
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
        // The model of the session, measured on the whole of the data its shares came from.
        cygnus_student consolidated(whole, 789);
        consolidated.set_parameters(master.state());
        const double learned_together = consolidated.evaluation_loss();
        const double ratio = learned_alone > 0 ? learned_together / learned_alone : 0;
        check(master.finished() && std::isfinite(learned_together) && learned_together < learned_on_one_share,
            "the model of the session comes out ahead of a student that learned on one share (" +
            std::to_string(learned_together) + " against " + std::to_string(learned_on_one_share) +
            "), and against a student that learned alone on the whole of the data (" +
            std::to_string(learned_alone) + ") it stands at a ratio of " + std::to_string(ratio));
    }

    /*
        The clipping norm that follows the updates: with a norm far above what the students send, every
        answer says the update stayed under it and the norm comes down by exp(clip_step / 2) a round,
        the quantile of the session being one half; with a norm far below, it goes up by as much. The
        norm a round clipped to is the one its record keeps and the one its students held, the bounds of
        the session stop it, and a master taken up from its checkpoint goes on moving it.
    */
    void adaptive_clipping(bool too_high, long long rounds, double step, bool restart)
    {
        watching_relay relay;
        const std::string session = new_identifier();
        session_settings settings;
        settings.uplink.bits = 8;
        settings.uplink.keep_fraction = 1;
        settings.downlink.bits = 8;
        settings.downlink.keep_fraction = 1;
        settings.inner_steps = 2;
        settings.rounds = rounds;
        settings.min_students = 3;
        settings.round_seconds = 600;
        settings.clip_norm = too_high ? 1e4 : 1e-4;
        settings.clip_quantile = 0.5;
        settings.clip_step = step;
        // The students train on the data of their master: their answers carry no noise.
        settings.clip_noise = 0;
        // Every round runs: the clipped rounds gain little, which the plateau rule could take for a convergence.
        settings.stop.plateau_rounds = 0;
        settings.stop.rejected_rounds = 0;
        settings.stop.divergence_rounds = 0;
        const double opened_with = settings.clip_norm;
        const double factor = std::exp(too_high ? -step / 2 : step / 2);
        const double floor_of = opened_with / 100, ceiling_of = opened_with * 100;
        std::vector<float> initial;
        cygnus_student seed_model(texts[0], 77);
        seed_model.get_parameters(initial);
        std::unique_ptr<master_engine> master(new master_engine(relay, session, seed_model.layout(), initial,
            settings));
        std::vector<std::string> documents = {texts[0], texts[1], texts[2]};
        master->set_data(split_documents(documents, 3));
        student_privacy privacy;
        privacy.local_data = false;
        subscription_offer offer;
        offer.memory_mb = 4096;
        offer.tokens_per_second = 100;
        std::vector<std::unique_ptr<cygnus_student>> models;
        std::vector<std::unique_ptr<student_engine>> students;
        for (int k = 0; k < 3; ++k)
        {
            models.emplace_back(new cygnus_student(std::string(), 31 + k));
            students.emplace_back(new student_engine(relay, session, master->sign_public(),
                master->agree_public(), *models.back(), seed_model.layout(), settings, privacy, 9 + k));
            cygnus_student& m = *models.back();
            students.back()->set_data_limit(1 << 20);
            students.back()->set_expects_data(true);
            students.back()->set_data_receiver([&m](student_engine::documents_ptr share) {
                std::string text;
                for (const std::string& document : *share)
                    text += document + "\n";
                m.set_text(text);
            });
            students.back()->subscribe(offer);
        }
        long long now = 1000;
        // A master taken up from its checkpoint halfway through, which goes on with the session: its
        // bounds come from the norm the session opened with and not from the norm of the moment.
        memory_checkpoint_store store;
        bool taken_up = false;
        for (int iteration = 0; iteration < 100000 && !master->finished(); ++iteration)
        {
            bool moved = master->step(now);
            for (auto& s : students)
                moved = s->step(now) || moved;
            if (restart && !taken_up && master->history().size() >= 2)
            {
                master->checkpoint(store);
                master = master_engine::restore(relay, store);
                master->set_checkpoint_store(&store);
                taken_up = true;
                moved = true;
            }
            if (!moved)
                now += 60;
        }
        const std::vector<round_record>& h = master->history();
        bool each_round = static_cast<long long>(h.size()) == rounds && (!restart || taken_up);
        double expected = opened_with;
        for (const round_record& r : h)
        {
            // The record of a round holds the norm that round clipped to, and the next round holds the
            // norm the move of this one reached, inside the bounds of the session.
            each_round = each_round && r.updates == 3 &&
                std::fabs(r.clip_norm - expected) <= 1e-9 * expected;
            expected = std::max(floor_of, std::min(ceiling_of, expected * factor));
        }
        const double reached = h.empty() ? opened_with : h.back().clip_norm;
        check(master->finished() && each_round,
            std::string("the clipping norm follows the updates, ") + (too_high ? "down" : "up") + " from " +
            std::to_string(opened_with) + " to " + std::to_string(reached) + " in " +
            std::to_string(h.size()) + " rounds" + (restart ? ", its master taken up halfway" : ""));
        check(students[0]->clip_norm() == reached && students[2]->clip_norm() == reached,
            "the students clip to the norm the round they trained for carried (" +
            std::to_string(students[0]->clip_norm()) + " and " + std::to_string(students[2]->clip_norm()) +
            " against " + std::to_string(reached) + ")");
        // A norm that moved is kept with the session: a master taken up again clips as it left off.
        memory_checkpoint_store last;
        master->checkpoint(last);
        const std::unique_ptr<master_engine> again = master_engine::restore(relay, last);
        check(again->history().size() == h.size() && again->history().back().clip_norm == reached,
            "the checkpoint of the master keeps the norm its rounds reached");
        if (step >= 1)
            check(std::fabs(reached - (too_high ? floor_of : ceiling_of)) < 1e-12 * ceiling_of,
                "a norm that runs reaches the bound of its session and stops there (" +
                std::to_string(reached) + ")");
    }

    /*
        A round that heard fewer answers than a cohort moves nothing: with two students of the three a
        session of this size waits for, no answer carries the norm on its own.
    */
    void clipping_needs_a_cohort()
    {
        watching_relay relay;
        const std::string session = new_identifier();
        session_settings settings;
        settings.uplink.bits = 8;
        settings.uplink.keep_fraction = 1;
        settings.downlink.bits = 8;
        settings.downlink.keep_fraction = 1;
        settings.inner_steps = 2;
        settings.rounds = 3;
        settings.min_students = 2;
        settings.round_seconds = 600;
        settings.clip_norm = 1e4;
        settings.clip_quantile = 0.5;
        settings.clip_noise = 0;
        std::vector<float> initial;
        cygnus_student seed_model(texts[0], 77);
        seed_model.get_parameters(initial);
        master_engine master(relay, session, seed_model.layout(), initial, settings);
        std::vector<std::string> documents = {texts[0], texts[1]};
        master.set_data(split_documents(documents, 2));
        student_privacy privacy;
        privacy.local_data = false;
        subscription_offer offer;
        offer.memory_mb = 4096;
        offer.tokens_per_second = 100;
        std::vector<std::unique_ptr<cygnus_student>> models;
        std::vector<std::unique_ptr<student_engine>> students;
        for (int k = 0; k < 2; ++k)
        {
            models.emplace_back(new cygnus_student(std::string(), 61 + k));
            students.emplace_back(new student_engine(relay, session, master.sign_public(),
                master.agree_public(), *models.back(), seed_model.layout(), settings, privacy, 71 + k));
            cygnus_student& m = *models.back();
            students.back()->set_data_limit(1 << 20);
            students.back()->set_expects_data(true);
            students.back()->set_data_receiver([&m](student_engine::documents_ptr share) {
                std::string text;
                for (const std::string& document : *share)
                    text += document + "\n";
                m.set_text(text);
            });
            students.back()->subscribe(offer);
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
        bool held = master.history().size() == 3;
        for (const round_record& r : master.history())
            held = held && r.updates == 2 && r.clip_norm == 1e4;
        check(master.finished() && held && students[0]->clip_norm() == 1e4,
            "a session whose rounds hear fewer answers than a cohort keeps the norm it opened with");
    }

    /*
        A student whose budget is bounded spends it on its updates and its votes alone: in a session that
        moves its norm, it gives no answer on the norm, which would cost it a release more per round, so a
        budget that holds two rounds holds two whatever the noise of the answers, none of them exact, and
        the norm of the session stays where it opened, heard from no student.
    */
    void clipping_on_local_documents()
    {
        student_privacy bounded;
        bounded.noise_multiplier = 1.0;
        bounded.vote_epsilon = 1.0;
        // What two rounds and three rounds spend: the update and the vote of each.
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
        for (const double answers_noise : {1.0, 0.0})
        {
            std::vector<double> spent;
            const run_result moving = run(consolidation_method::curvature_consensus, 4, false, bounded, &spent,
                0.5, answers_noise);
            bool within = spent.size() == 3 && moving.history.size() >= 2;
            for (double value : spent)
                within = within && value < 0 && std::fabs(-value - two.epsilon(bounded.delta)) < 1e-9;
            for (const std::string& why : moving.end_reasons)
                within = within && why == "privacy_budget";
            bool norm_kept = !moving.history.empty();
            for (const round_record& r : moving.history)
                norm_kept = norm_kept && (r.clip_norm == 0 || r.clip_norm == moving.history[0].clip_norm);
            check(within && norm_kept && moving.history[0].updates == 3 && moving.history[1].updates == 3,
                "a student on its documents gives no answer on the norm, spends its budget on two rounds of "
                "updates and votes, answers noised by " + std::to_string(answers_noise) + ", and the norm stays (" +
                std::to_string(spent.empty() ? 0 : -spent[0]) + " of " + std::to_string(bounded.max_epsilon) + ")");
        }
    }

    /*
        The budget of a schema goes on from what the earlier sessions of the computer spent on it: under a
        budget that holds two rounds, a student that spent two rounds on the schema before gives the next
        session no update, leaving at its first round, and what it spent reads back whole.
    */
    void budget_of_a_schema()
    {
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
        std::ostringstream earlier;
        serialize(two, earlier);   // found with the class, where dlib declares it
        std::vector<double> spent;
        const run_result r = run(consolidation_method::curvature_consensus, 3, false, bounded, &spent, 0, 1,
            earlier.str());
        bool went_on = spent.size() == 3;
        for (double value : spent)
            went_on = went_on && value < 0 && std::fabs(-value - two.epsilon(bounded.delta)) < 1e-9;
        for (const std::string& why : r.end_reasons)
            went_on = went_on && why == "privacy_budget";
        bool none_taken = true;
        for (const round_record& rec : r.history)
            none_taken = none_taken && rec.updates == 0;
        // A spending that is no accountant is refused, rather than read as nothing spent.
        bool refused = false;
        memory_relay relay;
        cygnus_student model(texts[0], 3);
        session_settings settings;
        student_engine lone(relay, new_identifier(), key_pair::generate().public_der(),
            key_pair::generate().public_der(), model, settings, bounded, 1);
        try { lone.set_prior_spending("not an accountant"); }
        catch (const schema_error&) { refused = true; }
        lone.set_prior_spending(earlier.str());
        check(went_on && none_taken && refused && lone.spending() == earlier.str(),
            "the budget of a schema goes on from what earlier sessions spent: a student that spent it gives the "
            "next session nothing and leaves");
    }

    /*
        A distillation whose students write their dialogues (D25): a master that assigns the teachers of its three
        members. Each member receives the list sealed for it at its admission and draws its teacher from it, the
        same one again for the same revision; the teacher its master assigns it comes in a new revision, a member
        of a session without teachers refuses them, and where a generation stands reaches the pool of the master
        rounded down to a power of two. The teachers, the assignments and the reports come back with the
        checkpoints of both engines.
    */
    void teachers_of_a_distillation()
    {
        memory_relay relay;
        const std::string session = new_identifier();
        session_settings settings;
        settings.inner_steps = 4;
        settings.rounds = 40;
        settings.min_students = 2;
        settings.stop.plateau_rounds = 0;
        settings.stop.rejected_rounds = 0;
        settings.stop.divergence_rounds = 0;
        settings.stop.empty_days = 0;
        settings.stop.quorum_days = 0;
        settings.check();
        student_privacy exact;
        exact.local_data = false;
        std::vector<std::unique_ptr<cygnus_student>> models;
        for (unsigned long k = 0; k < 3; ++k)
            models.emplace_back(new cygnus_student(texts[k], 61 + k));
        std::vector<float> initial;
        cygnus_student seed_model(texts[0], 60);
        seed_model.get_parameters(initial);
        std::unique_ptr<master_engine> master(new master_engine(relay, session, seed_model.layout(), initial,
            settings));
        const std::vector<teacher_entry> list = {{"qwen3-8b-instruct", 2}, {"mistral-small-3.1", 1},
            {"gemma-3-12b", 1}};
        bool bad_list = false, bad_rule = false;
        try { master->set_teachers("draw", {{"qwen3-8b-instruct", 1}, {"qwen3-8b-instruct", 2}}); }
        catch (const std::invalid_argument&) { bad_list = true; }
        try { master->set_teachers("choice", list); }
        catch (const std::invalid_argument&) { bad_rule = true; }
        master->set_teachers("assigned", list);
        memory_checkpoint_store master_store;
        master->set_checkpoint_store(&master_store);
        session_settings with_teachers = settings;
        with_teachers.teachers = true;
        std::vector<memory_checkpoint_store> stores(3);
        std::vector<std::unique_ptr<student_engine>> students;
        for (size_t k = 0; k < 3; ++k)
        {
            // The third member reads a description without teachers.
            students.emplace_back(new student_engine(relay, session, master->sign_public(), master->agree_public(),
                *models[k], k < 2 ? with_teachers : settings, exact, static_cast<unsigned long>(70 + k)));
            students.back()->set_checkpoint_store(&stores[k]);
            master->admit(students.back()->sign_public(), students.back()->agree_public());
        }
        long long now = 5000;
        const auto steps = [&](int count) {
            for (int iteration = 0; iteration < count; ++iteration)
            {
                bool moved = master->step(now);
                for (auto& st : students)
                    moved = st->step(now) || moved;
                if (!moved)
                    now += 60;
            }
        };
        steps(40);
        const std::string key0 = students[0]->key_id(), key1 = students[1]->key_id();
        const json& body0 = students[0]->teacher_body();
        const bool listed = body0["revision"].as_int() == 1 && body0["teachers"].size() == 3 &&
            body0["rule"].as_string() == "assigned" && students[1]->teacher_body()["teachers"].size() == 3;
        const std::string drawn0 = students[0]->teacher();
        bool refused_here = false;
        for (const std::string& why : students[2]->refusals())
            refused_here = refused_here || why.find("teachers in a session whose students write no dialogue") !=
                std::string::npos;
        check(bad_list && bad_rule && listed && drawn0 == drawn_teacher(body0, key0) && !drawn0.empty() &&
              students[2]->teacher_body().is_null() && refused_here,
            "each member receives the teachers sealed for it and draws its own, and a member of a session without "
            "teachers refuses them");
        // The master assigns the second teacher to the first member: a new revision, with that teacher alone.
        bool wrong_key = false, wrong_rank = false;
        try { master->assign_teacher(new_identifier().substr(0, 32), 1); }
        catch (const std::invalid_argument&) { wrong_key = true; }
        try { master->assign_teacher(key0, 3); }
        catch (const std::invalid_argument&) { wrong_rank = true; }
        master->assign_teacher(key0, 1);
        students[1]->set_teacher_state("unavailable", "license", 70);
        steps(40);
        const json& assigned = students[0]->teacher_body();
        long long pool_teacher = -2;
        std::string state, reason;
        long long dialogues = -1;
        for (const master_engine::member_state& m : master->pool())
        {
            if (m.key_id == key0)
                pool_teacher = m.teacher;
            if (m.key_id == key1)
            {
                state = m.teacher_state;
                reason = m.teacher_reason;
                dialogues = m.teacher_dialogues;
            }
        }
        check(wrong_key && wrong_rank && assigned["revision"].as_int() == 2 && assigned["teachers"].size() == 1 &&
              students[0]->teacher() == "mistral-small-3.1" && pool_teacher == 1,
            "the teacher a master assigns reaches its member in a new revision, the other teachers left out");
        check(state == "unavailable" && reason == "license" && dialogues == 64,
            "where the generation of a member stands reaches the pool of its master, rounded down to a power of two");
        // Both engines come back from their checkpoints with the teachers and what they know of them.
        std::unique_ptr<master_engine> back = master_engine::restore(relay, master_store);
        std::unique_ptr<student_engine> again = student_engine::restore(relay, *models[0], stores[0]);
        long long back_teacher = -2;
        std::string back_state;
        for (const master_engine::member_state& m : back->pool())
        {
            if (m.key_id == key0)
                back_teacher = m.teacher;
            if (m.key_id == key1)
                back_state = m.teacher_state;
        }
        check(back->teachers().size() == 3 && back->teacher_rule() == "assigned" && back_teacher == 1 &&
              back_state == "unavailable" && again->teacher() == "mistral-small-3.1" &&
              again->teacher_body()["revision"].as_int() == 2,
            "the teachers, the assignments and the reports come back with the checkpoints of the engines");
        // A new state leaves at once; a count alone waits ten minutes after the report before it.
        const auto line_of = [&](const std::string& key) {
            for (const master_engine::member_state& m : master->pool())
                if (m.key_id == key)
                    return m;
            return master_engine::member_state();
        };
        const long long state_at = now;
        students[1]->set_teacher_state("ready", "", 100);
        steps(3);
        const master_engine::member_state ready = line_of(key1);
        const bool at_once = now - state_at < 600 && ready.teacher_state == "ready" && ready.teacher_dialogues == 64;
        const long long count_at = now;
        students[1]->set_teacher_state("ready", "", 200);
        steps(3);
        const bool count_waits = now - count_at < 600 && line_of(key1).teacher_dialogues == 64;
        now += 600;
        steps(3);
        check(at_once && count_waits && line_of(key1).teacher_dialogues == 128,
            "a new state of the generation of a member reaches its master at once, a count alone within ten minutes");
        bool drawn_refused = false;
        std::unique_ptr<master_engine> drawing(new master_engine(relay, new_identifier(), seed_model.layout(), initial,
            settings));
        drawing->set_teachers("draw", list);
        try { drawing->assign_teacher(key0, 0); }
        catch (const std::invalid_argument&) { drawn_refused = true; }
        check(drawn_refused, "a master assigns no teacher in a session whose students draw them");
    }

    // A student that sends the opposite of what it trains (D31).
    class reversed_student : public trainable
    {
    public:
        explicit reversed_student(trainable& inner) : inner_(inner) {}
        dlib::parameter_layout layout() override { return inner_.layout(); }
        void get_parameters(std::vector<float>& out) override { inner_.get_parameters(out); }
        void set_parameters(const std::vector<float>& in) override { inner_.set_parameters(in); }
        double train_step(std::vector<float>* squares) override { return inner_.train_step(squares); }
        double train_steps(long long count, long long every, std::vector<float>* squares) override
        {
            std::vector<float> before, after;
            inner_.get_parameters(before);
            const double loss = inner_.train_steps(count, every, squares);
            inner_.get_parameters(after);
            for (size_t i = 0; i < before.size() && i < after.size(); ++i)
                after[i] = before[i] - (after[i] - before[i]);
            inner_.set_parameters(after);
            return loss;
        }
        double evaluation_loss() override { return inner_.evaluation_loss(); }
        double tokens_per_step() override { return inner_.tokens_per_step(); }

    private:
        trainable& inner_;
    };

    /*
        The contributions of the members (D31): three students train on the data of their master, a fourth
        sends each round the opposite of what it trained and a fifth falls silent after its first round. The
        honest ones keep a score near one and an alignment above zero; the fourth aligns against the direction
        of its rounds, and the master excludes it for its harmful updates once three rounds drew it, turning its
        computer away among the bars its host keeps; the fifth leaves as inactive once its absences put its
        reliability under the bound, as at the end of a lease, its computer neither turned away nor told as a
        departure. The checkpoint keeps the contributions and the bars, which a readmission lifts.
    */
    void contribution_scores()
    {
        memory_relay relay;
        const std::string session = new_identifier();
        session_settings settings;
        settings.uplink.bits = 8;
        settings.uplink.keep_fraction = 1;
        settings.downlink.bits = 8;
        settings.downlink.keep_fraction = 1;
        settings.inner_steps = 4;
        settings.rounds = 6;
        settings.min_students = 3;
        settings.round_seconds = 600;
        settings.min_contribution = 0.5;
        settings.contribution_rounds = 3;
        settings.stop.plateau_rounds = 0;
        settings.stop.rejected_rounds = 0;
        settings.stop.divergence_rounds = 0;
        settings.stop.empty_days = 0;
        settings.stop.quorum_days = 0;
        settings.check();
        std::vector<float> initial;
        cygnus_student seed_model(texts[0], 99);
        seed_model.get_parameters(initial);
        master_engine master(relay, session, seed_model.layout(), initial, settings);
        student_privacy privacy;
        privacy.local_data = false;
        std::vector<std::unique_ptr<cygnus_student>> models;
        for (int k = 0; k < 5; ++k)
            models.emplace_back(new cygnus_student(texts[k % 3], static_cast<unsigned long>(71 + k)));
        reversed_student reversed(*models[3]);
        std::vector<key_pair> computers;
        std::vector<std::unique_ptr<student_engine>> students;
        for (int k = 0; k < 5; ++k)
        {
            computers.push_back(key_pair::generate());
            trainable& model = k == 3 ? static_cast<trainable&>(reversed) : static_cast<trainable&>(*models[k]);
            students.emplace_back(new student_engine(relay, session, master.sign_public(), master.agree_public(),
                model, settings, privacy, static_cast<unsigned long>(81 + k)));
            subscription_offer offer;
            offer.memory_mb = 4096;
            offer.identity_pem = computers.back().private_pem();
            offer.name = "PC-" + std::to_string(k);
            students.back()->subscribe(offer);
        }
        const std::string rogue = fingerprint_of(computers[3].public_der());
        const std::string silent = fingerprint_of(computers[4].public_der());
        // The alignment of the fourth student, as the master scored it before it left.
        double rogue_alignment = 0;
        long long rogue_aligned = 0;
        long long now = 1000;
        for (int iteration = 0; iteration < 200000 && !master.finished(); ++iteration)
        {
            bool moved = master.step(now);
            // The fifth student stops once the state of the second round reaches it.
            for (size_t k = 0; k < students.size(); ++k)
                if (k != 4 || students[k]->round() < 1)
                    moved = students[k]->step(now) || moved;
            for (const master_engine::member_state& m : master.pool())
                if (m.identity == rogue)
                {
                    rogue_alignment = m.alignment;
                    rogue_aligned = m.aligned;
                }
            if (!moved)
                now += 60;
        }
        const bool told = master.contribution_bars().size() == 1 && master.contribution_bars().count(rogue) == 1;
        bool told_silent = false;
        for (const master_engine::departure& d : master.departures())
            told_silent = told_silent || d.identity == silent;
        bool honest = true;
        size_t members = 0;
        for (const master_engine::member_state& m : master.pool())
        {
            ++members;
            honest = honest && m.identity != rogue && m.identity != silent && m.score >= 0.8 && m.alignment > 0 &&
                m.aligned >= 3 && m.drawn >= 3 && m.taken == m.drawn && m.refused == 0;
        }
        check(master.finished() && students[3]->stopped() && students[3]->end_reason() == "harmful_updates" && told &&
              rogue_alignment < 0 && rogue_aligned >= 1 && members == 3 && honest,
            "a member that sends the opposite of what it trains aligns against its rounds (" +
            std::to_string(rogue_alignment) + ") and is excluded once three rounds drew it, its computer among the "
            "bars of its master, the honest ones keeping a score near one");
        bool silent_member = false;
        for (const master_engine::member_state& m : master.pool())
            silent_member = silent_member || m.identity == silent;
        // Both exclusions are told among the refusals of the master, the rogue one and the silent one.
        size_t excluded = 0;
        for (const std::string& r : master.refusals())
            excluded += r.find("excluded: its contribution scores") != std::string::npos ? 1 : 0;
        check(master.barred().count(rogue) == 1 && master.barred().count(silent) == 0 && !told_silent &&
              !silent_member && excluded == 2,
            "a member that falls silent leaves as inactive once its absences put it under the bound, its computer "
            "free to join again, while the one of harmful updates is turned away");
        if (std::getenv("TEST_ROUND_VERBOSE"))
            for (const master_engine::member_state& m : master.pool())
                std::printf("     %s score %.2f reliability %.2f validity %.2f alignment %.2f over %lld, drawn "
                    "%lld\n", m.name.c_str(), m.score, m.reliability, m.validity, m.alignment, m.aligned, m.drawn);
        memory_checkpoint_store store;
        master.checkpoint(store);
        std::unique_ptr<master_engine> back = master_engine::restore(relay, store);
        const std::vector<master_engine::member_state> before = master.pool(), after = back->pool();
        bool kept = after.size() == before.size();
        for (size_t k = 0; kept && k < after.size(); ++k)
            kept = before[k].drawn == after[k].drawn && before[k].taken == after[k].taken &&
                before[k].aligned == after[k].aligned && before[k].score == after[k].score &&
                before[k].alignment == after[k].alignment;
        const bool bar_kept = back->contribution_bars() == master.contribution_bars() && back->barred().count(rogue);
        back->unbar(rogue);
        check(kept && bar_kept && back->contribution_bars().empty() && !back->barred().count(rogue),
            "the checkpoint of the master keeps the contribution of each member and the computers it turned away "
            "for harmful updates, until a readmission lifts the bar");
        check(master_engine::contribution_score(1, 1, -0.5, 1) == 0 &&
              master_engine::contribution_score(1, 1, -0.5, 0) == 1 &&
              master_engine::contribution_score(0.5, 0.8, 0.3, 4) == 0.4 &&
              master_engine::contribution_score(1, 1, -0.25, 2) == 0.5,
            "the score multiplies reliability and validity, and only a negative alignment lowers it");
    }

    // The relay of computers whose day is spent while blocked is true: every object, put or fetched, waits for the
    // next day, as the relay bounded by the daily quota of a policy refuses it (D31).
    class spent_day_relay : public relay
    {
    public:
        explicit spent_day_relay(relay& inner) : inner_(inner) {}
        bool blocked = false;
        // A relay that says its box of each member holds more than it gave, as a relay that cut its answer does.
        bool cut = false;
        relay_poll_answer poll(const std::string& session, const relay_poll_request& q) override
        {
            relay_poll_answer a = relay::poll(session, q);
            if (cut && !a.messages.empty() && !a.messages[0].empty())
                a.more[0] = true;
            return a;
        }
        long long deposit(const std::string& session, const std::string& box, const std::string& blob) override
        {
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
            inner_.put_chunk(session, object_id, index, bytes);
        }
        bool get_chunk(const std::string& session, const std::string& object_id, size_t index,
            std::string& bytes) override
        {
            return inner_.get_chunk(session, object_id, index, bytes);
        }
        void drop_object(const std::string& session, const std::string& object_id) override
        {
            inner_.drop_object(session, object_id);
        }
        void join(const std::string& session, const std::string& key_id) override { inner_.join(session, key_id); }
        void leave(const std::string& session, const std::string& key_id) override { inner_.leave(session, key_id); }
        void admit_object(const std::string& session, long long bytes) override
        {
            if (blocked)
                throw quota_refusal("this computer exchanged with the relay the bytes its policy allows in a day",
                    7200, false);
            inner_.admit_object(session, bytes);
        }
        void acknowledge(const std::string& session, const std::string& box, long long through) override
        {
            inner_.acknowledge(session, box, through);
        }

    private:
        relay& inner_;
    };

    /*
        A worker that counts the trainings it runs, and those that no start of a computation preceded since the last
        one (0.11.0): the data that came since the last round reach a trainable before the training of the next.
    */
    class counting_student : public trainable
    {
    public:
        explicit counting_student(trainable& inner) : inner_(inner) {}
        long long trainings = 0, begins = 0, unbegun = 0;
        dlib::parameter_layout layout() override { return inner_.layout(); }
        void get_parameters(std::vector<float>& out) override { inner_.get_parameters(out); }
        void set_parameters(const std::vector<float>& in) override { inner_.set_parameters(in); }
        double train_step(std::vector<float>* squares) override { return inner_.train_step(squares); }
        double train_steps(long long count, long long every, std::vector<float>* squares) override
        {
            ++trainings;
            if (!begun_)
                ++unbegun;
            begun_ = false;
            return inner_.train_steps(count, every, squares);
        }
        void begin_computation() override
        {
            ++begins;
            begun_ = true;
            inner_.begin_computation();
        }
        double evaluation_loss() override { return inner_.evaluation_loss(); }
        double tokens_per_step() override { return inner_.tokens_per_step(); }
        void select_blocks(const std::vector<bool>& trained) override { inner_.select_blocks(trained); }

    private:
        trainable& inner_;
        bool begun_ = false;
    };

    /*
        The quota of a day of the students (D31): once their days are spent, the three students of a session leave
        its rounds to the others before any training, the master extending the round that takes no update, and a
        fourth that subscribes meanwhile waits for its state in its box; no step of theirs stops on what their days
        refuse. The next day they train the round again, the fourth receives its state, and all end on the state
        of their master.
    */
    void quota_holds_rounds()
    {
        memory_relay inner;
        spent_day_relay day(inner);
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
        settings.stop.plateau_rounds = 0;
        settings.stop.rejected_rounds = 0;
        settings.stop.divergence_rounds = 0;
        settings.stop.empty_days = 0;
        settings.stop.quorum_days = 0;
        settings.check();
        std::vector<float> initial;
        cygnus_student seed_model(texts[0], 99);
        seed_model.get_parameters(initial);
        master_engine master(inner, session, seed_model.layout(), initial, settings);
        student_privacy privacy;
        privacy.local_data = false;
        std::vector<std::unique_ptr<cygnus_student>> models;
        std::vector<std::unique_ptr<counting_student>> workers;
        std::vector<std::unique_ptr<student_engine>> students;
        const auto subscribe = [&](size_t k) {
            models.emplace_back(new cygnus_student(texts[k % 3], static_cast<unsigned long>(51 + k)));
            workers.emplace_back(new counting_student(*models.back()));
            students.emplace_back(new student_engine(day, session, master.sign_public(), master.agree_public(),
                *workers.back(), settings, privacy, static_cast<unsigned long>(61 + k)));
            subscription_offer offer;
            offer.memory_mb = 4096;
            offer.identity_pem = key_pair::generate().private_pem();
            offer.name = "PC-" + std::to_string(k);
            students.back()->subscribe(offer);
        };
        for (size_t k = 0; k < 3; ++k)
            subscribe(k);
        long long now = 1000;
        bool threw = false;
        const auto step_all = [&]() {
            bool moved = master.step(now);
            for (auto& st : students)
            {
                try
                {
                    moved = st->step(now) || moved;
                }
                catch (const unavailable&)
                {
                    threw = true;
                }
            }
            return moved;
        };
        // The first round is decided, and the second opens before its students read it.
        for (int iteration = 0; iteration < 200000; ++iteration)
        {
            bool moved = master.step(now);
            if (!master.history().empty() && master.history().back().round >= 1)
                break;
            for (auto& st : students)
                moved = st->step(now) || moved;
            if (!moved)
                now += 60;
        }
        long long before = 0;
        for (auto& w : workers)
            before += w->trainings;
        // The days of the students are spent for three extensions of the round, a fourth student subscribing; the
        // relay says the box of each member holds more than it gave (0.10.0).
        day.blocked = true;
        day.cut = true;
        subscribe(3);
        int fourth_steps = 0, fourth_moved = 0;
        for (const long long until = now + 3 * settings.round_seconds + 120; now < until; now += 60)
        {
            bool moved = master.step(now);
            for (size_t k = 0; k < students.size(); ++k)
            {
                try
                {
                    const bool stepped = students[k]->step(now);
                    moved = stepped || moved;
                    if (k == 3)
                    {
                        ++fourth_steps;
                        fourth_moved += stepped ? 1 : 0;
                    }
                }
                catch (const unavailable&)
                {
                    threw = true;
                }
            }
        }
        day.cut = false;
        long long during = 0;
        for (auto& w : workers)
            during += w->trainings;
        const round_record waiting = master.history().back();
        bool told = true, standing = true;
        for (size_t k = 0; k < 3; ++k)
        {
            bool left = false;
            for (const std::string& why : students[k]->refusals())
                left = left || why.find("left to the others") != std::string::npos;
            told = told && left;
            standing = standing && !students[k]->stopped();
        }
        bool waits = false;
        for (const std::string& why : students[3]->refusals())
            waits = waits || why.find("waits for the quota of a later day") != std::string::npos;
        if (std::getenv("TEST_ROUND_VERBOSE"))
        {
            std::printf("     before %lld, round %lld, threw %d, told %d, standing %d, waits %d\n", before,
                waiting.round, threw ? 1 : 0, told ? 1 : 0, standing ? 1 : 0, waits ? 1 : 0);
            for (auto& st : students)
                for (const std::string& why : st->refusals())
                    std::printf("     student refused: %s\n", why.c_str());
        }
        check(before >= 3 && during == before && waiting.round == 1 && waiting.extensions >= 2 && !threw && told &&
              standing && waits && !students[3]->stopped(),
            "students whose day is spent leave the rounds to the others before training them (" +
            std::to_string(during - before) + " trainings while " + std::to_string(waiting.extensions) +
            " extensions), a fourth waits for its state in its box, and no step stops on what their day refuses");
        check(fourth_steps >= 20 && fourth_moved <= 2, "a member whose box the relay cut asks no step at once while "
            "its day holds the message it waits for (" + std::to_string(fourth_moved) + " of " +
            std::to_string(fourth_steps) + " steps moved)");
        // The next day.
        day.blocked = false;
        for (int iteration = 0; iteration < 200000 && !master.finished(); ++iteration)
            if (!step_all())
                now += 60;
        for (auto& st : students)
            for (int k = 0; k < 40 && !st->stopped(); ++k)
                st->step(now += 60);
        bool same = true;
        for (auto& st : students)
            same = same && st->state() == master.state();
        long long after = 0, unbegun = 0;
        for (auto& w : workers)
        {
            after += w->trainings;
            unbegun += w->unbegun;
        }
        check(master.finished() && same && after > during && workers[3]->trainings > 0 && !threw,
            "the next day the students train the round again, the fourth receives its state, and all end on the "
            "state of their master");
        check(unbegun == 0, "each training of a round starts a computation first, which takes the data that came");
    }

    /*
        A session of secure aggregation of ten students on their documents: three of them are away from the
        second round before they send anything, three others drop out of the third once their boxes are
        sent, and both rounds sum the updates of the seven that stay, the master revealing the masks of the
        pairs the dropped leave unmatched. Without noise the rounds take their steps, every student ends on
        the state of the master, and nothing is refused but the inputs the dropped mask once they come back;
        with the noise of a policy, of a multiplier of one, every sum stays within what its survivors declare.
        With teachers, the session is one whose students write examples on their documents (D30): each member
        receives its teachers sealed for it, and the rounds sum as they do without them. By fragments (0.16.0),
        each round sums the coordinates of its fragment alone, as they do for the whole model.
    */
    // Returns the bytes of the last masked inputs of the students.
    size_t secure_aggregation_session(double noise, bool teachers = false, long long fragments = 1)
    {
        memory_relay relay;
        const std::string session = new_identifier();
        session_settings settings;
        settings.secure_aggregation = true;
        settings.teachers = teachers;
        settings.fragments = fragments;
        settings.secure_stage_seconds = 600;
        settings.uplink.keep_fraction = 0.25;
        settings.downlink.bits = 8;
        settings.downlink.keep_fraction = 1;
        settings.inner_steps = 6;
        settings.rounds = 4;
        settings.min_students = 5;
        settings.stop.plateau_rounds = 0;
        settings.stop.rejected_rounds = 0;
        settings.stop.divergence_rounds = 0;
        settings.stop.empty_days = 0;
        settings.stop.quorum_days = 0;
        settings.check();
        student_privacy privacy;
        privacy.noise_multiplier = noise;
        const size_t count = 10;
        std::vector<std::unique_ptr<cygnus_student>> models;
        for (size_t k = 0; k < count; ++k)
            models.emplace_back(new cygnus_student(texts[k % 3], static_cast<unsigned long>(21 + k)));
        std::vector<float> initial;
        cygnus_student seed_model(texts[0], 99);
        seed_model.get_parameters(initial);
        master_engine master(relay, session, seed_model.layout(), initial, settings);
        if (teachers)
            master.set_teachers("draw", {{"qwen3-8b-instruct", 2}, {"mistral-small-3.1", 1}});
        std::vector<std::unique_ptr<student_engine>> students;
        for (size_t k = 0; k < count; ++k)
        {
            students.emplace_back(new student_engine(relay, session, master.sign_public(), master.agree_public(),
                *models[k], settings, privacy, static_cast<unsigned long>(40 + k)));
            master.admit(students.back()->sign_public(), students.back()->agree_public());
        }
        long long now = 1000;
        int late_steps = 0;
        for (int iteration = 0; iteration < 200000 && !master.finished(); ++iteration)
        {
            bool moved = master.step(now);
            // The round under way: its record is the last of the history.
            const long long round = master.history().empty() ? -1 : master.history().back().round;
            for (size_t k = 0; k < count; ++k)
            {
                // Students 7 to 9 are away from round 1; students 4 to 6 take one step of round 2, which sends
                // their boxes, then go silent until it is decided.
                if (round == 1 && k >= 7)
                    continue;
                if (round == 2 && k >= 4 && k <= 6)
                {
                    if (late_steps >= 3)
                        continue;
                    ++late_steps;
                }
                moved = students[k]->step(now) || moved;
            }
            if (!moved)
                now += 60;
        }
        bool same = true;
        size_t refused = 0;
        for (auto& st : students)
        {
            same = same && st->state() == master.state();
            refused += st->refusals().size();
        }
        if (std::getenv("TEST_ROUND_VERBOSE"))
        {
            for (const std::string& why : master.refusals())
                std::printf("     master refused: %s\n", why.c_str());
            for (auto& st : students)
                for (const std::string& why : st->refusals())
                    std::printf("     student refused: %s\n", why.c_str());
        }
        const std::vector<round_record>& h = master.history();
        for (const round_record& r : h)
            std::printf("     secure round %lld  %s  step %.2f  updates %zu  evaluations %zu\n", r.round,
                r.accepted ? "accepted" : "rejected", r.step, r.updates, r.evaluations);
        const std::string kind = noise > 0 ? " with noise" : teachers ? " of students that write examples" :
            fragments > 1 ? " by fragments" : "";
        check(master.finished() && h.size() >= 4 && h[0].updates == count && h[1].updates == 7 && h[2].updates == 7,
            "secure rounds" + kind + " sum the updates of all ten students, then of the seven that stay when three "
            "are away and when three drop out after their boxes");
        // Each masked input counts as the update of its round, with no summary of curvature (0.12.0).
        bool inputs_kept = true;
        size_t input_bytes = 0;
        for (const auto& s : students)
        {
            inputs_kept = inputs_kept && s->upload_count() > 0 && s->upload_round() >= 0 && s->upload_bytes() > 0 &&
                s->upload_curvature_bytes() == 0;
            input_bytes += static_cast<size_t>(std::max<long long>(0, s->upload_bytes()));
        }
        check(inputs_kept, "every student of the secure session" + kind + " keeps the bytes of its last masked input, "
            "with no summary of curvature");
        // The inputs that the three dropped members mask once they come back reach a master that decided their round.
        bool late_only = master.refusals().size() <= 3;
        for (const std::string& why : master.refusals())
            late_only = late_only && why.find("of another round") != std::string::npos;
        size_t accepted = 0;
        for (const round_record& r : h)
            accepted += r.accepted ? 1 : 0;
        if (noise > 0)
            check(same && late_only && refused == 0, "every student of the secure session with noise ends on the "
                "state of its master, whose sums stay within what their survivors declare");
        else
            check(same && late_only && refused == 0 && accepted >= 3, "every student of the secure session" + kind +
                " ends on the state of its master, which takes steps, and nothing is refused but the late inputs of "
                "the dropped");
        if (noise == 0 && !teachers && fragments <= 1)
        {
            /*
                The contributions of a secure round (D31): each member of the roster is asked, and counts as
                sending once its masked input came; the three away from round 1 and the three that drop out of
                round 2 once their boxes are sent lose reliability, and no member is aligned.
            */
            std::map<std::string, size_t> rank_of;
            for (size_t k = 0; k < count; ++k)
                rank_of[key_id_of(students[k]->sign_public())] = k;
            bool scored = true;
            size_t seen = 0;
            for (const master_engine::member_state& m : master.pool())
            {
                const auto at = rank_of.find(m.key_id);
                if (at == rank_of.end())
                    continue;
                ++seen;
                const bool absent = at->second >= 4;
                scored = scored && m.drawn >= 4 && m.aligned == 0 && m.refused == 0 &&
                    (absent ? m.reliability < 0.9 : m.reliability > 0.999);
            }
            check(scored && seen == count, "the roster of each secure round is asked for its updates, the members "
                "away from a round, or whose masked input did not come after their boxes, losing reliability");
        }
        if (teachers)
        {
            bool drawn = true;
            for (auto& st : students)
                drawn = drawn && st->teacher_body()["teachers"].size() == 2 && !st->teacher().empty();
            check(drawn, "each member of a secure session whose students write examples on their documents "
                "receives its teachers sealed for it and draws its own");
        }
        return input_bytes;
    }

    /*
        A session of secure aggregation that allows a noise multiplier of one at most: a student whose policy
        asks two leaves at the first round that names it, under the reason of its policy, and the three others
        sum their updates without it. A master refuses to describe a session whose rules ask every student a
        noise beyond its limit.
    */
    void secure_noise_limit()
    {
        memory_relay relay;
        const std::string session = new_identifier();
        session_settings settings;
        settings.secure_aggregation = true;
        settings.secure_stage_seconds = 600;
        settings.secure_noise_limit = 1;
        settings.uplink.keep_fraction = 0.25;
        settings.downlink.bits = 8;
        settings.downlink.keep_fraction = 1;
        settings.inner_steps = 4;
        settings.rounds = 2;
        settings.min_students = 3;
        settings.stop.plateau_rounds = 0;
        settings.stop.rejected_rounds = 0;
        settings.stop.divergence_rounds = 0;
        settings.stop.empty_days = 0;
        settings.stop.quorum_days = 0;
        settings.check();
        const size_t count = 4;
        std::vector<std::unique_ptr<cygnus_student>> models;
        for (size_t k = 0; k < count; ++k)
            models.emplace_back(new cygnus_student(texts[k % 3], static_cast<unsigned long>(61 + k)));
        std::vector<float> initial;
        cygnus_student seed_model(texts[0], 98);
        seed_model.get_parameters(initial);
        master_engine master(relay, session, seed_model.layout(), initial, settings);
        std::vector<std::unique_ptr<student_engine>> students;
        for (size_t k = 0; k < count; ++k)
        {
            student_privacy privacy;
            privacy.noise_multiplier = k + 1 == count ? 2.0 : 1.0;
            students.emplace_back(new student_engine(relay, session, master.sign_public(), master.agree_public(),
                *models[k], settings, privacy, static_cast<unsigned long>(70 + k)));
            master.admit(students.back()->sign_public(), students.back()->agree_public());
        }
        long long now = 1000;
        for (int iteration = 0; iteration < 100000 && !master.finished(); ++iteration)
        {
            bool moved = master.step(now);
            for (auto& st : students)
                moved = st->step(now) || moved;
            if (!moved)
                now += 60;
        }
        const std::vector<round_record>& h = master.history();
        bool three = h.size() >= 2;
        for (const round_record& r : h)
            three = three && r.updates == 3;
        const student_engine& noisy = *students.back();
        bool told = false;
        for (const std::string& why : noisy.refusals())
            told = told || why.find("beyond the limit") != std::string::npos;
        check(master.finished() && three && noisy.stopped() && noisy.end_reason() == "policy_changed" && told,
            "a student whose policy asks more noise than the secure session allows leaves it, and the others sum "
            "their updates without it");
        // Rules that ask every student a noise beyond the limit describe no session.
        master_engine other(relay, new_identifier(), seed_model.layout(), initial, settings);
        other.set_identity(key_pair::generate().private_pem());
        session_description d;
        d.title = "Session of the test";
        d.rules.privacy.noise_multiplier = 2;
        bool refused = false;
        try { other.description(d); }
        catch (const std::runtime_error&) { refused = true; }
        d.rules.privacy.noise_multiplier = 1;
        bool described = false;
        try { described = !other.description(d).empty(); }
        catch (const std::exception&) {}
        check(refused && described, "a master describes no secure session whose rules ask every student a noise "
            "beyond its limit");
    }

    // The settings of the small secure sessions below: rounds of four students at least, nothing that stops early.
    session_settings small_secure_settings(long long rounds)
    {
        session_settings settings;
        settings.secure_aggregation = true;
        settings.secure_stage_seconds = 600;
        settings.uplink.keep_fraction = 0.25;
        settings.downlink.bits = 8;
        settings.downlink.keep_fraction = 1;
        settings.inner_steps = 4;
        settings.rounds = rounds;
        settings.min_students = 4;
        settings.stop.plateau_rounds = 0;
        settings.stop.rejected_rounds = 0;
        settings.stop.divergence_rounds = 0;
        settings.stop.empty_days = 0;
        settings.stop.quorum_days = 0;
        settings.check();
        return settings;
    }

    /*
        What a member of a secure session spends of its privacy (0.12.0): the noise it adds itself, its multiplier
        spread over the threshold of the round, since a master that holds the other members of the threshold
        reads the update of one with that noise alone. The same five students, with a multiplier of one and votes
        randomized within a large bound, take one round with and without secure aggregation: each spends more in
        the secure round, where before 0.12.0 both rounds counted a release at the multiplier of the policy.
    */
    std::vector<double> spent_in_one_round(bool secure, size_t count, bool& whole)
    {
        memory_relay relay;
        const std::string session = new_identifier();
        session_settings settings = small_secure_settings(1);
        settings.secure_aggregation = secure;
        settings.check();
        std::vector<std::unique_ptr<cygnus_student>> models;
        for (size_t k = 0; k < count; ++k)
            models.emplace_back(new cygnus_student(texts[k % 3], static_cast<unsigned long>(131 + k)));
        std::vector<float> initial;
        cygnus_student seed_model(texts[0], 130);
        seed_model.get_parameters(initial);
        master_engine master(relay, session, seed_model.layout(), initial, settings);
        student_privacy privacy;
        privacy.noise_multiplier = 1;
        privacy.max_epsilon = 1e6;
        std::vector<std::unique_ptr<student_engine>> students;
        for (size_t k = 0; k < count; ++k)
        {
            students.emplace_back(new student_engine(relay, session, master.sign_public(), master.agree_public(),
                *models[k], settings, privacy, static_cast<unsigned long>(140 + k)));
            master.admit(students.back()->sign_public(), students.back()->agree_public());
        }
        long long now = 1000;
        for (int iteration = 0; iteration < 100000 && !master.finished(); ++iteration)
        {
            bool moved = master.step(now);
            for (auto& st : students)
                moved = st->step(now) || moved;
            if (!moved)
                now += 60;
        }
        whole = whole && master.finished() && master.history().size() == 1 &&
            master.history().back().updates == count;
        std::vector<double> spent;
        for (auto& st : students)
            spent.push_back(st->epsilon_spent());
        return spent;
    }

    void secure_budget_charges_own_noise()
    {
        const size_t count = 5;
        bool whole = true;
        const std::vector<double> secure = spent_in_one_round(true, count, whole);
        const std::vector<double> plain = spent_in_one_round(false, count, whole);
        bool more = secure.size() == count && plain.size() == count;
        for (size_t k = 0; more && k < count; ++k)
        {
            if (std::getenv("TEST_ROUND_VERBOSE"))
                std::printf("     spent secure %.4f plain %.4f\n", secure[k], plain[k]);
            more = std::isfinite(secure[k]) && std::isfinite(plain[k]) && secure[k] > plain[k] * 1.05;
        }
        check(whole && more, "each member of a secure round spends its privacy at the noise it adds itself, its "
            "multiplier spread over the threshold of the round, more than in the same round without secure "
            "aggregation");
    }

    /*
        A member whose agreement key is no point of P-256 (0.12.0), admitted from a request read before the
        check of the subscriptions: it leaves at the boundary where it would join, the master refusing it once,
        and the secure session goes on with the others to its last round.
    */
    void secure_member_with_invalid_key()
    {
        memory_relay relay;
        const std::string session = new_identifier();
        const session_settings settings = small_secure_settings(2);
        const size_t count = 5;
        std::vector<std::unique_ptr<cygnus_student>> models;
        for (size_t k = 0; k < count; ++k)
            models.emplace_back(new cygnus_student(texts[k % 3], static_cast<unsigned long>(151 + k)));
        std::vector<float> initial;
        cygnus_student seed_model(texts[0], 150);
        seed_model.get_parameters(initial);
        master_engine master(relay, session, seed_model.layout(), initial, settings);
        std::vector<std::unique_ptr<student_engine>> students;
        for (size_t k = 0; k < count; ++k)
        {
            students.emplace_back(new student_engine(relay, session, master.sign_public(), master.agree_public(),
                *models[k], settings, student_privacy(), static_cast<unsigned long>(160 + k)));
            std::string agree = students.back()->agree_public();
            // The last member gives the master a point off the curve: the last byte of its coordinate y changed.
            if (k + 1 == count)
                agree.back() = static_cast<char>(agree.back() ^ 1);
            master.admit(students.back()->sign_public(), agree);
        }
        long long now = 1000;
        bool thrown = false;
        try
        {
            for (int iteration = 0; iteration < 100000 && !master.finished(); ++iteration)
            {
                bool moved = master.step(now);
                for (auto& st : students)
                    moved = st->step(now) || moved;
                if (!moved)
                    now += 60;
            }
        }
        catch (const std::exception&)
        {
            thrown = true;
        }
        size_t refused = 0;
        for (const std::string& why : master.refusals())
            refused += why.find("no key of P-256") != std::string::npos;
        bool same = true;
        for (size_t k = 0; k + 1 < count; ++k)
            same = same && students[k]->state() == master.state();
        check(!thrown && master.finished() && master.history().size() == 2 && refused == 1 && same &&
            students.back()->state() != master.state(), "a member whose agreement key is no point of P-256 leaves "
            "where it would join, and the secure session goes on with the others");
    }

    // A trainable whose first step fails as a worker that the protection of the computer stopped.
    class flaky_trainable : public trainable
    {
    public:
        explicit flaky_trainable(trainable& inner) : inner_(inner) {}
        dlib::parameter_layout layout() override { return inner_.layout(); }
        void get_parameters(std::vector<float>& out) override { inner_.get_parameters(out); }
        void set_parameters(const std::vector<float>& in) override { inner_.set_parameters(in); }
        double train_step(std::vector<float>* squares) override
        {
            if (!failed)
            {
                failed = true;
                throw unavailable("the worker stopped");
            }
            return inner_.train_step(squares);
        }
        double evaluation_loss() override { return inner_.evaluation_loss(); }
        double tokens_per_step() override { return inner_.tokens_per_step(); }

        bool failed = false;

    private:
        trainable& inner_;
    };

    /*
        A member of a secure round whose worker stops during its training (0.12.0): the round is read again at its
        next step and trained again under the same seed, which the member has not released yet, and the round sums
        the updates of all its members.
    */
    void secure_member_trains_again()
    {
        memory_relay relay;
        const std::string session = new_identifier();
        const session_settings settings = small_secure_settings(1);
        const size_t count = 4;
        std::vector<std::unique_ptr<cygnus_student>> models;
        for (size_t k = 0; k < count; ++k)
            models.emplace_back(new cygnus_student(texts[k % 3], static_cast<unsigned long>(191 + k)));
        flaky_trainable flaky(*models[0]);
        std::vector<float> initial;
        cygnus_student seed_model(texts[0], 190);
        seed_model.get_parameters(initial);
        master_engine master(relay, session, seed_model.layout(), initial, settings);
        std::vector<std::unique_ptr<student_engine>> students;
        for (size_t k = 0; k < count; ++k)
        {
            trainable& model = k == 0 ? static_cast<trainable&>(flaky) : *models[k];
            students.emplace_back(new student_engine(relay, session, master.sign_public(), master.agree_public(),
                model, settings, student_privacy(), static_cast<unsigned long>(200 + k)));
            master.admit(students.back()->sign_public(), students.back()->agree_public());
        }
        long long now = 1000;
        size_t stopped = 0;
        for (int iteration = 0; iteration < 100000 && !master.finished(); ++iteration)
        {
            bool moved = master.step(now);
            for (auto& st : students)
            {
                try
                {
                    moved = st->step(now) || moved;
                }
                catch (const unavailable&)
                {
                    ++stopped;
                }
            }
            if (!moved)
                now += 60;
        }
        size_t refused = 0;
        for (const std::string& why : students[0]->refusals())
            refused += why.find("released already") != std::string::npos;
        check(flaky.failed && stopped == 1 && refused == 0 && master.finished() && master.history().size() == 1 &&
            master.history().back().updates == count && students[0]->state() == master.state(),
            "a member of a secure round whose worker stopped trains the round again under the same seed, and the "
            "round sums the updates of all its members");
    }

    // A trainable whose parameters, read once after its first steps, hold a value that is not finite.
    class poisoned_trainable : public trainable
    {
    public:
        explicit poisoned_trainable(trainable& inner) : inner_(inner) {}
        dlib::parameter_layout layout() override { return inner_.layout(); }
        void get_parameters(std::vector<float>& out) override
        {
            inner_.get_parameters(out);
            if (steps > 0 && !poisoned && !out.empty())
            {
                out[0] = std::numeric_limits<float>::quiet_NaN();
                poisoned = true;
            }
        }
        void set_parameters(const std::vector<float>& in) override { inner_.set_parameters(in); }
        double train_step(std::vector<float>* squares) override
        {
            ++steps;
            return inner_.train_step(squares);
        }
        double evaluation_loss() override { return inner_.evaluation_loss(); }
        double tokens_per_step() override { return inner_.tokens_per_step(); }

        long long steps = 0;
        bool poisoned = false;

    private:
        trainable& inner_;
    };

    /*
        A member of a secure round whose update holds a value that is not finite (0.12.0): it releases nothing in
        that round, the others sum their updates, and it takes part in the next round again.
    */
    void secure_member_with_non_finite_update()
    {
        memory_relay relay;
        const std::string session = new_identifier();
        const session_settings settings = small_secure_settings(2);
        const size_t count = 4;
        std::vector<std::unique_ptr<cygnus_student>> models;
        for (size_t k = 0; k < count; ++k)
            models.emplace_back(new cygnus_student(texts[k % 3], static_cast<unsigned long>(211 + k)));
        poisoned_trainable poisoned(*models[0]);
        std::vector<float> initial;
        cygnus_student seed_model(texts[0], 210);
        seed_model.get_parameters(initial);
        master_engine master(relay, session, seed_model.layout(), initial, settings);
        std::vector<std::unique_ptr<student_engine>> students;
        for (size_t k = 0; k < count; ++k)
        {
            trainable& model = k == 0 ? static_cast<trainable&>(poisoned) : *models[k];
            students.emplace_back(new student_engine(relay, session, master.sign_public(), master.agree_public(),
                model, settings, student_privacy(), static_cast<unsigned long>(220 + k)));
            master.admit(students.back()->sign_public(), students.back()->agree_public());
        }
        long long now = 1000;
        bool thrown = false;
        try
        {
            for (int iteration = 0; iteration < 200000 && !master.finished(); ++iteration)
            {
                bool moved = master.step(now);
                for (auto& st : students)
                    moved = st->step(now) || moved;
                if (!moved)
                    now += 60;
            }
        }
        catch (const std::exception&)
        {
            thrown = true;
        }
        size_t refused = 0;
        for (const std::string& why : students[0]->refusals())
            refused += why.find("not finite") != std::string::npos;
        const std::vector<round_record>& h = master.history();
        check(!thrown && poisoned.poisoned && refused == 1 && master.finished() && h.size() == 2 &&
            h[0].updates == count - 1 && h[1].updates == count && students[0]->state() == master.state(),
            "a member of a secure round whose update holds a value that is not finite releases nothing in that round, "
            "and takes part in the next one");
    }

    // A relay that hands every chunk back with one byte more than it stored.
    class padding_relay : public memory_relay
    {
    public:
        bool get_chunk(const std::string& session, const std::string& object_id, size_t index,
            std::string& bytes) override
        {
            if (!memory_relay::get_chunk(session, object_id, index, bytes))
                return false;
            if (pad)
                bytes.push_back('x');
            return true;
        }

        bool pad = true;
    };

    /*
        Chunks that differ from the manifest of their object (0.12.0): a reader checks each one as it arrives and
        stops at the first, so that no object is opened from chunks larger than its manifest declares. The students
        refuse the state while the relay pads its chunks, and take it once the relay hands them back as stored.
    */
    void chunks_beyond_their_manifest()
    {
        padding_relay relay;
        const std::string session = new_identifier();
        session_settings settings;
        settings.inner_steps = 4;
        settings.rounds = 1;
        settings.min_students = 2;
        settings.stop.plateau_rounds = 0;
        settings.stop.rejected_rounds = 0;
        settings.stop.divergence_rounds = 0;
        settings.stop.empty_days = 0;
        settings.stop.quorum_days = 0;
        settings.check();
        const size_t count = 3;
        std::vector<std::unique_ptr<cygnus_student>> models;
        for (size_t k = 0; k < count; ++k)
            models.emplace_back(new cygnus_student(texts[k % 3], static_cast<unsigned long>(171 + k)));
        std::vector<float> initial;
        cygnus_student seed_model(texts[0], 170);
        seed_model.get_parameters(initial);
        master_engine master(relay, session, seed_model.layout(), initial, settings);
        std::vector<std::unique_ptr<student_engine>> students;
        for (size_t k = 0; k < count; ++k)
        {
            students.emplace_back(new student_engine(relay, session, master.sign_public(), master.agree_public(),
                *models[k], settings, student_privacy(), static_cast<unsigned long>(180 + k)));
            master.admit(students.back()->sign_public(), students.back()->agree_public());
        }
        long long now = 1000;
        bool thrown = false;
        auto run = [&](int iterations) {
            try
            {
                for (int iteration = 0; iteration < iterations && !master.finished(); ++iteration)
                {
                    bool moved = master.step(now);
                    for (auto& st : students)
                        moved = st->step(now) || moved;
                    if (!moved)
                        now += 60;
                }
            }
            catch (const std::exception&)
            {
                thrown = true;
            }
        };
        run(400);
        size_t told = 0;
        bool none = true;
        for (auto& st : students)
        {
            for (const std::string& why : st->refusals())
                told += why.find("differs from its manifest") != std::string::npos;
            none = none && st->state() != master.state();
        }
        check(!thrown && told >= count && none && !master.finished(), "students refuse the chunks that differ from "
            "the manifest of their object, each checked as it arrives");
        relay.pad = false;
        run(100000);
        bool same = true;
        for (auto& st : students)
            same = same && st->state() == master.state();
        check(!thrown && master.finished() && same, "and take the state once the relay hands the chunks back as "
            "they were stored");
    }

    /*
        The four words of the protection of the documents of a computer: each bounded level holds forty
        iterations of a session at least, an update and a vote each, the vote at the epsilon a student takes
        when its policy names none, and stops before a hundred; none bounds nothing.
    */
    void protection_levels_hold_a_session()
    {
        bool none = protection_levels[0].noise_floor == 0 && protection_levels[0].max_epsilon == 0 &&
            protection_level_of(0, 0) == 0 && protection_level_of(1, 10) == -1;
        std::string held;
        bool each = true;
        for (int k = 1; k < protection_level_count; ++k)
        {
            const protection_level& level = protection_levels[k];
            const double vote = 1.0 / level.noise_floor;
            dlib::privacy_accountant spent;
            int rounds = 0;
            while (rounds < 100)
            {
                dlib::privacy_accountant next = spent;
                next.add_gaussian(level.noise_floor);
                next.add_pure(vote);
                if (next.epsilon(1e-6) > level.max_epsilon)
                    break;
                spent = next;
                ++rounds;
            }
            held += (held.empty() ? "" : ", ") + std::to_string(rounds);
            each = each && rounds >= 40 && rounds < 100 && protection_level_of(level.noise_floor,
                level.max_epsilon) == k;
        }
        check(none && each, "each level of protection holds a session of forty iterations, and none bounds nothing (" +
            held + ")");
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
        const key_pair who = key_pair::generate();
        master.set_identity(who.private_pem());
        const envelope desc = open_description(master.description(d), session,
            follow_acts(fingerprint_of(who.public_der()), std::vector<std::string>()));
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
            students.back()->subscribe(offer);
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

    // A relay that counts the deposits of each box, those of the students as "s.".
    class counting_relay : public memory_relay
    {
    public:
        long long deposit(const std::string& session, const std::string& box, const std::string& blob) override
        {
            ++deposits[box.compare(0, 2, "s.") == 0 ? std::string("s.") : box];
            return memory_relay::deposit(session, box, blob);
        }
        std::map<std::string, size_t> deposits;
    };

    // The refusal of a relay that knows the key of a request no more.
    class forgotten_key : public relay_unavailable
    {
    public:
        forgotten_key() : relay_unavailable("this installation has no right on this box") {}
        bool transient() const override { return false; }
        bool answered() const override { return true; }
        bool forgotten() const override { return true; }
    };

    // A relay that forgets the keys of the requests once forget is set.
    class forgetting_relay : public memory_relay
    {
    public:
        std::vector<std::pair<long long, std::string>> collect(const std::string& session, const std::string& box,
            long long after) override
        {
            if (forget && box.compare(0, 2, "s.") == 0)
                throw forgotten_key();
            return memory_relay::collect(session, box, after);
        }
        bool forget = false;
    };

    /*
        The flows of 0.10.0. A paused session tells its members once to read their boxes at the slowest pace of a
        round, and renews their lease once a day; a member reports once a day while it sends its master nothing,
        and not while its updates reach it; a round brings its own pace back. A request its master leaves
        unanswered reads its box once a quarter of a round after a day, and one the relay forgot ends, nothing sent.
    */
    void flows_of_a_session()
    {
        counting_relay relay;
        const std::string session = new_identifier();
        session_settings settings;
        settings.uplink.bits = 8;
        settings.uplink.keep_fraction = 1;
        settings.downlink.bits = 8;
        settings.downlink.keep_fraction = 1;
        settings.inner_steps = 4;
        settings.rounds = 20;
        settings.min_students = 2;
        settings.round_seconds = 600;
        std::vector<float> initial;
        cygnus_student seed_model(texts[0], 99);
        seed_model.get_parameters(initial);
        master_engine master(relay, session, seed_model.layout(), initial, settings);
        subscription_rules rules;
        rules.automatic = true;
        master.set_subscription_rules(rules);
        student_privacy privacy;
        privacy.local_data = false;
        cygnus_student first_model(texts[0], 21), second_model(texts[1], 22);
        student_engine first(relay, session, master.sign_public(), master.agree_public(), first_model, settings,
            privacy, 31);
        student_engine second(relay, session, master.sign_public(), master.agree_public(), second_model, settings,
            privacy, 32);
        subscription_offer offer;
        offer.memory_mb = 4096;
        offer.tokens_per_second = 100;
        long long now = 1000;
        const auto run_for = [&](long long seconds) {
            const long long until = now + seconds;
            for (int k = 0; k < 200000 && now < until; ++k)
            {
                bool moved = master.step(now);
                moved = first.step(now) || moved;
                moved = second.step(now) || moved;
                if (!moved)
                    now += 60;
            }
        };
        master.pause();
        first.subscribe(offer);
        second.subscribe(offer);
        run_for(2 * 3600);
        const long long slowest = std::max<long long>(10, std::min<long long>(3600, settings.round_seconds / 4));
        check(first.accepted() && second.accepted() && relay.deposits["all"] == 1 &&
              first.poll_after(now) == slowest && second.poll_after(now) == slowest,
            "a paused session tells its members once to read their boxes at the slowest pace of a round (" +
            std::to_string(relay.deposits["all"]) + " messages to all, a pace of " +
            std::to_string(first.poll_after(now)) + " s)");
        run_for(26 * 3600);
        check(first.reports_sent() == 1 && second.reports_sent() == 1 && relay.deposits["all"] == 2,
            "a member that sends its master nothing for a day reports once, and a paused master renews the lease of "
            "its members once a day (" + std::to_string(first.reports_sent()) + " reports, " +
            std::to_string(relay.deposits["all"]) + " messages to all)");
        // One round, then the pause again once it is announced.
        master.resume();
        for (int k = 0; k < 10000 && master.history().empty(); ++k)
        {
            bool moved = master.step(now);
            moved = first.step(now) || moved;
            moved = second.step(now) || moved;
            if (!moved)
                now += 10;
        }
        const long long round_pace = first.poll_after(now);
        master.pause();
        for (int k = 0; k < 10000 && (master.awaiting() || master.history().back().updates < 2); ++k)
        {
            bool moved = master.step(now);
            moved = first.step(now) || moved;
            moved = second.step(now) || moved;
            if (!moved)
                now += 10;
        }
        check(master.history().size() == 1 && master.history()[0].updates == 2 && round_pace > 0 &&
              round_pace < slowest, "a round brings its own pace back (" + std::to_string(round_pace) + " s)");
        run_for(23 * 3600);
        check(first.reports_sent() == 1 && second.reports_sent() == 1,
            "a member whose update reached its master within the day sends no report");
        run_for(2 * 3600);
        check(first.reports_sent() == 2 && second.reports_sent() == 2,
            "it reports again a day after its last update");

        // The storage of the computer (0.10.0): a worse state at once, a better one ten minutes later at the soonest.
        const auto storage_of = [&](const std::string& key) {
            for (const master_engine::member_state& m : master.pool())
                if (m.key_id == key)
                    return m.storage;
            return std::string("?");
        };
        first.set_storage("full");
        run_for(120);
        const bool full_told = first.reports_sent() == 3 && storage_of(first.key_id()) == "full";
        first.set_storage("low");
        run_for(120);
        const bool low_waits = first.reports_sent() == 3 && storage_of(first.key_id()) == "full";
        run_for(600);
        check(full_told && low_waits && first.reports_sent() == 4 && storage_of(first.key_id()) == "low" &&
              storage_of(second.key_id()) == "ok" && second.reports_sent() == 2,
            "a member whose storage gets worse tells its master at once, a better state ten minutes later at the "
            "soonest, and the pool of the master shows it");
        // A student restored with the storage it told reports nothing of it (D10).
        memory_checkpoint_store first_store;
        first.checkpoint(first_store);
        const std::unique_ptr<student_engine> again = student_engine::restore(relay, first_model, first_store);
        again->set_storage("low");
        for (const long long until = now + 900; now < until; now += 60)
        {
            master.step(now);
            again->step(now);
            second.step(now);
        }
        check(again->reports_sent() == 0 && storage_of(first.key_id()) == "low",
            "a student restored with the storage it told sends no report of it");

        /*
            The configuration of the students (0.14.0): each member receives a revision sealed for it, a revision at
            or below the one held changes nothing, and the state a computer tells reaches the pool of its master, a new
            revision at once and any other change ten minutes after the last such report at the soonest.
        */
        {
            const auto managed_of = [&](const std::string& key) {
                for (const master_engine::member_state& m : master.pool())
                    if (m.key_id == key)
                        return m.managed;
                return json();
            };
            json given = json::object();
            given["revision"] = 40;
            given["configuration"] = json::parse_or_null(R"({"policy":{"max_file_mb":30},"collection":true})");
            master.set_managed(given);
            run_for(120);
            const bool received = first.managed_body()["revision"].as_int() == 40 &&
                second.managed_body()["revision"].as_int() == 40;
            json older = given;
            older["revision"] = 39;
            older["configuration"] = json::parse_or_null(R"({"collection":false})");
            master.set_managed(older);
            run_for(120);
            const long long first_reports = first.reports_sent();
            json state = json::parse_or_null(R"({"follow":true,"revision":40,"deviations":[],"unread":[],)"
                R"("import_unread":false})");
            first.set_managed_state(state);
            run_for(120);
            const bool told = managed_of(first.key_id()) == state && first.reports_sent() == first_reports + 1;
            json drift = state;
            drift["deviations"] = json::parse_or_null(R"(["policy.max_file_mb"])");
            first.set_managed_state(drift);
            run_for(120);
            const bool waits = managed_of(first.key_id()) == state;
            run_for(600);
            check(received && master.managed()["revision"].as_int() == 40 &&
                  first.managed_body()["configuration"] == given["configuration"] && told && waits &&
                  managed_of(first.key_id()) == drift && managed_of(second.key_id()).is_null(),
                "the configuration of the students reaches each member, an older revision changing nothing, and the "
                "state of a computer reaches its master, a revision at once and a drift ten minutes later");
            // A configuration near its bound in bytes fits the message of each member.
            json folders = json::array();
            for (int k = 0; k < 48; ++k)
            {
                const std::string name(200, static_cast<char>('a' + k % 26));
                folders.push_back("%DOCUMENTS%/" + name + "/" + name + "/" + name + "/" + name);
            }
            json nearly_full = json::object();
            nearly_full["revision"] = 41;
            nearly_full["configuration"] = json::object();
            nearly_full["configuration"]["folders"] = json::object();
            nearly_full["configuration"]["folders"]["included_folders"] = folders;
            master.set_managed(nearly_full);
            run_for(120);
            check(nearly_full["configuration"].dump().size() > managed_configuration::max_bytes - 2000 &&
                  first.managed_body()["revision"].as_int() == 41 && second.managed_body()["revision"].as_int() == 41,
                "a configuration near its bound in bytes reaches each member");
        }

        // A request its master leaves unanswered, then one the relay forgets.
        forgetting_relay quiet;
        const std::string other = new_identifier();
        cygnus_student third_model(texts[2], 23);
        student_engine waiting(quiet, other, master.sign_public(), master.agree_public(), third_model, settings,
            privacy, 33);
        waiting.subscribe(offer);
        waiting.step(5000);
        const long long early = waiting.poll_after(5000 + 3600);
        waiting.step(5000 + 86401);
        check(early == 0 && waiting.poll_after(5000 + 86401) == slowest,
            "a request its master leaves unanswered reads its box once a quarter of a round after a day");
        quiet.forget = true;
        waiting.step(5000 + 86500);
        check(waiting.stopped() && waiting.end_reason() == "lease_expired" && waiting.queued() == 0,
            "a request the relay forgot ends here, nothing sent");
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

        const size_t whole_inputs = secure_aggregation_session(0);
        secure_aggregation_session(1);
        secure_aggregation_session(0, true);
        // By fragments, a masked input holds the coordinates of the fragment of its round alone.
        const size_t fragment_inputs = secure_aggregation_session(0, false, 3);
        check(fragment_inputs > 0 && fragment_inputs < whole_inputs, "the masked inputs of a secure session by "
            "three fragments hold the coordinates of a fragment alone (" + std::to_string(fragment_inputs) +
            " bytes against " + std::to_string(whole_inputs) + ")");
        secure_noise_limit();
        secure_budget_charges_own_noise();
        secure_member_with_invalid_key();
        secure_member_trains_again();
        secure_member_with_non_finite_update();
        chunks_beyond_their_manifest();
        teachers_of_a_distillation();
        contribution_scores();
        quota_holds_rounds();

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
        computers_and_departures();
        silent_cohort(false);
        silent_cohort(true);
        silent_cohort(true, 1);
        bounded_extension();
        master_data_session();
        adaptive_clipping(true, 4, 0.4, false);
        adaptive_clipping(false, 4, 0.4, false);
        adaptive_clipping(false, 12, 1.0, false);
        adaptive_clipping(true, 4, 0.4, true);
        clipping_needs_a_cohort();
        clipping_on_local_documents();
        budget_of_a_schema();
        protection_levels_hold_a_session();
        federated_against_alone();
        fragments_session();
        session_tokenizer();
        flaky_network();
        flows_of_a_session();
    }
    catch (const std::exception& e)
    {
        check(false, std::string("unexpected exception: ") + e.what());
    }
    std::printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
