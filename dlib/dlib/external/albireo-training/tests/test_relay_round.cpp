// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    Checks a federated session through the relay of the website (relay/api/training/v1) running on a
    server of PHP and MySQL:
        test_relay_round <address of the relay>      e.g. http://127.0.0.1:8099/api/training/v1/
    A master and three students, each an installation of its own with its token, meet in a session of
    the infrastructure of the master, which the lookup identifier derived from the fingerprint of its
    identity finds and a directory without that identifier does not list. The master names its session
    and publishes its description signed by its identity; each student finds the session by the lookup
    identifier, opens the description against the identity it pinned, subscribes and runs in a thread
    of its own, speaking to the relay over HTTP only. The relay names its routes of version 0.10.0,
    and a member reads its boxes and its room in one request. An installation without the key of the
    infrastructure cannot join the session on the relay. The session
    trains a small form of Cygnus for five rounds; one student leaves after the second, and the relay
    then refuses it the box of all. The two others end with the state of the master to the last bit,
    an installation that is no member reads nothing, and once the master closes the session the relay
    takes nothing more. A second session aggregates the updates of three students securely through the
    relay: its rounds take their steps and the students end with the state of the master.
*/
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <utility>
#include <dlib/dnn.h>
#include "../../albireo/host/crypto.h"
#include "../core/http_relay.h"
#include "../core/keys.h"
#include "../core/identity.h"
#include "../core/round.h"
#include "../core/wire.h"
#include "small_student.h"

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

    long long seconds()
    {
        return std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    }

    /*
        A session of three students whose updates the master aggregates securely, every engine an
        installation of its own on the relay, the students in threads of their own: the roster, the boxes of
        the shares, the masked inputs and what the survivors reveal all go through the relay.
    */
    void secure_session(const std::string& base, const key_pair& identity, const identity_state& pinned,
        const infrastructure_keys& infra)
    {
        http_relay master_relay(base, to_hex(random_bytes(32)));
        master_relay.register_installation();
        session_settings settings;
        settings.uplink.bits = 8;
        settings.uplink.keep_fraction = 1;
        settings.downlink.bits = 8;
        settings.downlink.keep_fraction = 1;
        settings.inner_steps = 6;
        settings.rounds = 3;
        settings.round_seconds = std::getenv("TEST_RELAY_SHORT") ? 120 : 600;
        settings.min_students = 3;
        settings.secure_aggregation = true;
        settings.secure_stage_seconds = 120;
        std::vector<float> initial;
        cygnus_student seed_model(texts[0], 98);
        seed_model.get_parameters(initial);
        const std::string session = new_identifier();
        master_engine master(master_relay, session, seed_model.layout(), initial, settings);
        master.set_identity(identity.private_pem());
        subscription_rules rules;
        rules.automatic = true;
        master.set_subscription_rules(rules);
        session_description d;
        d.title = "Secure session of the relay test";
        master_relay.create_session(infra.lookup_id, master.description(d), session, infra.join_key);

        student_privacy privacy;
        subscription_offer offer;
        offer.memory_mb = 4096;
        offer.tokens_per_second = 100;
        std::vector<std::unique_ptr<cygnus_student>> models;
        std::vector<std::unique_ptr<http_relay>> relays;
        std::vector<std::unique_ptr<student_engine>> students;
        for (int k = 0; k < 3; ++k)
        {
            relays.emplace_back(new http_relay(base, to_hex(random_bytes(32))));
            relays.back()->register_installation();
            std::string stored;
            for (const auto& entry : relays.back()->directory(infra.lookup_id))
                if (entry.session == session)
                    stored = entry.description;
            const envelope desc = open_description(stored, session, pinned);
            models.emplace_back(new cygnus_student(texts[k], 41 + k));
            students.emplace_back(new student_engine(*relays.back(), session,
                base64_decode(desc.body["keys"]["sign"].as_string()),
                base64_decode(desc.body["keys"]["agree"].as_string()),
                *models.back(), session_settings::from_description(desc.body), privacy, 15 + k));
            relays.back()->set_join_key(session, infra.join_key);
            students.back()->subscribe(offer);
        }
        std::atomic<bool> done(false);
        std::atomic<int> errors(0);
        std::vector<std::thread> threads;
        for (auto& s : students)
        {
            student_engine* engine = s.get();
            threads.emplace_back([engine, &done, &errors] {
                while (!done)
                {
                    try
                    {
                        if (!engine->step(seconds()))
                            std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    }
                    catch (const std::exception&)
                    {
                        ++errors;
                        std::this_thread::sleep_for(std::chrono::milliseconds(200));
                    }
                }
            });
        }
        const auto start = std::chrono::steady_clock::now();
        while (!master.finished() && std::chrono::steady_clock::now() - start < std::chrono::minutes(10))
        {
            try
            {
                if (!master.step(seconds()))
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            catch (const std::exception& e)
            {
                std::printf("     secure master: %s\n", e.what());
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
            }
        }
        std::this_thread::sleep_for(std::chrono::seconds(2));
        done = true;
        for (auto& t : threads)
            t.join();
        size_t accepted = 0;
        for (const round_record& r : master.history())
        {
            std::printf("     secure round %lld  %s  step %.2f  updates %zu  evaluations %zu\n", r.round,
                r.accepted ? "accepted" : "rejected", r.step, r.updates, r.evaluations);
            accepted += r.accepted ? 1 : 0;
        }
        for (size_t i = 0; i < master.refusals().size() && i < 6; ++i)
            std::printf("     secure master refused: %s\n", master.refusals()[i].c_str());
        bool same = true;
        for (auto& s : students)
            same = same && s->state() == master.state();
        check(master.finished() && accepted >= 2 && same && errors == 0, "a session whose master aggregates the "
            "updates of three students securely runs its rounds through the relay, every student on the state of "
            "the master");
        master_relay.close(session);
    }
}

int main(int argc, char** argv)
{
#if defined(SIGPIPE)
    // A request that a stop ends may still write to its socket, shut down meanwhile: the error tells it, as on
    // Windows, and no signal ends the program (0.10.0).
    std::signal(SIGPIPE, SIG_IGN);
#endif
    if (argc < 2)
    {
        std::printf("usage: test_relay_round <address of the relay>\n");
        return 2;
    }
    const std::string base = argv[1];
    try
    {
        http_relay master_relay(base, to_hex(random_bytes(32)));
        check(master_relay.register_installation().size() == 32, "the master registers its installation");
        // Every answer of the relay names the routes of this version, which the client takes up (0.10.0).
        check(master_relay.feature("poll") && master_relay.feature("bans"),
            "the relay names its routes poll and bans, which the client takes up");
        // The identity of the master of this infrastructure: its fingerprint derives where the relay
        // lists its sessions and what writes a subscription to them, and every student pins it.
        const key_pair identity = key_pair::generate();
        const identity_state pinned = follow_acts(fingerprint_of(identity.public_der()),
            std::vector<std::string>());
        const infrastructure_keys infra = derive_infrastructure_keys(pinned.fingerprint);

        session_settings settings;
        settings.uplink.bits = 8;
        settings.uplink.keep_fraction = 1;
        settings.downlink.bits = 8;
        settings.downlink.keep_fraction = 1;
        settings.inner_steps = 6;
        settings.rounds = 5;
        settings.round_seconds = std::getenv("TEST_RELAY_SHORT") ? 120 : 600;
        settings.min_students = 2;
        std::vector<float> initial;
        cygnus_student seed_model(texts[0], 99);
        seed_model.get_parameters(initial);
        // The master names its session, so that its description names it too, then creates it.
        const std::string session = new_identifier();
        master_engine master(master_relay, session, seed_model.layout(), initial, settings);
        master.set_identity(identity.private_pem());
        subscription_rules rules;
        rules.automatic = true;
        master.set_subscription_rules(rules);
        session_description d;
        d.title = "Session of the relay test";
        check(master_relay.create_session(infra.lookup_id, master.description(d), session, infra.join_key) == session,
            "the master creates the session it names");
        bool taken = false;
        try
        {
            master_relay.create_session(infra.lookup_id, "another description", session, infra.join_key);
        }
        catch (const relay_failure& f) { taken = f.status() == 409; }
        check(taken, "a name already taken is refused");

        student_privacy privacy;
        privacy.local_data = false;
        subscription_offer offer;
        offer.memory_mb = 4096;
        offer.tokens_per_second = 100;
        std::vector<std::unique_ptr<cygnus_student>> models;
        std::vector<std::unique_ptr<http_relay>> relays;
        std::vector<std::unique_ptr<student_engine>> students;
        bool described = true, outsider_refused = false;
        for (int k = 0; k < 5; ++k)
        {
            // Each student finds the session by the lookup identifier and reads the keys of the master.
            relays.emplace_back(new http_relay(base, to_hex(random_bytes(32))));
            relays.back()->register_installation();
            std::string stored;
            for (const auto& entry : relays.back()->directory(infra.lookup_id))
                if (entry.session == session)
                    stored = entry.description;
            const envelope desc = open_description(stored, session, pinned);
            described = described && desc.session == session;
            models.emplace_back(new cygnus_student(texts[k % 3], 11 + k));
            students.emplace_back(new student_engine(*relays.back(), session,
                base64_decode(desc.body["keys"]["sign"].as_string()),
                base64_decode(desc.body["keys"]["agree"].as_string()),
                *models.back(), settings, privacy, 5 + k));
            // The fourth writes with the key of another infrastructure: the relay does not let it join.
            // The fifth joins, and its master excludes it during the session.
            const infrastructure_keys keys = k != 3 ? infra
                : derive_infrastructure_keys(fingerprint_of(key_pair::generate().public_der()));
            relays.back()->set_join_key(session, keys.join_key);
            try
            {
                students.back()->subscribe(offer);
            }
            catch (const relay_failure& f)
            {
                if (k != 3)
                    std::printf("     student %d: %s (%d %s)\n", k, f.what(), f.status(), f.code().c_str());
                outsider_refused = outsider_refused || (k == 3 && f.status() == 403);
            }
        }
        check(described, "every student finds the session of the master it pinned and opens its description");
        check(outsider_refused, "an installation that writes with another key of infrastructure cannot join");

        http_relay outsider(base, to_hex(random_bytes(32)));
        outsider.register_installation();
        bool refused = false;
        try { outsider.collect(session, "all", 0); }
        catch (const relay_failure& f) { refused = f.status() == 403; }
        check(refused, "an installation that is no member reads nothing");
        // A member reads its own box, the box of all and its room in one request (0.10.0).
        {
            relay_poll_request q;
            q.boxes.push_back(std::make_pair("s." + students[0]->key_id(), 0LL));
            q.boxes.push_back(std::make_pair(std::string("all"), 0LL));
            q.space = true;
            const unsigned long long before = relays[0]->requests();
            const relay_poll_answer a = relays[0]->poll(session, q);
            check(relays[0]->requests() - before == 1 && a.messages.size() == 2 && a.refused.size() == 2 &&
                !a.refused[0] && !a.refused[1] && !a.closed && a.space.objects > 0,
                "a member reads its boxes and its room in one request");
        }

        std::atomic<bool> done(false);
        std::atomic<int> errors(0);
        std::atomic<bool> leave(false), left(false);
        std::vector<std::thread> threads;
        // The fourth never joined: it does not run.
        for (size_t k = 0; k < 5; ++k)
        {
            if (k == 3)
                continue;
            student_engine* engine = students[k].get();
            const bool leaver = k == 1;
            threads.emplace_back([engine, leaver, &done, &errors, &leave, &left] {
                while (!done)
                {
                    try
                    {
                        if (leaver && leave && !left)
                        {
                            engine->unsubscribe("student_left");
                            left = true;
                        }
                        if (!engine->step(seconds()))
                            std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    }
                    catch (const std::exception&)
                    {
                        ++errors;
                        std::this_thread::sleep_for(std::chrono::milliseconds(200));
                    }
                }
            });
        }
        const auto start = std::chrono::steady_clock::now();
        bool excluded = false;
        while (!master.finished() && std::chrono::steady_clock::now() - start < std::chrono::minutes(10))
        {
            try
            {
                if (master.history().size() >= 3)
                    leave = true;
                if (!excluded && master.history().size() >= 2)
                    excluded = master.exclude(students[4]->key_id(), "harmful_updates");
                if (!master.step(seconds()))
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            catch (const std::exception& e)
            {
                std::printf("     master: %s\n", e.what());
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
            }
        }
        // The students take the last decision before they stop.
        std::this_thread::sleep_for(std::chrono::seconds(2));
        done = true;
        for (auto& t : threads)
            t.join();

        for (size_t k = 0; k < 5; ++k)
        {
            if (k == 3)
                continue;
            std::printf("     student %zu: accepted %d, round %lld, stopped %d, %zu refusal(s)\n", k,
                students[k]->accepted() ? 1 : 0, students[k]->round(), students[k]->stopped() ? 1 : 0,
                students[k]->refusals().size());
            for (size_t i = 0; i < students[k]->refusals().size() && i < 4; ++i)
                std::printf("       %s\n", students[k]->refusals()[i].c_str());
        }
        for (size_t i = 0; i < master.refusals().size() && i < 6; ++i)
            std::printf("     master refused: %s\n", master.refusals()[i].c_str());
        size_t accepted = 0;
        for (const round_record& r : master.history())
        {
            std::printf("     round %lld  loss %.4f  %s  step %.2f  updates %zu  evaluations %zu\n", r.round, r.loss,
                r.accepted ? "accepted" : "rejected", r.step, r.updates, r.evaluations);
            accepted += r.accepted ? 1 : 0;
        }
        check(master.finished() && accepted >= 3, "the session runs its rounds through the relay");
        check(master.history().back().loss < master.history().front().loss, "the loss goes down");
        // The messages of the excluded student still on their way are refused as those of a key removed from the
        // session, and the master refuses nothing else: no message reaches it from a key that never was a member.
        bool other = false;
        for (const std::string& r : master.refusals())
            other = other || r.find("message of a key removed from the session") == std::string::npos;
        check(!students[3]->accepted() && !other, "the master never heard of the outsider");
        check(students[0]->state() == master.state() && students[2]->state() == master.state(),
            "the students that stay end with the state of the master, to the last bit");
        check(left && students[1]->stopped() && master.members() == 2 && master.history().back().updates == 2,
            "the student that leaves is no member any more");
        refused = false;
        try { relays[1]->collect(session, "all", 0); }
        catch (const relay_failure& f) { refused = f.status() == 403; }
        check(refused, "the relay refuses the box of all to the student that left");
        check(excluded && students[4]->stopped() && students[4]->end_reason() == "harmful_updates",
            "the student its master excludes reads its exclusion through the relay and stops");
        refused = false;
        try { relays[4]->collect(session, "all", 0); }
        catch (const relay_failure& f) { refused = f.status() == 403; }
        check(refused, "the relay refuses the box of all to the student excluded");
        check(errors == 0, "no request of a student failed");

        master_relay.close(session);
        refused = false;
        try { relays[0]->deposit(session, "master", "late"); }
        catch (const relay_failure& f) { refused = f.status() == 410; }
        check(refused && master_relay.describe(session).state == "closed", "a closed session takes nothing more");
        secure_session(base, identity, pinned, infra);
    }
    catch (const std::exception& e)
    {
        check(false, std::string("unexpected exception: ") + e.what());
    }
    std::printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
