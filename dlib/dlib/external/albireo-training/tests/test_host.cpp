// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    Checks the roles of the computers as the service holds them, through a running relay:
        test_host <address of the relay> <worker program> <scratch folder>
    Three hosts, each with the folder of its state, its workspace and its journal: a master and two
    students, whose models two workers compute as child processes, each on the corpus its host builds
    from a folder of documents of its own. The master takes the lead of its infrastructure, whose
    fingerprint the students pin, and creates a session under a name of its own; each student finds
    the session under the lookup that fingerprint derives, opens its description signed by the
    identity of the master and subscribes, admitted by its master. The session trains the small form
    of Cygnus for six rounds through the relay. The host of the master and the host of a student go
    down in the middle of the session, and hosts started again on their folders go on from their
    checkpoints. Every student ends on the state of the master, its subscription purged (record,
    checkpoint and files of the workspace); the master exports its model and its report, then purges
    the area of the workspace that holds its checkpoint. A session the directory does not list is not
    joined, and a student joined twice is refused. A third student that joins without documents, so that
    nothing of its subscription leaves the computer, then leaves, its host going down before the
    request is applied: the host started again ends the subscription at once, purges it, and the master
    never hears of it. A session on the data of its master splits them between two students,
    and a distillation brings the dialogues of its master, refused without them. Computers that take
    part on their own ask to join each session of their master under the name their administrator gives
    them and wait for it: the master assigns one and excludes the other, which is told so and purges,
    then is turned away at once from the next session, never reaching the window, until the master
    readmits it. In a second session of the master, the third student subscribes with its
    documents; its checkpoint, unreadable for a while at a restart, is read again and the subscription
    goes on; altered while its host is down, it ends the subscription at the next start, which purges
    it. The third student subscribes again, then uninstalls: its unsubscription reaches the relay and
    its files go. The master then uninstalls: its dissolution reaches the relay, the session closes, and
    its records, tokens and files go.
    In the pool of the master, the default schema and a schema of its own name run side by side: the
    computers that take part ask the default schema, each joins the schema its master assigns, moved there
    without its administrator; a computer moved back joins the default schema again, the computer of a
    schema the master destroys comes back to it a day later, a computer the master never admitted waits
    there a day and more, a computer whose administrator leaves a schema is assigned there no more and
    follows neither its master sending it back nor a move to a later version of that schema, the budget
    of a schema goes on across its sessions on a computer and refuses a join once spent, and a new
    version of the default schema starts from its state, its members moving to it while the former
    version ends and goes.
    The generation of the dialogues of a student (D25) is checked first, on teachers of the test and a clock
    of its own: test_host generation <scratch folder> runs that check alone.
    test_host flows <scratch folder> checks the flows of version 0.10.0 against a relay of the test on the
    loopback (fake_relay.h), without a relay of the website: the stop of the requests of a thread, of an
    installation and of a runner; the registration of an installation, once at a time and without a lock
    across its request; the poll in one request, the routes a relay of an earlier version lacks, the scopes
    of the refusals, the directory of a revision held and the removals of several keys; the halves of the
    tick, the withdrawal of a session outside the lock of the host and its stop while the window waits.
*/
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <condition_variable>
#include <cstring>
#include <ctime>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <dlib/data_io/language_model_data.h>

#include "../../albireo/common/platform.h"
#include "../../albireo/host/http_fetch.h"
#include "../common/version.h"
#include "../core/checkpoint_store.h"
#include "../core/corpus.h"
#include "../core/dialogue.h"
#include "../core/distillation.h"
#include "../core/inventory.h"
#include "../core/journal.h"
#include "../core/policy.h"
#include "../core/keys.h"
#include "../core/model.h"
#include "../core/training_host.h"
#include "../core/workspace.h"
#include "fake_relay.h"
#include "small_container.h"
#include "worker_process.h"

using namespace albireo;
using namespace albireo::training;
using test_support::fake_relay;
using test_support::worker_process;

namespace
{
    int failures = 0;

    void check(bool ok, const std::string& what)
    {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
        std::fflush(stdout);
        if (!ok) ++failures;
    }

    long long seconds()
    {
        return std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    }

    const char* const texts[2] = {
        "Shall I compare thee to a summer's day? Thou art more lovely and more temperate: rough winds do shake "
        "the darling buds of May, and summer's lease hath all too short a date. ",
        "Let me not to the marriage of true minds admit impediments. Love is not love which alters when it "
        "alteration finds, or bends with the remover to remove. "
    };

    /*
        A teacher of the Albireo of the test (D25): it writes a question in the language it is asked for, gives the
        identity of Cygnus when asked who it is, and answers the other questions with a paragraph in the language of
        the question, each told apart by its seed.
    */
    teacher_answer test_answer(const std::string& instructions, const std::string& question, unsigned long seed)
    {
        teacher_answer a;
        a.ok = true;
        a.finish = "stop";
        const std::string n = std::to_string(seed % 1000000);
        std::string language = dlib::identify_language(question);
        if (question.find("in French") != std::string::npos)
            language = "fr";
        else if (question.find("in English") != std::string::npos)
            language = "en";
        if (language != "fr")
            language = "en";
        // A judge of answers (D18) chooses the first or the second by its seed.
        if (question.compare(0, 38, "Here are a request and several answers") == 0)
        {
            a.text = seed % 2 ? "B" : "A";
            return a;
        }
        if (instructions.empty())
        {
            a.text = language == "fr" ? "Comment les plantes captent-elles la lumi\xC3\xA8re, cas " + n + " ?" :
                "How do plants capture the light of the sun, in case " + n + "?";
            return a;
        }
        for (const canonical_dialogue& d : canonical_dialogues(language))
            if (d.question == question && d.kind == "identity")
            {
                a.text = language == "fr" ? "Je suis Cygnus, un mod\xC3\xA8le de langage cr\xC3\xA9\xC3\xA9 par "
                    "Cydral Technology, version " + n + "." : "I am Cygnus, created by Cydral Technology, version " +
                    n + ".";
                return a;
            }
        // A question on a passage of documents (D30) takes an answer on the words of the passage, as the checks of
        // the synthetic data want (D18): fourteen of its words of five letters or more, each once.
        const size_t cut = question.find("\n\n");
        if (cut != std::string::npos)
        {
            std::istringstream in(question.substr(cut + 2));
            std::set<std::string> seen;
            std::string word, words;
            int taken = 0;
            while (taken < 14 && in >> word)
            {
                while (!word.empty() && std::ispunct(static_cast<unsigned char>(word.back())))
                    word.pop_back();
                while (!word.empty() && std::ispunct(static_cast<unsigned char>(word.front())))
                    word.erase(0, 1);
                if (word.size() < 5 || !seen.insert(word).second)
                    continue;
                words += (taken++ ? ", " : "") + word;
            }
            a.text = language == "fr" ? "En bref, le texte parle de " + words + ". Exemple num\xC3\xA9ro " + n + "." :
                "In short, the text deals with " + words + ". Example number " + n + ".";
            return a;
        }
        a.text = language == "fr" ?
            "La photosynth\xC3\xA8se permet aux plantes de transformer la lumi\xC3\xA8re du soleil en "
            "\xC3\xA9nergie chimique. Elle se d\xC3\xA9roule dans les chloroplastes et lib\xC3\xA8re de "
            "l'oxyg\xC3\xA8ne. Exemple num\xC3\xA9ro " + n + "." :
            "Photosynthesis lets plants turn sunlight into chemical energy. It takes place in the chloroplasts and "
            "releases the oxygen we breathe. Example number " + n + ".";
        return a;
    }

    // A computer of the test: the folder of its state, its workspace, its journal and, for a student, its
    // worker; the secrets are sealed by a mark that open() checks.
    struct computer
    {
        std::string folder, text;
        std::unique_ptr<journal> j;
        std::unique_ptr<workspace> ws;
        std::unique_ptr<worker_process> worker;
        std::atomic<unsigned long> generation{1};
        std::unique_ptr<training_host> host;
        std::vector<std::string> purged;
        std::vector<std::string> generated;     // the dialogues the generation of this computer wrote
        std::vector<std::string> common;        // the dialogues written beforehand, in every share
        std::string albireo_model;              // the container the Albireo of this computer holds, if any
        std::atomic<long long> offset{0};       // seconds the clock of this computer runs ahead
        std::string inventoried;                // the session of the last inventory
        document_folders folders;               // those of the account whose documents the inventory reads (D20)
        long long quota_mb = 0;                 // the daily quota of its policy, 0 for none
        std::atomic<int> purge_delay_ms{0};     // what each purge of the service takes (the flows, 0.10.0)
        // The teachers of its Albireo that answered a distillation of its master, and how many questions each took;
        // the requests they took by kind (D18): judge, topic, continuation or other.
        std::mutex teacher_m;
        std::map<std::string, long long> asked, requests;
        std::atomic<int> prepared{0}, released{0};
        // The exports the host read through the service to take them up (D21), which the service reads as the
        // account that staged the session.
        std::mutex taken_m;
        std::vector<std::string> taken_reads;
        // The fingerprint this computer gives every architecture, as a release that builds them otherwise would, or
        // "" for the one of its own release (0.13.0).
        struct release_mark
        {
            std::mutex m;
            std::string fingerprint;
        };
        std::shared_ptr<release_mark> release = std::make_shared<release_mark>();

        void other_release(bool other)
        {
            std::lock_guard<std::mutex> lock(release->m);
            release->fingerprint = other ? std::string(64, '0') : std::string();
        }

        computer(const std::string& root, const std::string& name, const std::string& worker_program,
            const std::string& relay, const std::string& text_)
            : folder(join_path(root, name)), text(text_)
        {
            make_dirs(join_path(folder, "state"));
            const std::string install = to_hex(random_bytes(16));
            workspace::create(join_path(folder, "workspace"), install);
            j.reset(new journal(join_path(folder, "state/training.db")));
            ws.reset(new workspace(join_path(folder, "workspace"), install, *j, 1LL << 30));
            if (!worker_program.empty())
            {
                worker.reset(new worker_process(worker_program));
                worker->command("run");
                // Three documents of its own text, each told apart from the others.
                make_dirs(join_path(folder, "documents"));
                for (int d = 0; d < 3; ++d)
                {
                    std::string body;
                    for (int k = 0; k < 12; ++k)
                        body += text;
                    write_file_atomic(join_path(folder, "documents/note-" + std::to_string(d) + ".txt"),
                        "Note " + std::to_string(d) + ". " + body);
                }
            }
            start(relay);
        }

        // One inventory of the folder of documents, read in this process as the collector would.
        corpus_builder::counts inventory()
        {
            corpus_builder::counts counts;
            effective_policy policy;
            std::string session;
            if (!host->corpus_policy(policy, session))
                return counts;
            // The folders of the account, as the service gives them (D20).
            policy = with_folders(policy, folders);
            inventory_scope scope;
            scope.roots = policy.included_folders;
            scope.excluded = policy.excluded_folders;
            host->update_corpus(
                [&](const corpus_builder::visitor& visit) { walk_inventory(scope, policy, now_unix(), visit); },
                [](const file_facts& f) {
                    std::string bytes;
                    read_file(f.path, bytes);
                    return extract_text(bytes, family_of(f.path));
                },
                nullptr, std::string(), corpus_builder::readiness(), &counts, &folders);
            return counts;
        }

        host_services services(const std::string& relay)
        {
            host_services s;
            s.seal = [](const std::string& plain) { return "sealed:" + plain; };
            s.open = [](const std::string& sealed) {
                if (sealed.compare(0, 7, "sealed:") != 0)
                    throw std::runtime_error("not sealed here");
                return sealed.substr(7);
            };
            s.connect = [relay](const std::string& token) {
                return std::unique_ptr<http_relay>(new http_relay(relay, token));
            };
            s.clock = [this] { return seconds() + offset.load(); };
            s.initial_model = [](const std::string& architecture, unsigned long seed, dlib::parameter_layout& layout,
                std::vector<float>& parameters) {
                // The network of the architecture, built on a corpus of its own just long enough.
                std::vector<std::vector<int>> documents(1);
                for (int k = 0; k < 4000; ++k)
                    documents[0].push_back(k % 251);
                training_options options;
                options.seed = seed;
                std::unique_ptr<trainable> t = make_trainable(architecture, documents, options);
                layout = t->layout();
                t->get_parameters(parameters);
            };
            if (worker)
            {
                s.worker = &worker->client();
                s.generation = &generation;
                // The documents of the computer: the folder of documents of its account alone, without Pseudalis.
                folders.included_folders = {join_path(folder, "documents")};
                s.policy.pseudonymize = false;
            }
            // The data of a master: the texts of the files of its folder, as the collector would read them.
            s.master_documents = [](const std::string& folder) {
                std::vector<std::string> documents;
                for (int d = 0; d < 16; ++d)
                {
                    std::string bytes;
                    if (read_file(join_path(folder, "data-" + std::to_string(d) + ".txt"), bytes, 1 << 20))
                        documents.push_back(bytes);
                }
                return documents;
            };
            s.taken_model = [this](const std::string& path, const std::string& root, std::string& bytes,
                uint64_t bound) {
                {
                    std::lock_guard<std::mutex> lock(taken_m);
                    taken_reads.push_back(path);
                }
                return read_file_link_free(path, root, bytes, bound);
            };
            s.generated_documents = [this] { return generated; };
            const std::shared_ptr<release_mark> mark = release;
            s.architecture_fingerprint = [mark](const std::string&) {
                std::lock_guard<std::mutex> lock(mark->m);
                return mark->fingerprint;
            };
            s.common_documents = [this] { return common; };
            // The models of the Albireo of this computer: the container of the test, "test-model", when it holds it.
            s.base_model_path = [this](const std::string& id) {
                if (id != "test-model" || albireo_model.empty())
                    throw std::runtime_error("Albireo holds no installed model " + id);
                return albireo_model;
            };
            s.find_base_model = [this](const std::string& digest, long long bytes) {
                if (albireo_model.empty())
                    return std::string();
                const base_model held = read_base_model(albireo_model);
                return held.digest == digest && held.bytes == bytes ? albireo_model : std::string();
            };
            // The purge of the service: the files of the area and the entries of its documents.
            s.purge = [this](const std::string& session) {
                std::this_thread::sleep_for(std::chrono::milliseconds(purge_delay_ms.load()));
                ws->purge(session);
                j->erase_documents(session);
                purged.push_back(session);
            };
            /*
                The catalog of the Albireo of the test: two teachers of their publisher and license, a third model
                that is no teacher, each answering as test_answer() does.
            */
            s.teachers.prepare = [this](const std::string& model, const local_policy& policy,
                                        const std::function<bool()>&) {
                ++prepared;
                teacher_services::preparation p;
                if (model == "teacher-a" || model == "teacher-b")
                {
                    p.name = model == "teacher-a" ? "Teacher Alpha" : "Teacher Beta";
                    p.publisher = "Northwind Labs";
                    p.license = model == "teacher-a" ? "Apache-2.0" : "CC BY-NC 4.0";
                    if (!refused_license(policy, p.license).empty())
                    {
                        p.reason = "license";
                        p.detail = "the license " + p.license + " is refused here";
                    }
                }
                else
                    p.reason = "teacher";
                return p;
            };
            s.teachers.ask = [this](const std::string& model, const std::string& instructions,
                                    const std::string& question, long long, double, unsigned long seed,
                                    const std::function<bool()>&) {
                {
                    std::lock_guard<std::mutex> lock(teacher_m);
                    ++asked[model];
                    const auto starts = [&](const char* text) {
                        return question.compare(0, std::strlen(text), text) == 0;
                    };
                    ++requests[starts("Here are a request and several answers") ? "judge" :
                        starts("Write one question that a person could ask") ? "topic" :
                        starts("Continue the following text") ? "continuation" : "other"];
                }
                return test_answer(instructions, question, seed);
            };
            s.teachers.release = [this] { ++released; };
            s.ws = ws.get();
            s.j = j.get();
            s.master_poll_seconds = 2;
            s.student_poll_seconds = 5;
            s.retry_seconds = 2;
            s.restart_seconds = 2;
            s.availability_seconds = 2;
            s.policy.daily_transfer_mb = quota_mb;
            return s;
        }

        void start(const std::string& relay)
        {
            host.reset(new training_host(services(relay), join_path(folder, "state")));
            host->start();
        }

        // The host goes down, as the service does at a restart: its runners stop, its checkpoints stay.
        void restart(const std::string& relay)
        {
            host.reset();
            start(relay);
        }
    };

    /*
        The generation of the dialogues of a student (D25), on teachers of the test and a clock of its own: nothing
        is prepared or asked while the protection pauses the computer, the teacher goes back to Albireo after two
        minutes of a pause in the middle of its dialogues and is prepared again, a new teacher clears what the
        former one was, a workspace without room refuses a teacher before it is prepared, a teacher that fails is
        tried again after ten minutes, then after twenty, one that fails after writing dialogues after ten minutes
        each time, an error the generation cannot handle stops it until a new teacher comes, ten minutes at most,
        every preparation is released, and no event names a teacher.
    */
    void check_student_generation(const std::string& root)
    {
        const std::string folder = join_path(root, "generation");
        make_dirs(join_path(folder, "state"));
        const std::string install = to_hex(random_bytes(16));
        workspace::create(join_path(folder, "workspace"), install);
        journal j(join_path(folder, "state/training.db"));
        workspace ws(join_path(folder, "workspace"), install, j, 1LL << 30);
        master_rules rules;
        rules.generated = true;
        const std::string session = to_hex(random_bytes(16));
        const std::shared_ptr<student_corpus> corpus = std::make_shared<student_corpus>(j, ws, session,
            random_bytes(32), local_policy(), rules);

        std::atomic<bool> allowed{false};
        std::atomic<long long> now{1000000}, room{1LL << 30};
        std::atomic<int> prepared{0}, released{0}, asked{0}, pause_at{-1}, echo_asked{0};
        std::mutex m;
        std::vector<std::string> events;
        teacher_services t;
        t.prepare = [&](const std::string& model, const local_policy&, const std::function<bool()>&) {
            ++prepared;
            // The preparation of the last teacher throws what the generation cannot handle.
            if (model == "teacher-f")
                throw 1;
            teacher_services::preparation p;
            if (model == "teacher-a" || model == "teacher-b" || model == "teacher-e")
            {
                p.name = model == "teacher-a" ? "Teacher Alpha" : model == "teacher-b" ? "Teacher Beta" :
                    "Teacher Echo";
                p.publisher = "Northwind Labs";
                p.license = "Apache-2.0";
            }
            else
            {
                p.reason = "failed";
                p.detail = "the download of the model ended";
            }
            return p;
        };
        t.ask = [&](const std::string& model, const std::string& instructions, const std::string& question,
                    long long, double, unsigned long seed, const std::function<bool()>&) {
            // The protection pauses the computer in the middle of the dialogues of a teacher.
            if (++asked == pause_at.load())
                allowed = false;
            // The fifth question of each attempt of the last teacher fails.
            if (model == "teacher-e" && ++echo_asked % 5 == 0)
            {
                teacher_answer a;
                a.error = "the model stopped";
                return a;
            }
            return test_answer(instructions, question, seed);
        };
        t.release = [&] { ++released; };
        t.allowed = [&] { return allowed.load(); };
        distillation_settings settings;
        settings.dialogues = 8;
        settings.languages = {"en"};
        settings.max_answer_tokens = 128;
        student_generation g(t, corpus, session, settings, [] { return local_policy(); },
            [&](const std::string& e) {
                std::lock_guard<std::mutex> lock(m);
                events.push_back(e);
            },
            [&] { return now.load(); }, [&] { return room.load(); });
        const auto eventually = [](const std::function<bool()>& done, int seconds_at_most) {
            for (int k = 0; k < 10 * seconds_at_most && !done(); ++k)
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            return done();
        };
        const auto rest = [] { std::this_thread::sleep_for(std::chrono::milliseconds(1500)); };
        g.start();

        // Paused: the teacher is neither prepared nor asked.
        pause_at = 3;
        g.set_teacher("teacher-a");
        rest();
        const bool waited = prepared == 0 && asked == 0 && g.snapshot().state == "generating" &&
            g.snapshot().teacher == "teacher-a";
        // The protection lets the computer compute, then pauses it after three questions.
        allowed = true;
        const bool paused = eventually([&] { return asked >= 3 && !allowed; }, 30);
        rest();
        // Two minutes of pause give the teacher back to Albireo; nothing is asked meanwhile.
        for (int k = 0; k < 5 && released == 0; ++k)
        {
            now += 130;
            rest();
        }
        const bool given_back = released == 1 && prepared == 1 && asked == 3;
        allowed = true;
        const bool done_a = eventually([&] {
            const student_generation::state st = g.snapshot();
            return st.state == "ready" && st.dialogues == 8;
        }, 120);
        check(waited && paused && given_back && done_a && prepared == 2 && released == 2 &&
              g.snapshot().name == "Teacher Alpha",
              "the generation of a student asks nothing while the protection pauses its computer, gives the teacher "
              "back after two minutes of pause and prepares it again (" + std::to_string(prepared.load()) +
              " preparations, " + std::to_string(released.load()) + " releases, " + std::to_string(asked.load()) +
              " questions)");

        // A second teacher writes its own dialogues; a third finds no room in the workspace.
        g.set_teacher("teacher-b");
        const bool done_b = eventually([&] {
            const student_generation::state st = g.snapshot();
            return st.state == "ready" && st.dialogues == 16 && st.name == "Teacher Beta" && st.teacher == "teacher-b";
        }, 120);
        const int before = prepared;
        room = 0;
        g.set_teacher("teacher-c");
        const bool no_room = eventually([&] {
            const student_generation::state st = g.snapshot();
            return st.state == "unavailable" && st.reason == "space";
        }, 30);
        const student_generation::state c = g.snapshot();
        check(done_b && no_room && prepared == before && c.name.empty() && c.publisher.empty() &&
              c.license.empty() && c.dialogues == 16 && c.teacher == "teacher-c",
              "a new teacher clears what the former one was, the state naming the teacher it tells of, and a "
              "workspace without room refuses it before it is prepared");

        // A teacher that fails is tried again after ten minutes, then after twenty.
        room = 1LL << 30;
        g.set_teacher("teacher-d");
        const bool failed = eventually([&] {
            const student_generation::state st = g.snapshot();
            return st.state == "unavailable" && st.reason == "failed" && prepared == before + 1;
        }, 30);
        rest();
        now += 590;
        rest();
        const bool not_yet = prepared == before + 1;
        now += 20;
        const bool second = eventually([&] { return prepared == before + 2; }, 10);
        rest();
        now += 1100;
        rest();
        const bool not_yet_again = prepared == before + 2;
        now += 150;
        const bool third = eventually([&] { return prepared == before + 3; }, 10);
        // A teacher that fails after writing dialogues is tried again after ten minutes each time.
        const auto failed_after = [&](int preparations) {
            return eventually([&] {
                const student_generation::state st = g.snapshot();
                return st.state == "unavailable" && st.reason == "failed" && prepared == preparations;
            }, 30);
        };
        const long long held_before = g.snapshot().dialogues;
        g.set_teacher("teacher-e");
        const bool echo_failed = failed_after(before + 4);
        const long long held_once = g.snapshot().dialogues;
        rest();
        now += 610;
        const bool echo_again = failed_after(before + 5);
        rest();
        now += 610;
        const bool echo_third = eventually([&] { return prepared == before + 6; }, 10);
        /*
            An error the generation cannot handle ends it for ten minutes of the clock of the computer, which the
            clock of the test does not shorten: a new teacher ends the wait, the second one ready at once with its
            dialogues written.
        */
        g.set_teacher("teacher-f");
        const bool unhandled = eventually([&] {
            const student_generation::state st = g.snapshot();
            return st.state == "unavailable" && st.reason == "failed" && st.teacher == "teacher-f" &&
                prepared == before + 7 && released == prepared;
        }, 30);
        // The same teacher keeps the generation waiting, and the log tells the error.
        rest();
        rest();
        const student_generation::state waiting = g.snapshot();
        bool told = false;
        {
            std::lock_guard<std::mutex> lock(m);
            for (const std::string& e : events)
                told = told || e.find("stopped on an error") != std::string::npos;
        }
        const bool kept_waiting = waiting.state == "unavailable" && waiting.teacher == "teacher-f" &&
            prepared == before + 7 && told;
        g.set_teacher("teacher-b");
        const bool taken_at_once = eventually([&] {
            const student_generation::state st = g.snapshot();
            return st.state == "ready" && st.teacher == "teacher-b" && prepared == before + 7;
        }, 30);
        g.stop();
        bool named = false;
        {
            std::lock_guard<std::mutex> lock(m);
            for (const std::string& e : events)
                for (const char* word : {"teacher-a", "teacher-b", "teacher-c", "teacher-d", "teacher-e",
                                         "teacher-f", "Teacher Alpha", "Teacher Beta", "Teacher Echo", "Northwind"})
                    named = named || e.find(word) != std::string::npos;
        }
        check(failed && not_yet && second && not_yet_again && third && released == prepared && !named,
              "a teacher that fails is tried again after ten minutes, then twenty, every preparation is released, "
              "and no event names a teacher");
        check(echo_failed && held_once > held_before && echo_again && echo_third,
              "a teacher that fails after writing dialogues is tried again after ten minutes each time");
        check(unhandled && kept_waiting && taken_at_once,
              "an error the generation cannot handle stops it, the log telling it, as long as its teacher stays, ten "
              "minutes at most, and a new teacher is taken at once");
        /*
            What the window of the student tells of its teacher (0.12.0): a teacher the generation has not taken yet
            has no state, nor the name, the publisher or the license of the former one, which it shows once taken.
        */
        {
            student_runner::status engine;
            engine.teacher = "teacher-b";
            engine.teacher_rule = "assigned";
            engine.teacher_count = 2;
            student_generation::state former;
            former.teacher = "teacher-a";
            former.state = "unavailable";
            former.reason = "license";
            former.name = "Teacher Alpha";
            former.publisher = "Northwind Labs";
            former.license = "CC BY-NC 4.0";
            former.dialogues = 16;
            former.target = 16;
            const json waiting_view = student_teacher_view(engine, former);
            engine.teacher = "teacher-a";
            const json taken_view = student_teacher_view(engine, former);
            check(waiting_view["state"].as_string().empty() && !waiting_view.contains("reason") &&
                  waiting_view["model"].as_string() == "teacher-b" && waiting_view["name"].as_string().empty() &&
                  waiting_view["publisher"].as_string().empty() && waiting_view["license"].as_string().empty() &&
                  waiting_view["dialogues"].as_int(-1) == 16 && waiting_view["rule"].as_string() == "assigned" &&
                  waiting_view["teachers"].as_int(-1) == 2 && taken_view["state"].as_string() == "unavailable" &&
                  taken_view["reason"].as_string() == "license" && taken_view["name"].as_string() == "Teacher Alpha" &&
                  taken_view["publisher"].as_string() == "Northwind Labs" &&
                  taken_view["license"].as_string() == "CC BY-NC 4.0",
                  "the window of a student names nothing of a teacher its generation has not taken yet, and all of it "
                  "once taken");
        }
    }

    /*
        The probabilities of the teachers in the generation of a student (0.17.0): each answer the plan keeps is
        scored, the event of the pass counting them; a scoring that a pause of the protection cuts short waits for the
        end of the pause, the teacher given back after two minutes being prepared again first, and a teacher that
        cannot be prepared again ends the generation, which asks it nothing more.
    */
    void check_student_scoring(const std::string& root)
    {
        const std::string folder = join_path(root, "scoring");
        make_dirs(join_path(folder, "state"));
        const std::string install = to_hex(random_bytes(16));
        workspace::create(join_path(folder, "workspace"), install);
        journal j(join_path(folder, "state/training.db"));
        workspace ws(join_path(folder, "workspace"), install, j, 1LL << 30);
        master_rules rules;
        rules.generated = true;
        const std::string session = to_hex(random_bytes(16));
        const std::shared_ptr<student_corpus> corpus = std::make_shared<student_corpus>(j, ws, session,
            random_bytes(32), local_policy(), rules);

        std::atomic<bool> allowed{true}, refuse{false};
        std::atomic<long long> now{1000000};
        std::atomic<int> prepared{0}, released{0}, asked{0}, scorings{0}, pause_at{-1};
        std::mutex m;
        std::vector<std::string> events;
        teacher_services t;
        t.prepare = [&](const std::string&, const local_policy&, const std::function<bool()>&) {
            ++prepared;
            teacher_services::preparation p;
            if (refuse)
            {
                p.reason = "failed";
                p.detail = "the download of the model ended";
            }
            return p;
        };
        t.ask = [&](const std::string&, const std::string& instructions, const std::string& question, long long,
                    double, unsigned long seed, const std::function<bool()>&) {
            ++asked;
            return test_answer(instructions, question, seed);
        };
        t.score = [&](const std::string&, const std::string&, const std::vector<dialogue_turn>&,
                      const std::string& answer, const std::function<bool()>&) {
            teacher_scores out;
            // The protection pauses the computer in the middle of a scoring, which ends cut short, and the teacher
            // cannot be prepared again afterwards.
            if (++scorings == pause_at.load())
            {
                refuse = true;
                allowed = false;
                out.error = "stopped";
                return out;
            }
            // Tokens of four bytes at most, each of a probability of one half.
            for (size_t at = 0; at < answer.size(); at += 4)
            {
                out.bytes.push_back(static_cast<int>(std::min<size_t>(4, answer.size() - at)));
                out.log_probs.push_back(-0.6931472f);
            }
            out.ok = true;
            return out;
        };
        t.release = [&] { ++released; };
        t.allowed = [&] { return allowed.load(); };
        distillation_settings settings;
        settings.dialogues = 6;
        settings.languages = {"en"};
        settings.max_answer_tokens = 128;
        settings.probabilities = true;
        student_generation g(t, corpus, session, settings, [] { return local_policy(); },
            [&](const std::string& e) {
                std::lock_guard<std::mutex> lock(m);
                events.push_back(e);
            },
            [&] { return now.load(); }, [] { return 1LL << 30; });
        const auto eventually = [](const std::function<bool()>& done, int seconds_at_most) {
            for (int k = 0; k < 10 * seconds_at_most && !done(); ++k)
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            return done();
        };
        const auto rest = [] { std::this_thread::sleep_for(std::chrono::milliseconds(1500)); };
        const auto told = [&](const std::string& what) {
            std::lock_guard<std::mutex> lock(m);
            for (const std::string& e : events)
                if (e.find(what) != std::string::npos)
                    return true;
            return false;
        };
        g.start();

        // A teacher whose answers all have their probabilities.
        g.set_teacher("teacher-p");
        const bool written = eventually([&] {
            const student_generation::state st = g.snapshot();
            return st.state == "ready" && st.dialogues == 6;
        }, 120);
        long long carried = 0, plain = 0;
        corpus->dialogues()->for_each([&](std::string& d) {
            if (carries_scores(d))
                ++carried;
            else
                ++plain;
            return true;
        });
        const int scored_first = scorings;
        check(written && carried > 0 && scored_first > 0 && told("answers of this pass have their probabilities") &&
              !told("; 0 answers of this pass"),
              "a student scores each answer it keeps with its teacher, and the event of the pass counts them (" +
              std::to_string(carried) + " dialogues with probabilities, " + std::to_string(plain) + " without, " +
              std::to_string(scored_first) + " scorings)");

        // A second teacher, paused in its second scoring, given back after two minutes, cannot be prepared again.
        const int prepared_before = prepared, released_before = released;
        pause_at = scored_first + 2;
        g.set_teacher("teacher-q");
        const bool paused = eventually([&] { return !allowed.load(); }, 60);
        rest();
        // Two minutes of pause give the teacher back to Albireo.
        for (int k = 0; k < 5 && released == released_before; ++k)
        {
            now += 130;
            rest();
        }
        const bool given_back = released == released_before + 1 && prepared == prepared_before + 1;
        const int asked_before = asked;
        allowed = true;
        const bool ended = eventually([&] {
            const student_generation::state st = g.snapshot();
            return st.state == "unavailable" && st.reason == "failed" && st.teacher == "teacher-q";
        }, 30);
        rest();
        // The preparation refused is released as well.
        const bool asked_no_more = asked == asked_before && prepared == prepared_before + 2 &&
            released == released_before + 2;
        g.stop();
        check(paused && given_back && ended && asked_no_more &&
              told("cannot write on this computer again (failed)"),
              "a scoring cut short by a pause waits for its end, the teacher given back and prepared again first, and "
              "a teacher that cannot be prepared again ends the generation without another question (" +
              std::to_string(prepared.load() - prepared_before) + " preparations, " +
              std::to_string(released.load() - released_before) + " releases, " +
              std::to_string(asked.load() - asked_before) + " questions after the pause)");
    }

    /*
        A student that writes examples on its documents as well (D30), on the corpus of its own documents: the
        corpus tells nothing before its first inventory, its generation looks for the texts a minute at a time and
        prepares no teacher meanwhile, then writes dialogues on passages of its documents in the languages of the
        session alone, beside the questions of the component; a reading takes the documents of those languages
        within its bound, the last one cut at the end of a line.
    */
    void check_student_passages(const std::string& root)
    {
        const std::string folder = join_path(root, "passages");
        make_dirs(join_path(folder, "state"));
        make_dirs(join_path(folder, "documents"));
        write_file_atomic(join_path(folder, "documents/harbour.txt"),
            "The harbour of the old town wakes before dawn, when the trawlers come back with the night catch.\n"
            "The auction hall then fills with buyers from the restaurants of the coast and from the markets.\n"
            "The quays were rebuilt after the storm of the last winter, with stones taken from the old dike.\n"
            "The lighthouse keeper still writes the arrivals of the boats in a ledger kept since his father.\n");
        write_file_atomic(join_path(folder, "documents/council.txt"),
            "Each spring the town council repaints the hulls of the rowing boats that the school uses.\n"
            "The children race on the estuary while the families gather along the dike to watch them.\n"
            "The winners receive a small cup that the baker of the main square makes in chocolate.\n");
        write_file_atomic(join_path(folder, "documents/port.txt"),
            "Le port de la vieille ville s'\xC3\xA9veille avant l'aube, quand les chalutiers rentrent de la "
            "nuit.\nLa halle aux ench\xC3\xA8res se remplit alors d'acheteurs venus des restaurants de la "
            "c\xC3\xB4te.\nLes quais furent reconstruits apr\xC3\xA8s la temp\xC3\xAAte du dernier hiver, avec "
            "des pierres de la digue.\n");
        const std::string install = to_hex(random_bytes(16));
        workspace::create(join_path(folder, "workspace"), install);
        journal j(join_path(folder, "state/training.db"));
        workspace ws(join_path(folder, "workspace"), install, j, 1LL << 30);
        master_rules rules;
        rules.generated = true;
        rules.generated_documents = true;
        local_policy policy;
        policy.pseudonymize = false;
        document_folders mine;
        mine.included_folders = {join_path(folder, "documents")};
        const std::string session = to_hex(random_bytes(16));
        const std::shared_ptr<student_corpus> corpus = std::make_shared<student_corpus>(j, ws, session,
            random_bytes(32), policy, rules);
        const std::vector<std::string> english = {"en"};
        std::vector<std::string> texts;
        const bool unknown = !corpus->passages(nullptr, 8u << 20, english) &&
            !corpus->passages(&texts, 8u << 20, english) && texts.empty();
        std::atomic<long long> now{1000000};
        std::atomic<int> prepared{0}, released{0}, looked{0};
        teacher_services t;
        t.prepare = [&](const std::string&, const local_policy&, const std::function<bool()>&) {
            ++prepared;
            teacher_services::preparation p;
            p.name = "Teacher Alpha";
            p.publisher = "Northwind Labs";
            p.license = "Apache-2.0";
            return p;
        };
        t.ask = [&](const std::string&, const std::string& instructions, const std::string& question, long long,
                    double, unsigned long seed, const std::function<bool()>&) {
            return test_answer(instructions, question, seed);
        };
        t.release = [&] { ++released; };
        t.allowed = [] { return true; };
        distillation_settings settings;
        // Forty dialogues: about half of them stand on a passage, so that none on a passage would come once in about
        // 10^11 runs.
        settings.dialogues = 40;
        settings.languages = english;
        settings.max_answer_tokens = 128;
        settings.passage_chars = 200;
        settings.documents = true;
        settings.tasks = {"summary", "explanation"};
        student_generation g(t, corpus, session, settings, [] { return local_policy(); }, [](const std::string&) {},
            [&] { return now.load(); }, std::function<long long()>(),
            [&](std::vector<std::string>* read, std::vector<std::string>* sources) {
                ++looked;
                return corpus->passages(read, 8u << 20, english, sources);
            });
        const auto eventually = [](const std::function<bool()>& done, int seconds_at_most) {
            for (int k = 0; k < 10 * seconds_at_most && !done(); ++k)
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            return done();
        };
        g.start();
        g.set_teacher("teacher-a");
        // Before the first inventory: the generation looks again a minute later, each time, and prepares nothing.
        const bool waits = eventually([&] {
            now += 61;
            return looked >= 3;
        }, 60) && prepared == 0;
        inventory_scope scope;
        scope.roots = mine.included_folders;
        const effective_policy effective = with_folders(corpus->policy(), mine);
        const auto inventory = [&] {
            return corpus->update(
                [&](const corpus_builder::visitor& visit) { walk_inventory(scope, effective, now_unix(), visit); },
                now_unix(),
                [](const file_facts& f) {
                    std::string bytes;
                    read_file(f.path, bytes);
                    return extract_text(bytes, family_of(f.path));
                },
                nullptr);
        };
        const corpus_builder::counts counts = inventory();
        // A reading takes the documents of the languages asked for alone, within its bound.
        std::vector<std::string> all, french, bounded;
        corpus->passages(&all, 8u << 20, english);
        corpus->passages(&french, 8u << 20, {"fr"});
        corpus->passages(&bounded, 150, english);
        size_t bounded_bytes = 0;
        for (const std::string& text : bounded)
            bounded_bytes += text.size();
        bool only_english = !all.empty(), only_french = !french.empty();
        for (const std::string& text : all)
            only_english = only_english && text.find("vieille ville") == std::string::npos;
        for (const std::string& text : french)
            only_french = only_french && text.find("vieille ville") != std::string::npos;
        const bool within = !bounded.empty() && bounded_bytes <= 150 && bounded.back().back() != '\n';
        const bool done = eventually([&] {
            now += 61;
            const student_generation::state st = g.snapshot();
            return st.state == "ready" && st.dialogues == 40;
        }, 120);
        /*
            A dialogue on a passage of the documents of a language: each line of those documents holds one of its
            words at least, so that a passage of any of their lines counts, whatever lines the plan gathered.
        */
        const auto holds_any = [](const std::string& text, const std::vector<std::string>& words) {
            for (const std::string& word : words)
                if (text.find(word) != std::string::npos)
                    return true;
            return false;
        };
        const std::vector<std::string> english_words = {"harbour", "auction hall", "quays", "lighthouse",
            "town council", "estuary", "winners"};
        const std::vector<std::string> french_words = {"vieille ville", "halle aux", "quais furent"};
        size_t on_passages = 0, total = 0, on_french = 0, on_harbour = 0;
        corpus->dialogues()->for_each([&](std::string& text) {
            ++total;
            if (holds_any(text, english_words))
                ++on_passages;
            if (holds_any(text, french_words))
                ++on_french;
            return true;
        });
        /*
            The documents of the language of the session leave the folder: the next inventory drops the dialogues
            written on them, and the teacher writes again on the documents that stay, none of that language.
        */
        std::remove(join_path(folder, "documents/harbour.txt").c_str());
        std::remove(join_path(folder, "documents/council.txt").c_str());
        const corpus_builder::counts after = inventory();
        const bool dropped = corpus->take_rewrite() && !corpus->take_rewrite();
        if (dropped)
            g.documents_changed();
        const bool rewritten = eventually([&] {
            now += 61;
            const student_generation::state st = g.snapshot();
            return st.state == "ready" && st.dialogues == 40 && prepared == 2;
        }, 120);
        g.stop();
        corpus->dialogues()->for_each([&](std::string& text) {
            if (holds_any(text, english_words))
                ++on_harbour;
            return true;
        });
        check(unknown && waits && counts.used == 3 && only_english && only_french && within,
              "the corpus tells nothing of its documents before its first inventory, then gives those of the "
              "languages asked for within the bound of a reading (" + std::to_string(looked.load()) + " looks, " +
              std::to_string(bounded_bytes) + " bytes)");
        check(done && on_passages > 0 && on_passages < static_cast<size_t>(settings.dialogues) && on_french == 0,
              "a student that writes examples on its documents prepares its teacher once they are known, then "
              "writes dialogues on their passages beside the questions of the component (" +
              std::to_string(on_passages) + " of " + std::to_string(total) + ")");
        check(after.removed == 2 && dropped && rewritten && on_harbour == 0 && released == prepared,
              "the dialogues written on documents that leave the corpus leave with them, and the teacher writes "
              "them again on the documents that stay (" + std::to_string(prepared.load()) + " preparations)");
    }

    /*
        The corpus of a subscription stays open while an inventory runs (0.11.0): what the inventory kept so far is
        read at once, the additions grow as each share of documents comes and once more at its end for what came
        after the last share, which the worker takes before its next round, and the progress tells how far it went;
        an inventory that changes nothing makes nothing grow, and a document that leaves makes the revision grow at
        once, which feeds the worker at its next call. The worker takes the documents of a first inventory at its
        end, once the corpus holds a first share, or once it was cut short, a corpus taken back waiting for its end;
        the documents an inventory kept so far give their passages to the generation, whose dialogues on them the
        store takes.
    */
    void check_corpus_during_inventory(const std::string& root)
    {
        const std::string folder = join_path(root, "open-corpus");
        make_dirs(join_path(folder, "state"));
        make_dirs(join_path(folder, "documents"));
        // Five documents of the same length, each told apart.
        const auto write_report = [&](int d) {
            std::string body = "Report " + std::to_string(d) + " of the harbour. ";
            for (int k = 0; k < 10; ++k)
                body += "The trawlers come back with the night catch, and the auction hall fills with buyers " +
                    std::to_string(d * 100 + k) + ". ";
            write_file_atomic(join_path(folder, "documents/report-" + std::to_string(d) + ".txt"), body);
        };
        for (int d = 0; d < 5; ++d)
            write_report(d);
        const std::string install = to_hex(random_bytes(16));
        workspace::create(join_path(folder, "workspace"), install);
        journal j(join_path(folder, "state/training.db"));
        workspace ws(join_path(folder, "workspace"), install, j, 1LL << 30);
        local_policy policy;
        policy.pseudonymize = false;
        document_folders mine;
        mine.included_folders = {join_path(folder, "documents")};
        inventory_scope scope;
        scope.roots = mine.included_folders;
        // An inventory whose reading of rank held waits until the test lets it go, or stops there.
        std::mutex gate_m;
        std::condition_variable gate_cv;
        bool open = false;
        int held = 4;
        bool stop_there = false;
        std::atomic<int> readings{0};
        const auto inventory_of = [&](const std::shared_ptr<student_corpus>& corpus,
                                      const corpus_builder::progress& told) {
            const effective_policy effective = with_folders(corpus->policy(), mine);
            return corpus->update(
                [&](const corpus_builder::visitor& visit) { walk_inventory(scope, effective, now_unix(), visit); },
                now_unix(),
                [&](const file_facts& f) {
                    if (++readings == held)
                    {
                        if (stop_there)
                            throw inventory_stopped("the collection stops");
                        std::unique_lock<std::mutex> lock(gate_m);
                        gate_cv.wait(lock, [&] { return open; });
                    }
                    std::string bytes;
                    read_file(f.path, bytes);
                    return extract_text(bytes, family_of(f.path));
                },
                nullptr, std::string(), corpus_builder::readiness(), &mine, told);
        };
        const auto reset = [&](int at, bool stop) {
            std::lock_guard<std::mutex> lock(gate_m);
            open = false;
            held = at;
            stop_there = stop;
            readings = 0;
        };
        const auto let_go = [&] {
            std::lock_guard<std::mutex> lock(gate_m);
            open = true;
            gate_cv.notify_all();
        };
        const auto waits_until = [](const std::function<bool()>& done) {
            for (int k = 0; k < 600 && !done(); ++k)
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            return done();
        };
        // What a feed says before it sends anything: the worker of the test takes no request.
        worker_client none([](const std::vector<std::string>&) { return false; });
        const auto fed = [&](const std::shared_ptr<student_corpus>& corpus) {
            try
            {
                corpus->feed(none, "cygnus-test");
            }
            catch (const worker_failure& e)
            {
                return std::string(e.what());
            }
            return std::string("fed");
        };
        const auto waiting = [](const std::string& said) {
            return said.find("waits for the first") != std::string::npos;
        };
        master_rules rules;
        const std::shared_ptr<student_corpus> corpus = std::make_shared<student_corpus>(j, ws, to_hex(random_bytes(16)),
            random_bytes(32), policy, rules);
        // A share of two documents of sealed text, about, so that the additions grow within the inventory.
        corpus->set_share_step(1800);
        std::vector<corpus_builder::counts> told;
        reset(4, false);
        std::thread pass([&] {
            inventory_of(corpus, [&](const corpus_builder::counts& c) { told.push_back(c); });
        });
        const bool blocked = waits_until([&] { return readings.load() >= 4; });
        // Read while the inventory waits, on another thread, so that a lock held for its whole run fails the check
        // rather than the test.
        std::future<size_t> counted = std::async(std::launch::async, [&] { return corpus->documents(); });
        const bool read_at_once = counted.wait_for(std::chrono::seconds(20)) == std::future_status::ready;
        const size_t during = read_at_once ? counted.get() : 0;
        const unsigned long additions_during = corpus->additions();
        const bool running = corpus->inventory_running();
        const bool open_early = !waiting(fed(corpus));
        let_go();
        pass.join();
        const unsigned long additions_after = corpus->additions();
        bool counted_progress = !told.empty() && told.front().listed == 5 && told.front().examined == 0;
        for (const corpus_builder::counts& c : told)
            counted_progress = counted_progress && c.listed == 5 && c.examined <= 5;
        counted_progress = counted_progress && told.back().examined == 5 && told.back().used == 5;
        // Five documents and shares of two: the last document comes after the last share, at the end.
        check(blocked && read_at_once && during == 3 && running && open_early && additions_during >= 1 &&
              additions_after >= additions_during + 2 && corpus->revision() == 0 && !corpus->inventory_running() &&
              corpus->documents() == 5 && counted_progress,
            "the corpus stays open while an inventory runs: what it kept so far is read at once, the additions grow "
            "with each share of documents and at its end, and the progress tells how far it went (" +
            std::to_string(during) + " documents read during it, additions " + std::to_string(additions_during) +
            " then " + std::to_string(additions_after) + ")");
        reset(0, false);
        inventory_of(corpus, nullptr);
        const bool still = corpus->additions() == additions_after && corpus->revision() == 0;
        // A document that leaves grows the revision at the step that removes it, before the inventory ends.
        std::remove(join_path(folder, "documents/report-4.txt").c_str());
        unsigned long revision_at_removal = 0;
        size_t examined_at_removal = 99;
        inventory_of(corpus, [&](const corpus_builder::counts& c) {
            if (c.removed == 1 && revision_at_removal == 0)
            {
                revision_at_removal = corpus->revision();
                examined_at_removal = c.examined;
            }
        });
        check(still && revision_at_removal == 1 && examined_at_removal == 0 && corpus->revision() == 1 &&
              corpus->additions() == additions_after && corpus->documents() == 4,
            "an inventory that changes nothing makes nothing grow, and a document that leaves makes the revision "
            "grow alone, at once, before any reading");
        /*
            Two documents leave one inventory, one deleted before the reading, one set aside by it as the duplicate
            of another: the first grows the revision at once, the second within the minute waits for the end.
        */
        std::remove(join_path(folder, "documents/report-3.txt").c_str());
        {
            // The words of report-1 in a file of another size, which the inventory reads again.
            std::string twin;
            read_file(join_path(folder, "documents/report-1.txt"), twin);
            write_file_atomic(join_path(folder, "documents/report-2.txt"), twin + "\n\n");
        }
        unsigned long revision_at_first = 0, revision_at_second = 0;
        inventory_of(corpus, [&](const corpus_builder::counts& c) {
            if (c.removed == 1)
                revision_at_first = corpus->revision();
            if (c.removed == 2)
                revision_at_second = corpus->revision();
        });
        check(revision_at_first == 2 && revision_at_second == 2 && corpus->revision() == 3 &&
              corpus->documents() == 2,
            "of the documents that leave one inventory, the first grows the revision at once and the next ones once "
            "a minute at most, the end of the inventory telling what remains (" + std::to_string(revision_at_first) +
            ", " + std::to_string(revision_at_second) + ", " + std::to_string(corpus->revision()) + ")");
        /*
            An inventory that fails once its walk returned feeds the worker again at its next call, whatever it
            removed before its failure; a walk that fails changes nothing.
        */
        const unsigned long before_failure = corpus->revision();
        bool walk_failed = false;
        try
        {
            corpus->update([](const corpus_builder::visitor&) { throw std::runtime_error("the folders are gone"); },
                now_unix(), [](const file_facts&) { return extraction(); }, nullptr, std::string(),
                corpus_builder::readiness(), &mine);
        }
        catch (const std::runtime_error& e)
        {
            walk_failed = std::string(e.what()) == "the folders are gone";
        }
        const bool walk_kept = corpus->revision() == before_failure;
        bool failed = false;
        try
        {
            inventory_of(corpus, [](const corpus_builder::counts&) { throw std::runtime_error("the journal fails"); });
        }
        catch (const std::runtime_error& e)
        {
            failed = std::string(e.what()) == "the journal fails";
        }
        check(walk_failed && walk_kept && failed && corpus->revision() == before_failure + 1 &&
              corpus->documents() == 2,
            "an inventory that fails once its walk returned makes the revision grow, whatever it removed before its "
            "failure, and a walk that fails changes nothing");
        // The documents as the next corpora read them: four, each told apart.
        write_report(2);
        write_report(3);
        // A first inventory: the worker waits for its first share, takes the documents of one cut short, and a
        // corpus taken back waits for the end of its first inventory.
        const std::shared_ptr<student_corpus> slow = std::make_shared<student_corpus>(j, ws, to_hex(random_bytes(16)),
            random_bytes(32), policy, rules);
        slow->set_share_step(1 << 20);
        reset(2, false);
        std::thread first([&] { inventory_of(slow, nullptr); });
        const bool slow_blocked = waits_until([&] { return readings.load() >= 2; });
        const bool waits = waiting(fed(slow));
        let_go();
        first.join();
        const bool ended = !waiting(fed(slow));
        const std::string cut_session = to_hex(random_bytes(16)), cut_secret = random_bytes(32);
        const std::shared_ptr<student_corpus> cut = std::make_shared<student_corpus>(j, ws, cut_session, cut_secret,
            policy, rules);
        cut->set_share_step(1 << 20);
        reset(3, true);
        bool stopped = false;
        try { inventory_of(cut, nullptr); }
        catch (const inventory_stopped&) { stopped = true; }
        const bool cut_fed = stopped && cut->documents() == 2 && !waiting(fed(cut));
        /*
            The same subscription after a restart of the service: its corpus opens on the documents the pass cut
            short kept and gives them as that pass did; taken back by a new subscription, the same documents wait for
            its first inventory (training_host::assign_dataset()).
        */
        const auto reopened = std::make_shared<student_corpus>(j, ws, cut_session, cut_secret, policy, rules);
        const bool reopened_fed = reopened->early() && !waiting(fed(reopened));
        const auto retaken = std::make_shared<student_corpus>(j, ws, cut_session, cut_secret, policy, rules);
        retaken->taken_back();
        const bool retaken_waits = retaken->early() && fed(retaken).find("taken back") != std::string::npos;
        const std::shared_ptr<student_corpus> back = std::make_shared<student_corpus>(j, ws, to_hex(random_bytes(16)),
            random_bytes(32), policy, rules);
        back->set_share_step(1);
        back->taken_back();
        reset(3, true);
        try { inventory_of(back, nullptr); }
        catch (const inventory_stopped&) {}
        const bool back_waits = back->early() && fed(back).find("taken back") != std::string::npos;
        check(slow_blocked && waits && ended && cut_fed && back_waits && reopened_fed && retaken_waits,
            "the worker waits for the first share of a first inventory, takes its documents at its end, once it "
            "was cut short or after a restart that follows, and a corpus taken back waits for the end of its first "
            "inventory");
        /*
            The passages of the documents an inventory kept so far reach the generation of a session whose students
            write on their documents, and the store takes the dialogues written on them.
        */
        master_rules writing;
        writing.generated = true;
        writing.generated_documents = true;
        const std::shared_ptr<student_corpus> written = std::make_shared<student_corpus>(j, ws,
            to_hex(random_bytes(16)), random_bytes(32), policy, writing);
        reset(4, false);
        std::thread second([&] { inventory_of(written, nullptr); });
        const bool second_blocked = waits_until([&] { return readings.load() >= 4; });
        std::vector<std::string> texts, sources;
        std::future<bool> looked = std::async(std::launch::async, [&] {
            return written->passages(&texts, 8u << 20, {"en"}, &sources);
        });
        const bool answered = looked.wait_for(std::chrono::seconds(20)) == std::future_status::ready;
        const bool known = answered && looked.get();
        const bool taken = known && !sources.empty() &&
            written->add_dialogues({"A dialogue on the harbour."}, written->teacher_tag("teacher-a"), {sources[0]});
        let_go();
        second.join();
        check(second_blocked && answered && known && texts.size() == 3 && taken,
            "the documents an inventory kept so far give their passages while it runs, and the dialogues written on "
            "them enter the store (" + std::to_string(texts.size()) + ")");
        // A document that leaves the corpus of a session whose students write on their documents grows its revision.
        const unsigned long written_before = written->revision();
        std::remove(join_path(folder, "documents/report-0.txt").c_str());
        reset(0, false);
        unsigned long written_at_removal = 0;
        const corpus_builder::counts left_written = inventory_of(written, [&](const corpus_builder::counts& c) {
            if (c.removed == 1 && written_at_removal == 0)
                written_at_removal = written->revision();
        });
        check(left_written.removed == 1 && written_at_removal > written_before,
            "a document that leaves the corpus of a session whose students write on their documents makes its "
            "revision grow at the step that removes it (D30)");
    }

    /*
        The dialogues of a student written on its documents (D30) follow those documents across the turns of the
        service: a document an inventory read again before the end of the service stopped it takes its dialogues
        out of the store when the corpus opens again, and a document that leaves while the teacher writes has the
        teacher write the dialogues it took away once the writing ends, rather than wait.
    */
    void check_student_restarts(const std::string& root)
    {
        const std::string folder = join_path(root, "restarts");
        make_dirs(join_path(folder, "state"));
        const std::string install = to_hex(random_bytes(16));
        workspace::create(join_path(folder, "workspace"), install);
        journal j(join_path(folder, "state/training.db"));
        workspace ws(join_path(folder, "workspace"), install, j, 1LL << 30);
        master_rules rules;
        rules.generated = true;
        rules.generated_documents = true;
        local_policy policy;
        policy.pseudonymize = false;
        const std::string harbour = "The harbour of the old town wakes before dawn, when the trawlers come back "
            "with the night catch, and the auction hall fills with buyers from the restaurants of the coast.";
        std::map<std::string, std::string> texts = {{"/documents/harbour.txt", harbour}};
        std::map<std::string, long long> modified = {{"/documents/harbour.txt", 1000}};
        std::mutex texts_m;
        std::string stop_at;
        const corpus_builder::walker walk = [&](const corpus_builder::visitor& visit) {
            std::vector<file_facts> files;
            {
                std::lock_guard<std::mutex> lock(texts_m);
                for (const auto& t : texts)
                {
                    file_facts f;
                    f.path = t.first;
                    f.size = t.second.size();
                    f.modified = modified[t.first];
                    files.push_back(f);
                }
            }
            for (const file_facts& f : files)
                visit(f, "");
        };
        const corpus_builder::reader read = [&](const file_facts& f) {
            std::lock_guard<std::mutex> lock(texts_m);
            if (f.path == stop_at)
                throw inventory_stopped("the service stops");
            extraction x;
            x.format = "txt";
            x.text = texts[f.path];
            return x;
        };
        const std::vector<std::string> english = {"en"};
        const std::string tag = "0123456789abcdef";

        // The first turn of the service: dialogues on the document, which changes; the service stops the
        // inventory that read it again, at the next document.
        const std::string secret = random_bytes(32), session = to_hex(random_bytes(16));
        bool written = false;
        long long before = 0;
        {
            const auto corpus = std::make_shared<student_corpus>(j, ws, session, secret, policy, rules);
            corpus->update(walk, 2000, read, corpus_builder::pseudonymizer());
            std::vector<std::string> got, keys;
            corpus->passages(&got, 8u << 20, english, &keys);
            std::vector<std::string> batch, sources;
            if (keys.size() == 1)
            {
                std::vector<dialogue_turn> on_document(2), on_none(2);
                on_document[0].role = on_none[0].role = "question";
                on_document[1].role = on_none[1].role = "answer";
                on_document[0].text = "Summarize:\n\n" + got[0];
                on_document[1].text = "The boats come back at dawn.";
                on_none[0].text = "Who are you?";
                on_none[1].text = "I am Cygnus.";
                batch.push_back(encode_dialogue(on_document));
                batch.push_back(encode_dialogue(on_none));
                sources.push_back(keys[0]);
                sources.push_back(std::string());
            }
            written = keys.size() == 1 && corpus->add_dialogues(batch, tag, sources);
            before = corpus->dialogues()->generated();
            std::lock_guard<std::mutex> lock(texts_m);
            texts["/documents/harbour.txt"] = "The harbour of the old town now wakes at noon, since the trawlers "
                "moved to the new port, and the auction hall became a market of crafts for the visitors.";
            modified["/documents/harbour.txt"] = 3000;
            texts["/documents/rowing.txt"] = "Each spring the town council repaints the hulls of the rowing boats "
                "that the school uses for its races on the estuary.";
            modified["/documents/rowing.txt"] = 3000;
            stop_at = "/documents/rowing.txt";
        }
        bool stopped = false;
        {
            const auto corpus = std::make_shared<student_corpus>(j, ws, session, secret, policy, rules);
            try { corpus->update(walk, 4000, read, corpus_builder::pseudonymizer()); }
            catch (const inventory_stopped&) { stopped = true; }
        }
        // The next turn: the corpus opens on the text read again, and its first inventory takes the dialogue on the
        // former one out of the store, as its first feed would.
        const auto reopened = std::make_shared<student_corpus>(j, ws, session, secret, policy, rules);
        const bool opened_untouched = !reopened->take_rewrite() && reopened->dialogues()->generated() == 2;
        {
            std::lock_guard<std::mutex> lock(texts_m);
            stop_at.clear();
        }
        reopened->update(walk, 5000, read, corpus_builder::pseudonymizer());
        const bool rewrite = reopened->take_rewrite() && !reopened->take_rewrite();
        std::vector<std::string> held;
        reopened->dialogues()->for_each([&](std::string& d) { held.push_back(d); return true; });
        check(written && before == 2 && stopped && opened_untouched && rewrite && held.size() == 1 &&
              held[0].find("harbour") == std::string::npos,
            "the dialogues written on a document that an inventory stopped by the end of the service read again "
            "leave the store at the first inventory after the corpus opens again, the others staying");

        // A document that leaves while the teacher writes: the teacher writes again what the store lost.
        {
            std::lock_guard<std::mutex> lock(texts_m);
            stop_at.clear();
            texts.clear();
            modified.clear();
            texts["/documents/harbour.txt"] = harbour;
            modified["/documents/harbour.txt"] = 1000;
        }
        const std::string other = to_hex(random_bytes(16));
        const auto corpus = std::make_shared<student_corpus>(j, ws, other, random_bytes(32), policy, rules);
        corpus->update(walk, 2000, read, corpus_builder::pseudonymizer());
        distillation_settings settings;
        settings.dialogues = 50;
        settings.languages = english;
        settings.max_answer_tokens = 128;
        settings.passage_chars = 400;
        settings.documents = true;
        settings.tasks = {"summary"};
        std::atomic<bool> dropped{false};
        std::atomic<int> prepared{0};
        student_generation* generation = nullptr;
        teacher_services t;
        t.prepare = [&](const std::string&, const local_policy&, const std::function<bool()>&) {
            ++prepared;
            return teacher_services::preparation();
        };
        t.release = [] {};
        t.allowed = [] { return true; };
        t.ask = [&](const std::string&, const std::string& instructions, const std::string& question, long long,
                    double, unsigned long seed, const std::function<bool()>&) {
            // Once the first batch is written, the document leaves: an inventory takes the dialogues on it out of
            // the store and the host tells the generation, while the teacher writes the second batch, whose
            // answers on the passage copy it and are refused, so that no batch of the run is refused.
            if (corpus->dialogues()->generated() >= 25 && !dropped.exchange(true))
            {
                {
                    std::lock_guard<std::mutex> lock(texts_m);
                    texts.clear();
                }
                corpus->update(walk, 3000, read, corpus_builder::pseudonymizer());
                if (corpus->take_rewrite())
                    generation->documents_changed();
            }
            if (dropped && question.find("harbour") != std::string::npos && !instructions.empty())
            {
                teacher_answer a;
                a.ok = true;
                a.finish = "stop";
                a.text = "Here it is again. " + harbour;
                return a;
            }
            return test_answer(instructions, question, seed);
        };
        student_generation g(t, corpus, other, settings, [&] { return policy; }, [](const std::string&) {},
            [] { return static_cast<long long>(std::time(nullptr)); }, std::function<long long()>(),
            [&](std::vector<std::string>* texts_read, std::vector<std::string>* sources) {
                return corpus->passages(texts_read, 8u << 20, english, sources);
            });
        generation = &g;
        g.start();
        g.set_teacher("teacher-a");
        bool full = false;
        for (int k = 0; k < 600 && !full; ++k)
        {
            const student_generation::state st = g.snapshot();
            full = dropped && st.state == "ready" && st.dialogues == settings.dialogues;
            if (!full)
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        g.stop();
        size_t on_harbour = 0;
        corpus->dialogues()->for_each([&](std::string& d) {
            on_harbour += d.find("harbour") != std::string::npos ? 1 : 0;
            return true;
        });
        check(full && on_harbour == 0 && prepared == 2,
            "a document that leaves while the teacher writes has the teacher write again, once its writing ends, "
            "the dialogues the store lost with it (" + std::to_string(prepared.load()) + " preparations)");

        /*
            A workspace without the room of a batch written again: the batch goes whole, the teacher writing its
            dialogues again, and the inventory ends all the same, so that the next one waits for its time.
        */
        const std::string tight = join_path(root, "restarts-full");
        make_dirs(join_path(tight, "state"));
        const std::string tight_install = to_hex(random_bytes(16));
        workspace::create(join_path(tight, "workspace"), tight_install);
        journal tight_journal(join_path(tight, "state/training.db"));
        const std::string tight_secret = random_bytes(32), tight_session = to_hex(random_bytes(16));
        {
            std::lock_guard<std::mutex> lock(texts_m);
            texts.clear();
            modified.clear();
            texts["/documents/harbour.txt"] = harbour;
            modified["/documents/harbour.txt"] = 1000;
            texts["/documents/rowing.txt"] = "Each spring the town council repaints the hulls of the rowing boats "
                "that the school uses for its races on the estuary.";
            modified["/documents/rowing.txt"] = 1000;
        }
        long long used = 0;
        bool both = false;
        {
            workspace roomy(join_path(tight, "workspace"), tight_install, tight_journal, 1LL << 30);
            const auto first = std::make_shared<student_corpus>(tight_journal, roomy, tight_session, tight_secret,
                policy, rules);
            first->update(walk, 2000, read, corpus_builder::pseudonymizer());
            std::vector<std::string> got, keys, batch;
            first->passages(&got, 8u << 20, english, &keys);
            for (size_t k = 0; k < got.size(); ++k)
            {
                std::vector<dialogue_turn> turns(2);
                turns[0].role = "question";
                turns[1].role = "answer";
                turns[0].text = "Summarize:\n\n" + got[k];
                turns[1].text = got[k].find("rowing") != std::string::npos ? std::string(3000, 'x') :
                    std::string("The boats come back at dawn.");
                batch.push_back(encode_dialogue(turns));
            }
            both = got.size() == 2 && first->add_dialogues(batch, tag, keys);
            used = roomy.used();
        }
        workspace full_ws(join_path(tight, "workspace"), tight_install, tight_journal, used + 256);
        const auto crowded = std::make_shared<student_corpus>(tight_journal, full_ws, tight_session, tight_secret,
            policy, rules);
        {
            std::lock_guard<std::mutex> lock(texts_m);
            texts.erase("/documents/harbour.txt");
        }
        bool ended = true;
        for (int k = 0; k < 2; ++k)
        {
            try { crowded->update(walk, 3000 + k, read, corpus_builder::pseudonymizer()); }
            catch (const std::exception&) { ended = false; }
        }
        check(both && ended && crowded->take_rewrite() && crowded->dialogues()->generated() == 0,
            "a workspace without the room of a batch written again lets the batch go whole, and the inventory ends");
    }

    /*
        The quotas of R5 (D31): the relay of the student role admits an object whole against what is left of a
        day of UTC and lets its messages pass, counted; an object that the day cannot take waits for the next
        day, one that a whole day cannot take is refused for good, and a count given back to a new meter goes
        on. In the outbox of a student, an operation whose chunks the day refuses goes at once, and the message
        behind it leaves. A master asks the exclusion of students under a contribution of 0.9 at most.
    */
    void check_quotas()
    {
        memory_relay inner;
        const std::string session = to_hex(random_bytes(16));
        long long now = 86400 * 20000 + 3600;
        metered_relay meter(inner, [&] { return now; }, 3 << 20);
        const std::string chunk(1 << 20, 'c');
        meter.admit_object(session, 2 << 20);
        meter.put_chunk(session, "object-a", 0, chunk);
        meter.put_chunk(session, "object-a", 1, chunk);
        meter.deposit(session, "master", std::string(1000, 'm'));
        std::string read;
        meter.get_chunk(session, "object-a", 0, read);
        bool waits = false, whole = false;
        long long wait = 0;
        try { meter.admit_object(session, 16); }
        catch (const quota_refusal& e)
        {
            waits = e.quota() && e.transient() && e.answered() && !e.whole();
            wait = e.retry_after();
        }
        try { meter.admit_object(session, 4 << 20); }
        catch (const quota_refusal& e) { whole = e.quota() && !e.transient() && e.whole(); }
        bool message_passes = true;
        try { meter.deposit(session, "master", std::string(1000, 'm')); }
        catch (const std::exception&) { message_passes = false; }
        const long long spent = meter.used();
        now += 86400;
        bool next_day = true;
        try
        {
            meter.admit_object(session, 1 << 20);
            meter.put_chunk(session, "object-a", 2, chunk);
        }
        catch (const std::exception&) { next_day = false; }
        metered_relay again(inner, [&] { return now; }, 3 << 20);
        again.set_used(meter.day(), meter.used());
        bool kept = false;
        try { again.admit_object(session, 5 << 19); }
        catch (const quota_refusal& e) { kept = e.transient(); }
        check(waits && wait == 86400 - 3600 && whole && message_passes && spent == (3 << 20) + 2000 && next_day &&
              again.used() == (1 << 20) && kept,
            "the relay of a student admits an object whole against the rest of its day, a whole day being the bound "
            "of an object, and lets its messages pass, the count of a day going on in a new meter");

        // The outbox of a student under a day spent: the operation goes whole, its values back to its engine, and
        // the message held behind it leaves.
        relay_outbox outbox(false, 7);
        const long long group = outbox.begin_group();
        for (size_t k = 0; k < 3; ++k)
            outbox.put_chunk("object-c", k, chunk);
        outbox.deposit("master", "an update");
        outbox.end_group();
        outbox.deposit("master", "a report");
        const size_t before = inner.held(session, "master");
        std::vector<std::string> refused;
        bool flowed = true;
        try { refused = outbox.flush(again, session, nullptr, now); }
        catch (const std::exception&) { flowed = false; }
        std::vector<long long> sent, withdrawn;
        outbox.take_finished(sent, withdrawn);
        check(flowed && refused.size() == 1 && outbox.empty() && withdrawn == std::vector<long long>(1, group) &&
              sent.empty() && inner.held(session, "master") == before + 1 && inner.objects(session) == 1,
            "an operation that the day of a student cannot take goes whole at once, and the message behind it "
            "leaves");
        json request = json::object();
        request["min_contribution"] = 0.95;
        bool bounded = false;
        try { master_request::from_json(request); }
        catch (const schema_error&) { bounded = true; }
        request["min_contribution"] = 0.4;
        check(bounded && master_request::from_json(request).min_contribution == 0.4,
            "a master excludes the students under a contribution of 0.9 at most");
        // The adapters of a model of Albireo learn without the probabilities of the teachers (0.17.0).
        json tuning = json::object();
        tuning["objective"] = "fine_tuning";
        tuning["base_model"] = "model-x";
        tuning["teachers"] = json::array();
        json teacher = json::object();
        teacher["model"] = "teacher-x";
        tuning["teachers"].push_back(teacher);
        distillation_settings g;
        g.languages = {"fr"};
        g.max_answer_tokens = 256;
        tuning["generation"] = g.to_json();
        bool plain_tuning = true;
        try { master_request::from_json(tuning); }
        catch (const schema_error&) { plain_tuning = false; }
        g.probabilities = true;
        tuning["generation"] = g.to_json();
        bool adapters_refused = false;
        try { master_request::from_json(tuning); }
        catch (const schema_error&) { adapters_refused = true; }
        check(plain_tuning && adapters_refused, "a master of adapters asks its teachers for no probabilities");
    }

    /*
        A file of an area that a program holds, as the workspace sees it (0.2.0): its name made a folder that holds a
        file, which no removal of the workspace takes, nor the purge of the empty folders of an area, until
        hold_file() is called again with release, which gives the name back. Returns the path of the name held.
    */
    std::string hold_file(computer& c, const std::string& area, bool release = false, const std::string& held = "")
    {
        if (release)
        {
            remove_tree(held);
            return held;
        }
        const std::vector<file_entry> files = c.j->files(area);
        if (files.empty())
            return std::string();
        const std::string path = join_path(join_path(c.folder, "workspace"), files.front().path);
        remove_file(path);
        make_dirs(path);
        write_file_atomic(join_path(path, "held"), "held");
        return path;
    }

    bool wait_until(const std::function<bool()>& done, int seconds_at_most, std::vector<computer*> computers)
    {
        for (int k = 0; k < seconds_at_most * 2; ++k)
        {
            for (computer* c : computers)
                c->host->tick();
            if (done())
                return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
        return false;
    }

    // ---------------------------------------------------------------------------------------------------------------
    // The flows of the host with a relay of the test (0.10.0): test_host flows <scratch folder>.

    long long now_ms()
    {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    bool spin_until(const std::function<bool()>& done, int milliseconds = 10000)
    {
        for (int k = 0; k < milliseconds / 10; ++k)
        {
            if (done())
                return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return done();
    }

    /*
        The stop of the requests of a thread and of an installation: a thread whose scope stops leaves the request it
        waits for within a second and asks nothing more until its scope is reset; the cancel of an installation ends
        the requests of its threads, those of another installation and of the process going on; a runner told to
        stop while its engine waits for the relay stops within a second.
    */
    void check_flow_scopes(fake_relay& fake)
    {
        const std::string session = to_hex(random_bytes(16));
        {
            http_relay one(fake.base(), to_hex(random_bytes(32)));
            one.register_installation();
            fake.hold_requests("GET sessions/*/boxes");
            stop_scope scope;
            std::atomic<int> step{0};
            std::atomic<bool> ended{false}, silent{false}, again{false};
            std::atomic<long long> returned_at{0};
            std::thread t([&] {
                set_thread_scope(&scope);
                try { one.collect(session, "all", 0); }
                catch (const relay_failure& f) { ended = f.status() == 0; }
                returned_at = now_ms();
                const int before = fake.count("GET sessions/*/boxes/all");
                try { one.collect(session, "all", 0); }
                catch (const relay_failure& f) { silent = f.status() == 0; }
                silent = silent && fake.count("GET sessions/*/boxes/all") == before;
                step = 1;
                while (step.load() != 2)
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                scope.reset();
                try { one.collect(session, "all", 0); again = true; }
                catch (const std::exception&) {}
                set_thread_scope(nullptr);
            });
            spin_until([&] { return fake.waiting() == 1; });
            const long long stopped_at = now_ms();
            scope.stop();
            spin_until([&] { return step.load() == 1; });
            fake.release();
            step = 2;
            t.join();
            check(ended && returned_at - stopped_at < 1500, "a thread whose scope stops leaves the request it waits "
                "for within a second (" + std::to_string(returned_at - stopped_at) + " ms)");
            check(silent && again, "it asks nothing more until its scope is reset, then asks again");
        }
        {
            http_relay one(fake.base(), to_hex(random_bytes(32))), other(fake.base(), to_hex(random_bytes(32)));
            one.register_installation();
            other.register_installation();
            fake.hold_requests("GET sessions/*/space");
            std::atomic<int> ended{0};
            std::atomic<bool> other_done{false}, other_ok{false};
            std::vector<std::thread> threads;
            for (int k = 0; k < 2; ++k)
                threads.emplace_back([&] {
                    try { one.space(session); }
                    catch (const relay_failure& f) { if (f.status() == 0) ++ended; }
                });
            threads.emplace_back([&] {
                try { other.space(session); other_ok = true; }
                catch (const std::exception&) {}
                other_done = true;
            });
            spin_until([&] { return fake.waiting() == 3; });
            const long long cancelled_at = now_ms();
            one.cancel();
            spin_until([&] { return ended.load() == 2; }, 3000);
            const long long took = now_ms() - cancelled_at;
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            const bool other_waits = !other_done;
            fake.release();
            for (std::thread& t : threads)
                t.join();
            bool refused = false;
            try { one.space(session); }
            catch (const relay_failure& f) { refused = f.status() == 0; }
            check(ended == 2 && took < 1500 && refused, "the cancel of an installation ends the requests of its "
                "threads within a second (" + std::to_string(took) + " ms) and every later one");
            check(other_waits && other_ok && !http_cancelled(), "the requests of another installation and of the "
                "process go on");
        }
        // A stop during the pace of an upload sends nothing: a cancel of the installation, then a stop of the scope.
        for (int mode = 0; mode < 2; ++mode)
        {
            http_relay one(fake.base(), to_hex(random_bytes(32)));
            one.register_installation();
            http_relay::set_transfer_rates(64 << 10, 0);
            const int before = fake.count("PUT sessions/*/objects/*/chunks/*");
            stop_scope scope;
            std::atomic<bool> ended{false};
            std::atomic<long long> returned_at{0};
            std::thread t([&] {
                set_thread_scope(&scope);
                try { one.put_chunk(session, to_hex(random_bytes(16)), 0, std::string(1 << 20, 'x')); }
                catch (const relay_failure& f) { ended = f.status() == 0; }
                returned_at = now_ms();
                set_thread_scope(nullptr);
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            const long long stopped_at = now_ms();
            if (mode == 0)
                one.cancel();
            else
                scope.stop();
            t.join();
            http_relay::set_transfer_rates(0, 0);
            const long long took = returned_at - stopped_at;
            check(ended && took < 1000 && fake.count("PUT sessions/*/objects/*/chunks/*") == before,
                std::string(mode == 0 ? "the cancel of an installation" : "the stop of a scope") + " during the pace "
                "of an upload ends it within a second, its chunk not sent (" + std::to_string(took) + " ms)");
        }
        {
            std::unique_ptr<http_relay> relay(new http_relay(fake.base(), to_hex(random_bytes(32))));
            relay->register_installation();
            std::vector<std::vector<int>> documents(1);
            for (int k = 0; k < 4000; ++k)
                documents[0].push_back(k % 251);
            training_options options;
            options.seed = 7;
            std::unique_ptr<trainable> t = make_trainable("cygnus-test", documents, options);
            std::vector<float> state;
            t->get_parameters(state);
            session_settings settings;
            settings.min_students = 1;
            std::unique_ptr<master_engine> engine(new master_engine(*relay, session, t->layout(), state, settings));
            memory_checkpoint_store store;
            master_session ms;
            ms.poll_seconds = 1;
            ms.retry_seconds = 1;
            fake.hold_requests("GET sessions/*/");
            master_runner runner(std::move(engine), store, ms, [] { return seconds(); });
            runner.start();
            const bool waits = spin_until([&] { return fake.waiting() >= 1; });
            const long long stopping = now_ms();
            runner.stop();
            const long long took = now_ms() - stopping;
            fake.release();
            check(waits && took < 1500, "a runner told to stop while its engine waits for the relay stops within a "
                "second (" + std::to_string(took) + " ms)");
        }
    }

    /*
        The registration of an installation (0.10.0): two threads that find it forgotten post it once; a request that
        left before a registration ended and comes back refused after it asks again without posting; a relay that
        forgets the installation again has it posted again; a thread that waits for a registration leaves within half
        a second once its scope stops; and a registration refused for the rate gives its refusal and its pause to
        the thread that waited for it, which posts nothing.
    */
    void check_flow_registration(fake_relay& fake)
    {
        const std::string session = to_hex(random_bytes(16));
        const auto fresh = [&] {
            return std::unique_ptr<registering_relay>(new registering_relay(std::unique_ptr<http_relay>(
                new http_relay(fake.base(), to_hex(random_bytes(32))))));
        };
        {
            std::lock_guard<std::mutex> lock(fake.m);
            fake.register_delay_ms = 500;
        }
        std::unique_ptr<registering_relay> r = fresh();
        int posts = fake.count("POST installations");
        std::atomic<int> answered{0};
        std::vector<std::thread> both;
        for (int k = 0; k < 2; ++k)
            both.emplace_back([&] {
                try { r->space(session); ++answered; }
                catch (const std::exception&) {}
            });
        for (std::thread& t : both)
            t.join();
        check(answered == 2 && fake.count("POST installations") == posts + 1,
            "two threads that find their installation forgotten register it once");

        r = fresh();
        posts = fake.count("POST installations");
        fake.hold_requests("GET sessions/*/boxes");
        std::atomic<bool> late_ok{false};
        std::thread late([&] {
            try { r->collect(session, "all", 0); late_ok = true; }
            catch (const std::exception&) {}
        });
        spin_until([&] { return fake.waiting() == 1; });
        bool first_ok = false;
        try { r->space(session); first_ok = true; }
        catch (const std::exception&) {}
        fake.release();
        late.join();
        check(first_ok && late_ok && fake.count("POST installations") == posts + 1,
            "a request that left before the registration ended asks again without registering");
        {
            std::lock_guard<std::mutex> lock(fake.m);
            fake.forget = true;
        }
        bool again = false;
        try { r->space(session); again = true; }
        catch (const std::exception&) {}
        check(again && fake.count("POST installations") == posts + 2,
            "an installation the relay forgets again registers again");

        r = fresh();
        {
            std::lock_guard<std::mutex> lock(fake.m);
            fake.register_delay_ms = 3000;
        }
        posts = fake.count("POST installations");
        std::thread first([&] {
            try { r->space(session); }
            catch (const std::exception&) {}
        });
        fake.wait_for_count("POST installations", posts + 1);
        stop_scope scope;
        std::atomic<long long> left_at{0};
        std::atomic<bool> left{false};
        std::atomic<long long> stopped_at{0};
        std::thread waiter([&] {
            set_thread_scope(&scope);
            try { r->space(session); }
            catch (const relay_failure& f) { left = f.status() == 0; }
            left_at = now_ms();
            set_thread_scope(nullptr);
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(400));
        stopped_at = now_ms();
        scope.stop();
        waiter.join();
        first.join();
        check(left && left_at - stopped_at < 600 && fake.count("POST installations") == posts + 1,
            "a thread that waits for the registration leaves once its scope stops (" +
            std::to_string(left_at - stopped_at) + " ms)");

        r = fresh();
        {
            std::lock_guard<std::mutex> lock(fake.m);
            fake.register_delay_ms = 2000;
        }
        posts = fake.count("POST installations");
        stop_scope registering_scope;
        std::atomic<bool> registering_left{false}, waiter_ok{false};
        std::thread registering([&] {
            set_thread_scope(&registering_scope);
            try { r->space(session); }
            catch (const relay_failure& f) { registering_left = f.status() == 0; }
            set_thread_scope(nullptr);
        });
        fake.wait_for_count("POST installations", posts + 1);
        std::thread waiting([&] {
            try { r->space(session); waiter_ok = true; }
            catch (const std::exception&) {}
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        {
            std::lock_guard<std::mutex> lock(fake.m);
            fake.register_delay_ms = 0;
        }
        registering_scope.stop();
        registering.join();
        waiting.join();
        check(registering_left && waiter_ok && fake.count("POST installations") == posts + 2,
            "a registration that the stop of its own thread ends leaves another thread, whose scope runs, to "
            "register itself");

        r = fresh();
        {
            std::lock_guard<std::mutex> lock(fake.m);
            fake.register_delay_ms = 500;
            fake.register_status = 429;
        }
        posts = fake.count("POST installations");
        std::atomic<int> refusals{0};
        std::atomic<long long> pause{0};
        std::thread registers([&] {
            try { r->space(session); }
            catch (const relay_failure& f) { if (f.status() == 429) ++refusals; }
        });
        fake.wait_for_count("POST installations", posts + 1);
        std::thread waits([&] {
            try { r->space(session); }
            catch (const relay_failure& f)
            {
                if (f.status() == 429)
                {
                    ++refusals;
                    pause = f.retry_after();
                }
            }
        });
        registers.join();
        waits.join();
        {
            std::lock_guard<std::mutex> lock(fake.m);
            fake.register_delay_ms = 0;
            fake.register_status = 200;
        }
        check(refusals == 2 && pause == 60 && fake.count("POST installations") == posts + 1,
            "a registration refused for the rate gives its refusal and its pause to the thread that waited for it");
    }

    /*
        The protocol of the client of version 0.10.0 against the relay: a poll of two boxes and of the room is one
        request where the relay names the route, three otherwise; a route the relay does not know is asked no more;
        a refusal of the transfers of the day holds the chunks alone, and one of the joins of a session the joins of
        that session alone; the directory of a revision held comes back as 304; the removals of keys go 256 a
        request where the relay names the route, one a key otherwise.
    */
    void check_flow_protocol(fake_relay& fake)
    {
        const std::string session = to_hex(random_bytes(16)), key = to_hex(random_bytes(16));
        relay_poll_request q;
        q.boxes.push_back(std::make_pair("s." + key, 0LL));
        q.boxes.push_back(std::make_pair(std::string("all"), 0LL));
        q.space = true;
        http_relay named(fake.base(), to_hex(random_bytes(32)));
        named.register_installation();
        unsigned long long before = named.requests();
        int polls = fake.count("GET sessions/*/poll");
        const relay_poll_answer a = named.poll(session, q);
        check(named.feature("poll") && named.feature("bans") && named.requests() - before == 1 &&
            fake.count("GET sessions/*/poll") == polls + 1 && a.messages.size() == 2 && a.space.objects > 0,
            "a poll of two boxes and of the room is one request where the relay names the route");
        relay_poll_request reversed;
        reversed.boxes.push_back(std::make_pair(std::string("all"), 0LL));
        reversed.boxes.push_back(std::make_pair("s." + key, 0LL));
        before = named.requests();
        polls = fake.count("GET sessions/*/poll");
        const relay_poll_answer back = named.poll(session, reversed);
        check(named.requests() - before == 2 && fake.count("GET sessions/*/poll") == polls &&
            back.messages.size() == 2, "a poll in another order than the one of the route reads its boxes one by one");
        // The scope each refusal holds, row by row.
        const std::string at = "sessions/" + session;
        check(http_relay::scope_of(503, "busy", "database", "GET", at + "/space") == "*" &&
            http_relay::scope_of(503, "", "", "GET", at + "/space") == "*" &&
            http_relay::scope_of(503, "migration", "database", "POST", "sessions") == "*" &&
            http_relay::scope_of(503, "configuration", "", "POST", "sessions") == "x" &&
            http_relay::scope_of(503, "configuration", "", "GET", at + "/space") == "s:" + session &&
            http_relay::scope_of(429, "rate", "address", "GET", at + "/space") == "*" &&
            http_relay::scope_of(429, "daily_transfer", "transfer", "PUT", at + "/objects/" + key + "/chunks/0") ==
                "chunks" &&
            http_relay::scope_of(429, "joins", "joins", "POST", at + "/members") == "join:" + session &&
            http_relay::scope_of(429, "registrations", "registration", "POST", "installations") == "register" &&
            http_relay::scope_of(429, "refused", "", "GET", at + "/poll") == "feature:poll" &&
            http_relay::scope_of(429, "rate", "owner", "GET", at + "/space") == "sessions" &&
            http_relay::scope_of(429, "rate", "owner", "GET", "sessions") == "x" &&
            http_relay::scope_of(429, "rate", "installation", "GET", at + "/space") == "s:" + session &&
            http_relay::scope_of(429, "rate", "installation", "GET", "sessions") == "x",
            "each refusal holds its scope: every request for a busy relay, a database or an address, the chunks, the "
            "joins of a session, the registrations, a route, the sessions of an owner, a session or the requests "
            "that name none");
        {
            std::lock_guard<std::mutex> lock(fake.m);
            fake.named = false;
            fake.poll_known = false;
        }
        http_relay earlier(fake.base(), to_hex(random_bytes(32)));
        earlier.register_installation();
        before = earlier.requests();
        polls = fake.count("GET sessions/*/poll");
        earlier.poll(session, q);
        check(!earlier.feature("poll") && earlier.requests() - before == 3 &&
            fake.count("GET sessions/*/poll") == polls, "a relay of an earlier version is asked box by box");
        {
            std::lock_guard<std::mutex> lock(fake.m);
            fake.named = true;
        }
        http_relay lost(fake.base(), to_hex(random_bytes(32)));
        lost.register_installation();
        polls = fake.count("GET sessions/*/poll");
        before = lost.requests();
        lost.poll(session, q);
        const unsigned long long first_poll = lost.requests() - before;
        before = lost.requests();
        lost.poll(session, q);
        check(first_poll == 4 && lost.requests() - before == 3 && fake.count("GET sessions/*/poll") == polls + 1,
            "a route the relay does not know is asked no more");
        {
            std::lock_guard<std::mutex> lock(fake.m);
            fake.poll_known = true;
            fake.refuse_chunks = true;
        }
        const std::string object = to_hex(random_bytes(16));
        int puts = fake.count("PUT sessions/*/objects/*/chunks/*");
        int refused = 0;
        for (int k = 0; k < 2; ++k)
        {
            try { named.put_chunk(session, object, 0, "chunk"); }
            catch (const relay_failure& f) { if (f.status() == 429 && f.quota()) ++refused; }
        }
        const int deposits = fake.count("POST sessions/*/boxes/master");
        bool deposited = false;
        try { named.deposit(session, "master", "message"); deposited = true; }
        catch (const std::exception&) {}
        check(refused == 2 && fake.count("PUT sessions/*/objects/*/chunks/*") == puts + 1 && deposited &&
            fake.count("POST sessions/*/boxes/master") == deposits + 1,
            "a refusal of the transfers of the day holds the chunks alone");
        {
            std::lock_guard<std::mutex> lock(fake.m);
            fake.refuse_chunks = false;
            fake.refuse_joins = true;
        }
        const std::string other = to_hex(random_bytes(16));
        const int joins = fake.count("POST sessions/*/members");
        int joins_refused = 0;
        for (int k = 0; k < 2; ++k)
        {
            try { named.join(session, to_hex(random_bytes(16))); }
            catch (const relay_failure& f) { if (f.status() == 429) ++joins_refused; }
        }
        {
            std::lock_guard<std::mutex> lock(fake.m);
            fake.refuse_joins = false;
        }
        bool joined_other = false;
        try { named.join(other, to_hex(random_bytes(16))); joined_other = true; }
        catch (const std::exception&) {}
        check(joins_refused == 2 && joined_other && fake.count("POST sessions/*/members") == joins + 2,
            "a refusal of the joins of a session holds the joins of that session alone");
        const std::string lookup = to_hex(random_bytes(16));
        int held_back = 0;
        {
            std::lock_guard<std::mutex> lock(fake.m);
            held_back = fake.not_modified;
        }
        const std::vector<session_entry> listed = named.directory(lookup);
        const std::vector<session_entry> again = named.directory(lookup);
        int answered_304 = 0;
        {
            std::lock_guard<std::mutex> lock(fake.m);
            answered_304 = fake.not_modified - held_back;
        }
        check(listed.size() == 1 && again.size() == 1 && again[0].session == listed[0].session &&
            again[0].description == listed[0].description && answered_304 == 1,
            "the directory of a revision held comes back as 304, its sessions kept");
        {
            std::lock_guard<std::mutex> lock(fake.m);
            fake.always_304 = true;
        }
        http_relay fresh(fake.base(), to_hex(random_bytes(32)));
        fresh.register_installation();
        int unasked = 0;
        try { fresh.directory(lookup); }
        catch (const relay_failure& f) { unasked = f.status(); }
        {
            std::lock_guard<std::mutex> lock(fake.m);
            fake.always_304 = false;
        }
        check(unasked == 304, "a 304 to a request that named no revision is a refusal");
        {
            std::lock_guard<std::mutex> lock(fake.m);
            fake.chunk_304 = true;
        }
        int chunk_status = 0;
        bool chunk_taken = false;
        try
        {
            std::string bytes;
            chunk_taken = fresh.get_chunk(session, to_hex(random_bytes(16)), 0, bytes);
        }
        catch (const relay_failure& f)
        {
            chunk_status = f.status();
        }
        {
            std::lock_guard<std::mutex> lock(fake.m);
            fake.chunk_304 = false;
        }
        check(chunk_status == 304 && !chunk_taken, "a 304 to the reading of a chunk is a refusal");
        // A 304 that comes back after another reading replaced the entry gives that entry; after one that removed
        // it, the directory is asked whole.
        for (int mode = 0; mode < 2; ++mode)
        {
            http_relay one(fake.base(), to_hex(random_bytes(32)));
            one.register_installation();
            const std::string place = to_hex(random_bytes(16));
            one.directory(place);
            int before = 0;
            {
                std::lock_guard<std::mutex> lock(fake.m);
                fake.delay_304_ms = 800;
                before = fake.not_modified;
            }
            const int asked = fake.count("GET sessions");
            std::atomic<bool> served{false};
            std::thread reading([&] {
                try { served = one.directory(place).size() == 1; }
                catch (const std::exception&) {}
            });
            spin_until([&] {
                std::lock_guard<std::mutex> lock(fake.m);
                return fake.not_modified > before;
            });
            {
                std::lock_guard<std::mutex> lock(fake.m);
                fake.delay_304_ms = 0;
                fake.directory_tag = mode == 0 ? "\"" + std::string(32, 'c') + "\"" : std::string();
            }
            bool other = false;
            try { other = one.directory(place).size() == 1; }
            catch (const std::exception&) {}
            reading.join();
            const int requests = fake.count("GET sessions") - asked;
            bool named_none = false;
            {
                std::lock_guard<std::mutex> lock(fake.m);
                fake.directory_tag = "\"" + std::string(32, 'a') + "\"";
                named_none = fake.last_if_none_match.empty();
            }
            check(served && other && requests == (mode == 0 ? 2 : 3) && (mode == 0 || named_none), mode == 0 ?
                "a 304 that comes back after another reading replaced the entry gives that entry" :
                "a 304 that comes back after another reading removed the entry asks for the directory whole");
        }
        std::vector<std::string> keys;
        for (int k = 0; k < 300; ++k)
            keys.push_back(to_hex(random_bytes(16)));
        const int bans = fake.count("POST sessions/*/bans");
        named.leave_many(session, keys);
        size_t named_keys = 0;
        {
            std::lock_guard<std::mutex> lock(fake.m);
            named_keys = fake.bans.size();
            fake.named = false;
        }
        const int removals = fake.count("DELETE sessions/*/members/*");
        http_relay plain(fake.base(), to_hex(random_bytes(32)));
        plain.register_installation();
        plain.leave_many(session, std::vector<std::string>(keys.begin(), keys.begin() + 5));
        {
            std::lock_guard<std::mutex> lock(fake.m);
            fake.named = true;
        }
        check(fake.count("POST sessions/*/bans") == bans + 2 && named_keys == 300 &&
            fake.count("DELETE sessions/*/members/*") == removals + 5,
            "the removals of keys go 256 a request where the relay names the route, one a key otherwise (" +
            std::to_string(fake.count("POST sessions/*/bans") - bans) + " requests, " + std::to_string(named_keys) +
            " keys, " + std::to_string(fake.count("DELETE sessions/*/members/*") - removals) + " removals)");
    }

    // The session of the pool whose creation the relay did not answer yet; empty for none.
    std::string uncreated(training_host& h)
    {
        const json st = h.status();
        for (const json& s : st["schemas"].elements())
            if (!s["created"].as_bool(true))
                return s["session"].as_string();
        return std::string();
    }

    bool created(training_host& h, const std::string& session)
    {
        const json st = h.status();
        for (const json& s : st["schemas"].elements())
            if (s["session"].as_string() == session)
                return s["created"].as_bool(false);
        return false;
    }

    /*
        The halves of the tick and the locks of the host (0.10.0): while the tick of the master waits for the relay to
        create a session, the tick of the student and the status answer within a second; the stop of its scope ends
        that tick within a second, the session still to create, and a host started again creates it under the same
        name, a name the relay holds already counting as created. A session the relay refuses for its grant goes
        while the status answers, its files purged outside the lock of the host, and a host that stops while the
        window waits for the creation of a session stops within two seconds.
    */
    void check_flow_ticks(const std::string& root, fake_relay& fake)
    {
        computer master(root, "flows-master", std::string(), fake.base(), std::string());
        master.host->become_master();
        master_request r;
        r.title = "Session of the flows";
        r.rounds = 2;
        r.inner_steps = 2;
        r.round_seconds = 60;
        r.min_students = 2;
        {
            std::lock_guard<std::mutex> lock(fake.m);
            fake.create_answer = "failed";
        }
        try { master.host->create_session(r); }
        catch (const std::exception&) {}
        const std::string session = uncreated(*master.host);
        {
            std::lock_guard<std::mutex> lock(fake.m);
            fake.create_answer = "ok";
        }
        fake.hold_requests("POST sessions");
        master.offset += 61;
        const int asked = fake.count("POST sessions");
        stop_scope scope;
        std::atomic<long long> returned_at{0};
        std::thread ticking([&] {
            set_thread_scope(&scope);
            try { master.host->tick_master(); }
            catch (const std::exception&) {}
            returned_at = now_ms();
            set_thread_scope(nullptr);
        });
        const bool waits = fake.wait_for_count("POST sessions", asked + 1) && spin_until([&] {
            return fake.waiting() == 1; });
        long long t0 = now_ms();
        master.host->tick_student();
        const long long student_took = now_ms() - t0;
        t0 = now_ms();
        const json st = master.host->status();
        const long long status_took = now_ms() - t0;
        check(!session.empty() && waits && student_took < 1000 && status_took < 1000 && st.is_object(),
            "while the tick of the master waits for the relay, the tick of the student and the status answer (" +
            std::to_string(student_took) + " and " + std::to_string(status_took) + " ms)");
        const long long stopped_at = now_ms();
        scope.stop();
        ticking.join();
        fake.release();
        check(returned_at - stopped_at < 1500 && uncreated(*master.host) == session,
            "the stop of its scope ends the tick of the master within a second (" +
            std::to_string(returned_at - stopped_at) + " ms), the session still to create");
        {
            std::lock_guard<std::mutex> lock(fake.m);
            fake.create_answer = "id";
        }
        master.restart(fake.base());
        master.offset += 61;
        master.host->tick_master();
        std::vector<std::string> names;
        {
            std::lock_guard<std::mutex> lock(fake.m);
            names = fake.created;
            fake.create_answer = "grant";
        }
        bool same = names.size() >= 3;
        for (size_t k = names.size() >= 3 ? names.size() - 3 : 0; k < names.size(); ++k)
            same = same && names[k] == session;
        check(same && created(*master.host, session), "a host started again creates the session under the same name, "
            "a name the relay holds already counting as created");

        /*
            A session of a form of its architecture that the release of its master builds otherwise (0.13.0): started
            again under such a release, which the record of a session created by an earlier one does not name, the
            master dissolves it, its students told.
        */
        {
            master.host.reset();
            const std::string record_path = join_path(master.folder, "state/host.record");
            std::string sealed;
            read_file(record_path, sealed, 1 << 26);
            json record = json::parse_or_null(sealed.size() > 7 ? sealed.substr(7) : std::string());
            const bool checked_here = record["masters"][session]["release"].as_string() == ALBIREO_TRAINING_VERSION &&
                record["masters"][session]["fingerprint"].as_string().size() == 64;
            record["masters"][session].erase("release");
            write_file_atomic(record_path, "sealed:" + record.dump());
            master.other_release(true);
            master.start(fake.base());
            master.other_release(false);
            bool told = false;
            const json st = master.host->status();
            for (const json& e : st["events"].elements())
                told = told || e.as_string().find("trains a form of") != std::string::npos;
            check(checked_here && told, "a session of a form of its architecture that the release of its master builds "
                "otherwise is dissolved at its next start");
        }

        // A session the relay refuses for its grant: its files go outside the lock while the status answers.
        master.purge_delay_ms = 2000;
        master_request refused_request = r;
        refused_request.schema = "Refused schema";
        const int before = fake.count("POST sessions");
        std::atomic<bool> refused{false};
        std::thread window([&] {
            try { master.host->create_session(refused_request); }
            catch (const std::exception& e) { refused = std::string(e.what()).find("refused") != std::string::npos; }
        });
        fake.wait_for_count("POST sessions", before + 1);
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        t0 = now_ms();
        master.host->status();
        const long long during = now_ms() - t0;
        window.join();
        master.purge_delay_ms = 0;
        bool gone = true;
        // The status is kept while its list is read: a range over a part of a temporary would outlive it.
        const json after_refusal = master.host->status();
        for (const json& s : after_refusal["schemas"].elements())
            gone = gone && s["schema"].as_string() != "Refused schema";
        check(refused && gone && during < 500, "a session the relay refuses for its grant goes, its files purged "
            "outside the lock while the status answers (" + std::to_string(during) + " ms)");

        // A host that stops while the window waits for the creation of a session.
        {
            std::lock_guard<std::mutex> lock(fake.m);
            fake.create_answer = "ok";
        }
        fake.hold_requests("POST sessions");
        master_request third = r;
        third.schema = "Third schema";
        const int third_before = fake.count("POST sessions");
        std::thread waiting_window([&] {
            try { master.host->create_session(third); }
            catch (const std::exception&) {}
        });
        fake.wait_for_count("POST sessions", third_before + 1);
        spin_until([&] { return fake.waiting() == 1; });
        t0 = now_ms();
        master.host->stop();
        const long long stop_took = now_ms() - t0;
        fake.release();
        waiting_window.join();
        check(stop_took < 2000, "a host that stops while the window waits for the creation of a session stops (" +
            std::to_string(stop_took) + " ms)");
    }

    void check_flows(const std::string& root)
    {
        fake_relay fake;
        check_flow_scopes(fake);
        check_flow_registration(fake);
        check_flow_protocol(fake);
        check_flow_ticks(root, fake);
    }

    /*
        One computer alone (0.11.0): it leads its infrastructure and takes part in its own session as its only
        student, as the window does it, the master deciding on the request of its own computer.
    */
    void check_single_computer(const std::string& root, const std::string& relay, const std::string& worker)
    {
        computer solo(root, "solo", worker, relay, texts[0]);
        std::vector<computer*> all = {&solo};
        solo.host->become_master();
        master_request r;
        r.title = "Session of one computer";
        r.architecture = "cygnus-test";
        r.automatic = false;
        r.rounds = 3;
        r.inner_steps = 4;
        r.round_seconds = 90;
        r.min_students = 1;
        const std::string session = solo.host->create_session(r)["session"].as_string();
        student_request join;
        join.offer.memory_mb = 4096;
        join.offer.tokens_per_second = 100;
        std::string joined;
        try
        {
            joined = solo.host->join_session(join)["session"].as_string();
        }
        catch (const std::exception& e)
        {
            std::printf("     join: %s\n", e.what());
        }
        const json before = solo.host->status()["student"];
        const corpus_builder::counts counts = solo.inventory();
        const json after = solo.host->status()["student"];
        check(joined == session && before["corpus_documents"].as_int(0) == -1 && counts.used == 3 &&
              after["corpus_documents"].as_int(-1) == 3,
            "a computer that leads its infrastructure joins its own session, and its inventory counts its documents (" +
            std::to_string(counts.used) + ")");
        std::string key;
        const bool waiting = wait_until([&] {
            const json st = solo.host->status();
            for (const json& p : st["master"]["pending"].elements())
                key = p["key"].as_string();
            return !key.empty();
        }, 120, all);
        if (waiting)
            solo.host->accept(key);
        const bool closed = wait_until([&] {
            const json st = solo.host->status();
            return st["master"]["closed"].as_bool(false) && !st.contains("student");
        }, 900, all);
        const json st = solo.host->status();
        if (!closed)
            std::printf("     master: %s\n     student: %s\n", st["master"].dump().substr(0, 1500).c_str(),
                st["student"].dump().substr(0, 1500).c_str());
        check(waiting && closed && st["master"]["rounds"].as_int(0) >= 3 &&
              st["last_student"]["end_reason"].as_string() == "objective_reached",
            "its master accepts it, and the session reaches its last round with that computer as its only student");
    }
}

int main(int argc, char** argv)
{
#if defined(SIGPIPE)
    // A request that a stop ends may still write to its socket, shut down meanwhile: the error tells it, as on
    // Windows, and no signal ends the program (0.10.0).
    std::signal(SIGPIPE, SIG_IGN);
#endif
    if (argc == 3 && std::string(argv[1]) == "flows")
    {
        try
        {
            check_flows(join_path(argv[2], "host-" + to_hex(random_bytes(4))));
        }
        catch (const std::exception& e)
        {
            check(false, std::string("exception: ") + e.what());
        }
        std::printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
        return failures ? 1 : 0;
    }
    if (argc == 3 && std::string(argv[1]) == "generation")
    {
        try
        {
            const std::string scratch = join_path(argv[2], "host-" + to_hex(random_bytes(4)));
            check_student_generation(scratch);
            check_student_scoring(scratch);
            check_student_passages(scratch);
            check_corpus_during_inventory(scratch);
            check_student_restarts(scratch);
            check_quotas();
        }
        catch (const std::exception& e)
        {
            check(false, std::string("exception: ") + e.what());
        }
        std::printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
        return failures ? 1 : 0;
    }
    if (argc == 5 && std::string(argv[1]) == "single")
    {
        try
        {
            check_single_computer(join_path(argv[4], "host-" + to_hex(random_bytes(4))), argv[2], argv[3]);
        }
        catch (const std::exception& e)
        {
            check(false, std::string("exception: ") + e.what());
        }
        std::printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
        return failures ? 1 : 0;
    }
    if (argc < 4)
    {
        std::printf("usage: test_host <address of the relay> <worker program> <scratch folder>\n");
        return 2;
    }
    const std::string relay = argv[1], worker = argv[2];
    const std::string root = join_path(argv[3], "host-" + to_hex(random_bytes(4)));
    try
    {
        check_student_generation(root);
        check_student_passages(root);
        check_corpus_during_inventory(root);
        check_student_restarts(root);
        check_quotas();
        check_single_computer(root, relay, worker);
        computer master(root, "master", std::string(), relay, std::string());
        computer first(root, "first", worker, relay, texts[0]);
        computer second(root, "second", worker, relay, texts[1]);
        computer third(root, "third", worker, relay, texts[0]);
        std::vector<computer*> all = {&master, &first, &second, &third};

        master_request r;
        r.title = "Session of the test of the hosts";
        r.architecture = "cygnus-test";
        // The sessions of this test take the requests that meet their rules at once; the block below
        // checks the master that decides on each of them.
        r.automatic = true;
        r.rounds = 6;
        r.inner_steps = 4;
        r.round_seconds = 90;
        r.min_students = 2;
        /*
            An infrastructure has one master: it draws the identity whose fingerprint its students pin,
            and a computer that pinned another identity, or none, leads no session and joins none of its
            sessions.
        */
        const std::string identity = master.host->become_master();
        bool twice_master = false;
        try { master.host->become_master(); }
        catch (const std::runtime_error&) { twice_master = true; }
        bool leads_without_identity = false;
        try { first.host->create_session(r); }
        catch (const std::runtime_error&) { leads_without_identity = true; }
        check(identity.size() == 64 && master.host->is_master() && twice_master && !first.host->is_master() &&
              leads_without_identity,
            "the master of the infrastructure draws its identity once, and a computer without one leads no "
            "session");
        // A master without sessions stops leading, its identity kept aside, and takes the same one back (0.9.0).
        master.host->relinquish_master();
        const bool left_lead = !master.host->is_master();
        bool relinquished_twice = false;
        try { master.host->relinquish_master(); }
        catch (const std::runtime_error&) { relinquished_twice = true; }
        const std::string taken_back = master.host->become_master();
        check(left_lead && relinquished_twice && taken_back == identity && master.host->is_master(),
            "a master without sessions stops leading and takes back the identity its students pinned");
        /*
            A relay that creates a session with a grant alone refuses one asked without it before it writes anything:
            the session goes whole, with nothing to purge (0.9.0). The scratch folder of the relay of the tests
            (relay/tests/serve.sh), which TEST_RELAY_WORK names, takes the setting for this check alone.
        */
        if (const char* work = std::getenv("TEST_RELAY_WORK"))
        {
            const std::string overrides = join_path(work, "overrides.json");
            write_file_atomic(overrides, "{\"require_grant\": true}");
            master_request ungranted = r;
            ungranted.title = "Session asked without a grant";
            std::string refusal;
            try { master.host->create_session(ungranted); }
            catch (const std::runtime_error& e) { refusal = e.what(); }
            remove_file(overrides);
            const json st = master.host->status();
            bool kept = false;
            for (const json& one : st["schemas"].elements())
                kept = kept || one["title"].as_string() == ungranted.title;
            check(refusal.find("the relay refused the session") != std::string::npos &&
                  refusal.find("needs a grant of the operator") != std::string::npos && !kept &&
                  st["schemas"].size() == 0,
                "a session the relay refuses for want of a grant goes whole, with nothing to purge (" + refusal + ")");
        }
        else
        {
            std::printf("note TEST_RELAY_WORK unset: the refusal of a session without a grant is not checked\n");
        }
        // The students of the first sessions join when the test asks them to; a later block lets them take part on
        // their own.
        for (computer* c : {&first, &second, &third})
        {
            c->host->pin_master(identity, std::vector<std::string>());
            c->host->set_computer("PC", false);
        }
        bool both = false;
        try { first.host->become_master(); }
        catch (const std::runtime_error&) { both = true; }
        check(both && first.host->master_fingerprint() == identity && !first.host->is_master(),
            "a computer that pinned a master does not become one");

        /*
            The computers that take part on their own: each looks for the open session of its master and asks
            to join, under the name its administrator gave it, and the master assigns it. A computer the
            master excludes is turned away from that session and from the next one, without reaching the
            window, until the master readmits it.
        */
        // The status is kept while its lists are read: a range over a part of a temporary would outlive it.
        const auto pending_names = [&]() {
            std::vector<std::string> names;
            const json st = master.host->status();
            for (const json& p : st["master"]["pending"].elements())
                names.push_back(p["name"].as_string());
            std::sort(names.begin(), names.end());
            return names;
        };
        const auto key_of = [&](const std::string& name) {
            const json st = master.host->status();
            for (const json& p : st["master"]["pending"].elements())
                if (p["name"].as_string() == name)
                    return p["key"].as_string();
            return std::string();
        };
        master_request assigned = r;
        assigned.title = "Session whose students its master assigns";
        assigned.automatic = false;
        assigned.rounds = 2;
        const std::string session_assigned = master.host->create_session(assigned)["session"].as_string();
        first.host->set_computer("PC-first", true);
        second.host->set_computer("PC-second", true);
        // A subscription leaves the computer once its corpus holds documents, which an inventory builds.
        const auto joined_and_inventoried = [&](std::vector<computer*> students) {
            const bool joined = wait_until([&] {
                for (computer* c : students)
                    if (!c->host->status().contains("student"))
                        return false;
                return true;
            }, 60, all);
            for (computer* c : students)
                c->inventory();
            return joined;
        };
        const bool both_joined = joined_and_inventoried({&first, &second});
        const bool both_waiting = wait_until([&] {
            return pending_names() == std::vector<std::string>{"PC-first", "PC-second"};
        }, 120, all);
        const bool waiting_named = both_joined && both_waiting &&
            master.host->status()["master"]["members"].as_int(-1) == 0;
        check(waiting_named, "each computer that takes part asks to join on its own, and waits for its master under "
            "its name");
        if (!waiting_named)
        {
            std::string seen_names;
            for (const std::string& n : pending_names())
                seen_names += " " + n;
            std::printf("     waiting:%s; looks: %s / %s\n", seen_names.c_str(),
                first.host->status()["role"]["computer"]["look"].as_string().c_str(),
                second.host->status()["role"]["computer"]["look"].as_string().c_str());
        }
        const std::string second_identity = second.host->status()["role"]["computer"]["fingerprint"].as_string();
        master.host->accept(key_of("PC-first"));
        master.host->exclude(key_of("PC-second"));
        const bool second_out = wait_until([&] {
            return !second.host->status().contains("student") &&
                second.host->status()["last_student"]["session"].as_string() == session_assigned;
        }, 120, all);
        bool marked = false;
        const json registry = master.host->status();
        for (const json& k : registry["students"].elements())
            marked = marked || (k["identity"].as_string() == second_identity && k["excluded"].as_bool(false) &&
                k["name"].as_string() == "PC-second");
        check(second_out && second.host->status()["last_student"]["end_reason"].as_string() == "excluded" && marked,
            "the computer the master excludes is told so, purges its subscription, and its master keeps the decision");
        master.host->dissolve();
        const bool assigned_closed = wait_until([&] {
            return master.host->status()["master"]["closed"].as_bool(false) &&
                !first.host->status().contains("student");
        }, 120, all);
        master.host->purge_master();
        master_request next = assigned;
        next.title = "Next session whose students its master assigns";
        const std::string session_next = master.host->create_session(next)["session"].as_string();
        const bool both_again = joined_and_inventoried({&first, &second});
        const bool turned_away = wait_until([&] {
            return pending_names() == std::vector<std::string>{"PC-first"} &&
                second.host->status()["last_student"]["session"].as_string() == session_next;
        }, 120, all);
        check(assigned_closed && both_again && turned_away &&
              second.host->status()["last_student"]["end_reason"].as_string() == "excluded",
            "in the next session the excluded computer is turned away at once, and never reaches the window");
        master.host->readmit(second_identity);
        student_request asked;
        asked.session = session_next;
        second.host->join_session(asked);
        second.inventory();
        const bool back_again = wait_until([&] {
            return pending_names() == std::vector<std::string>{"PC-first", "PC-second"};
        }, 120, all);
        check(back_again, "readmitted, the computer reaches the window of its master again");
        first.host->set_computer("PC-first", false);
        second.host->set_computer("PC-second", false);
        master.host->dissolve();
        const bool next_closed = wait_until([&] {
            return master.host->status()["master"]["closed"].as_bool(false) &&
                !first.host->status().contains("student") && !second.host->status().contains("student");
        }, 120, all);
        master.host->purge_master();
        check(next_closed, "the sessions of the computers that take part close as the others do");
        // The purges of these sessions are behind; the blocks that follow count their own.
        for (computer* c : all)
            c->purged.clear();

        /*
            The pool and its schemas (D23, D24): the default schema and a schema of its own name run side by
            side; the computers that take part ask the default schema, and their master assigns one to each
            schema, which moves it there without its administrator. A computer moved back joins the default
            schema again, and one sent to a schema the master destroys comes back to it a day later. A new
            version of the default schema starts from its state, and its members move to it on their own while
            the former version ends and goes.
        */
        {
            master_request pooled = r;
            pooled.title = "Default schema of the pool";
            pooled.automatic = false;
            pooled.rounds = 1000;
            pooled.min_students = 1;
            const std::string def = master.host->create_session(pooled)["session"].as_string();
            master_request special = pooled;
            special.title = "Specific schema";
            special.schema = "Specific schema";
            const std::string spec = master.host->create_session(special)["session"].as_string();
            bool unnamed = false;
            try { master.host->create_session(pooled); }
            catch (const std::runtime_error&) { unnamed = true; }
            const json pool = master.host->status();
            check(pool["schemas"].size() == 2 && pool["master"]["session"].as_string() == def &&
                  pool["master"]["default"].as_bool(false) && unnamed,
                "the first session opens the default schema of the pool, and a named one another schema beside it");
            // Each subscription builds its corpus once its session is known: a move starts a new one, and so does a
            // computer that asks the same session again, its former corpus purged.
            // An inventory as the service takes one: for a session it has not read for, or a subscription that took
            // none yet, a corpus taken back from an earlier session waiting for it (D15).
            const auto follow = [&](computer& c) {
                const json st = c.host->status();
                const std::string now_in = st["student"]["session"].as_string();
                if (!now_in.empty() && (now_in != c.inventoried || st["student"]["corpus_documents"].as_int(0) <= 0 ||
                        c.host->corpus_age() < 0))
                {
                    c.inventory();
                    c.inventoried = now_in;
                }
            };
            const auto in_session = [&](computer& c, const std::string& s) {
                follow(c);
                const json st = c.host->status();
                return st["student"]["session"].as_string() == s && st["student"]["accepted"].as_bool(false);
            };
            first.host->set_computer("PC-first", true);
            second.host->set_computer("PC-second", true);
            const bool asked = wait_until([&] {
                follow(first);
                follow(second);
                return pending_names() == std::vector<std::string>{"PC-first", "PC-second"};
            }, 180, all);
            const std::string first_identity = first.host->status()["role"]["computer"]["fingerprint"].as_string();
            master.host->assign(first_identity, spec);
            master.host->assign(second_identity, def);
            const bool placed = wait_until([&] { return in_session(first, spec) && in_session(second, def); },
                300, all);
            check(asked && placed && first.host->status()["last_student"]["end_reason"].as_string() == "moved",
                "the computers ask the default schema, and each joins the schema its master assigns, moved there "
                "without its administrator");
            if (!placed)
                std::printf("     first: %s, second: %s\n", first.host->status().dump().substr(0, 600).c_str(),
                    second.host->status()["student"].dump().c_str());
            master.host->assign(first_identity, def);
            const bool back = wait_until([&] { return in_session(first, def); }, 300, all);
            master.host->assign(second_identity, spec);
            const bool second_moved = wait_until([&] { return in_session(second, spec); }, 300, all);
            // A computer its master never admitted asks the default schema too, and waits there for its decision
            // whatever the time: anyone holding the published fingerprint may ask.
            third.host->set_computer("PC-third", true);
            const auto waits_in_default = [&](const std::string& name) {
                const std::vector<std::string> names = pending_names();
                return std::find(names.begin(), names.end(), name) != names.end();
            };
            const bool third_asks = wait_until([&] {
                follow(third);
                return waits_in_default("PC-third");
            }, 300, all);
            master.host->destroy_schema(spec);
            bool kept_default = false;
            try { master.host->destroy_schema(def); }
            catch (const std::runtime_error&) { kept_default = true; }
            // Out of the destroyed schema, the computer waits in the default schema until a day passed.
            const bool held = wait_until([&] {
                follow(second);
                return pending_names() == std::vector<std::string>{"PC-second", "PC-third"};
            }, 300, all) && !in_session(second, def);
            for (computer* c : all)
                c->offset += 86400 + 60;
            const bool day_later = wait_until([&] { return in_session(second, def); }, 300, all);
            // The ticks of the day after the stranger came, which never admit it.
            wait_until([&] { follow(third); return false; }, 10, all);
            const bool stranger_waits = third_asks && waits_in_default("PC-third") && !in_session(third, def);
            check(back && second_moved && held && day_later && kept_default,
                "a computer moved back joins the default schema again, the computers of a destroyed schema join it "
                "a day later, and the default schema is never destroyed");
            check(stranger_waits, "a computer its master never admitted waits in the default schema for its "
                "decision, a day and more");
            /*
                Admitted to a schema of its own name, the computer its administrator takes out of it is assigned
                there no more, and does not follow its master sending it back: a schema its administrator left is
                joined again on request only.
            */
            master_request other = pooled;
            other.title = "Other schema";
            other.schema = "Other schema";
            const std::string other_session = master.host->create_session(other)["session"].as_string();
            const std::string third_identity = third.host->status()["role"]["computer"]["fingerprint"].as_string();
            master.host->assign(third_identity, other_session);
            const bool third_in = wait_until([&] { return in_session(third, other_session); }, 300, all);
            third.host->leave();
            const bool released = wait_until([&] {
                follow(third);
                const json st = master.host->status();
                for (const json& k : st["students"].elements())
                    if (k["identity"].as_string() == third_identity)
                        return k["assigned"].as_bool(false) && k["schema"].as_string().empty();
                return false;
            }, 300, all);
            const bool third_back = wait_until([&] {
                follow(third);
                return waits_in_default("PC-third");
            }, 300, all);
            master.host->assign(third_identity, other_session);
            const auto refused_move = [&] {
                const json st = third.host->status();
                for (const json& e : st["events"].elements())
                    if (e.as_string().find("which it does not join: a session it left for good") != std::string::npos)
                        return true;
                return false;
            };
            const bool not_followed = wait_until([&] {
                follow(third);
                return refused_move();
            }, 300, all);
            wait_until([&] { follow(third); return false; }, 10, all);
            check(third_in && released && third_back && not_followed && !in_session(third, other_session),
                "the computer its administrator takes out of a schema is assigned there no more, and does not follow "
                "its master sending it back");
            if (!(third_in && released && third_back && not_followed))
                std::printf("     in %d released %d back %d refused %d; third: %s\n", third_in, released, third_back,
                    not_followed, third.host->status().dump().substr(0, 1500).c_str());
            // A later version of that schema is no way back either: the computer tries the session its master
            // moves it to, refuses the schema its administrator left, then asks the default schema again.
            const std::string other_next = master.host->new_version(other_session, other)["session"].as_string();
            const bool next_runs = wait_until([&] {
                const json st = master.host->status();
                for (const json& one : st["schemas"].elements())
                    if (one["session"].as_string() == other_next)
                        return one["running"].as_bool(false);
                return false;
            }, 120, all);
            master.host->assign(third_identity, other_next);
            const auto told = [&](const std::string& part) {
                const json st = third.host->status();
                for (const json& e : st["events"].elements())
                    if (e.as_string().find(part) != std::string::npos)
                        return true;
                return false;
            };
            const bool version_refused = wait_until([&] {
                follow(third);
                return told("the administrator of this computer left the schema of this session");
            }, 300, all);
            const bool asks_default_again = wait_until([&] {
                follow(third);
                return waits_in_default("PC-third");
            }, 300, all);
            const bool kept_out = !in_session(third, other_next);
            check(next_runs && version_refused && asks_default_again && kept_out,
                "nor does it follow its master to a later version of the schema its administrator left");
            if (!(next_runs && version_refused && asks_default_again && kept_out))
            {
                const json t = third.host->status(), m = master.host->status();
                std::printf("     runs %d refused %d default %d out %d; third student %s look %s\n", next_runs,
                    version_refused, asks_default_again, kept_out, t["student"].dump().substr(0, 600).c_str(),
                    t["role"]["computer"]["look"].as_string().c_str());
                for (const json& e : t["events"].elements())
                    std::printf("       third: %s\n", e.as_string().c_str());
                for (const json& e : m["events"].elements())
                    std::printf("       master: %s\n", e.as_string().c_str());
            }
            /*
                On the documents of the computer, the budget of a schema goes on from what its sessions spent: under
                a budget that holds one iteration, the computer leaves the schema at its second one, its spending
                kept, starts again on that spending when its administrator joins the schema again, and is refused
                once its budget falls below it.
            */
            dlib::privacy_accountant one_round, two_rounds;
            one_round.add_gaussian(1.0);
            one_round.add_pure(1.0);
            two_rounds = one_round;
            two_rounds.compose(one_round);
            const double one_spent = one_round.epsilon(1e-6);
            // The policy of the test computers (their folder of documents, without Pseudalis), under a budget.
            local_policy usual;
            usual.pseudonymize = false;
            local_policy bounded = usual;
            bounded.noise_floor = 1.0;
            bounded.max_epsilon = (one_spent + two_rounds.epsilon(1e-6)) / 2;
            third.host->set_policy(bounded);
            master_request budgeted = pooled;
            budgeted.title = "Budget schema";
            budgeted.schema = "Budget schema";
            const std::string budget_session = master.host->create_session(budgeted)["session"].as_string();
            master.host->assign(third_identity, budget_session);
            const bool budget_spent = wait_until([&] {
                follow(third);
                const json st = third.host->status();
                return st["last_student"]["session"].as_string() == budget_session &&
                    st["last_student"]["end_reason"].as_string() == "privacy_budget";
            }, 300, all);
            // Its master releases the computer once it reads its departure: an assignment made before then would go
            // with it, so that the test assigns it again afterwards.
            const bool departure_read = budget_spent && wait_until([&] {
                follow(third);
                const json st = master.host->status();
                for (const json& k : st["students"].elements())
                    if (k["identity"].as_string() == third_identity)
                        return k["assigned"].as_bool(false) && k["schema"].as_string().empty();
                return false;
            }, 300, all);
            // Its administrator keeps it out, so that it asks no other schema on its own, and leaves the default one.
            third.host->set_computer("PC-third", false);
            if (third.host->status().contains("student"))
                third.host->leave();
            const bool third_free = wait_until([&] { return !third.host->status().contains("student"); }, 120, all);
            student_request again_budget;
            again_budget.session = budget_session;
            bool rejoined = false;
            try
            {
                third.host->join_session(again_budget);
                rejoined = true;
            }
            catch (const std::exception& e)
            {
                std::printf("     the budget schema is not joined again: %s\n", e.what());
            }
            // Its master released the computer when it left: the request waits for an assignment.
            master.host->assign(third_identity, budget_session);
            double carried = 0;
            const bool started_on_spending = rejoined && wait_until([&] {
                follow(third);
                const json st = third.host->status();
                carried = st["student"]["epsilon"].as_double(0);
                return carried > 0 || !st.contains("student");
            }, 300, all) && std::fabs(carried - one_spent) < 1e-9;
            const bool left_again = wait_until([&] {
                follow(third);
                const json st = third.host->status();
                return !st.contains("student") && st["last_student"]["end_reason"].as_string() == "privacy_budget";
            }, 300, all);
            local_policy lowered = bounded;
            lowered.max_epsilon = one_spent / 2;
            third.host->set_policy(lowered);
            bool refused_below = false;
            try { third.host->join_session(again_budget); }
            catch (const std::runtime_error& e)
            {
                refused_below = std::string(e.what()).find("spent the privacy budget") != std::string::npos;
            }
            check(budget_spent && departure_read && third_free && started_on_spending && left_again && refused_below,
                "the budget of a schema goes on across its sessions on the computer, and a schema whose budget is "
                "spent is joined no more");
            if (!(budget_spent && departure_read && third_free && started_on_spending && left_again && refused_below))
            {
                const json t = third.host->status(), m = master.host->status();
                std::printf("     spent %d departure %d free %d carried %.6f of %.6f left %d refused %d; third student "
                    "%s look %s\n", budget_spent, departure_read, third_free, carried, one_spent, left_again,
                    refused_below, t["student"].dump().substr(0, 600).c_str(),
                    t["role"]["computer"]["look"].as_string().c_str());
                const auto last = [](const json& events) {
                    const size_t n = events.elements().size();
                    return std::vector<json>(events.elements().begin() + (n > 25 ? n - 25 : 0),
                        events.elements().end());
                };
                for (const json& e : last(t["events"]))
                    std::printf("       third: %s\n", e.as_string().c_str());
                for (const json& e : last(m["events"]))
                    std::printf("       master: %s\n", e.as_string().c_str());
            }
            third.host->set_policy(usual);
            third.host->set_computer("PC-third", false);
            if (third.host->status().contains("student"))
                third.host->leave();
            master.host->destroy_schema(other_next);
            master.host->destroy_schema(budget_session);
            // The next version of the default schema, from its state, under the rules of a fine tuning: the schema
            // paused, its rounds come to rest before the version.
            master.host->pause_master(def);
            // The status is kept while its lists are read: a range over a part of a temporary would outlive it.
            const auto digest_of = [&](const std::string& s) {
                const json st = master.host->status();
                for (const json& one : st["schemas"].elements())
                    if (one["session"].as_string() == s)
                        return one["digest"].as_string();
                return std::string();
            };
            std::string reached;
            int same_reads = 0;
            const bool still = wait_until([&] {
                const std::string now_digest = digest_of(def);
                same_reads = !now_digest.empty() && now_digest == reached ? same_reads + 1 : 0;
                reached = now_digest;
                return same_reads >= 20;
            }, 300, all);
            master_request tuned = pooled;
            tuned.objective = "fine_tuning";
            tuned.title = "Default schema, fine tuning";
            // A version keeps the tokenizer of its schema: a folder for another one is refused before the former
            // version pauses (0.11.0).
            master_request trained = tuned;
            trained.tokenizer_folder = join_path(master.folder, "data");
            bool folder_refused = false;
            try { master.host->new_version(def, trained); }
            catch (const std::runtime_error& e)
            {
                folder_refused = std::string(e.what()).find("keeps the tokenizer of its schema") != std::string::npos;
            }
            // The message is thrown before the version marks or pauses the former one, as new_version() orders it.
            check(folder_refused, "a version that names a folder for its tokenizer is refused");
            /*
                The version starts from the state the schema accepted last when it opens: a round under way of the
                former version that outlived the readings above, on a computer busy elsewhere, ends after it and is
                not handed on (master_engine::pause()). The states read just before the version and just after it
                bracket the state it starts from, the same state when no round ended in between.
            */
            const std::string before_version = digest_of(def);
            const std::string v2 = master.host->new_version(def, tuned)["session"].as_string();
            const std::string after_version = digest_of(def);
            const auto from_state = [&](const std::string& d) {
                return !d.empty() && (d == before_version || d == after_version);
            };
            std::string v2_digest;
            const bool started = wait_until([&] {
                v2_digest = digest_of(v2);
                return !v2_digest.empty();
            }, 120, all);
            const bool followed = wait_until([&] { return in_session(first, v2) && in_session(second, v2); },
                300, all);
            const bool former_gone = wait_until([&] {
                const json st = master.host->status();
                for (const json& s : st["schemas"].elements())
                    if (s["session"].as_string() == def)
                        return false;
                return true;
            }, 300, all);
            const json after = master.host->status();
            if (!(still && started && from_state(v2_digest) && followed && former_gone))
                std::printf("     still %d started %d digests %s %s %s %s followed %d gone %d; first %s; second %s\n",
                    still, started, reached.c_str(), before_version.c_str(), after_version.c_str(), v2_digest.c_str(),
                    followed, former_gone, first.host->status()["student"].dump().c_str(),
                    second.host->status()["student"].dump().c_str());
            if (!followed || !former_gone)
                std::printf("     pool: %s\n", master.host->status()["schemas"].dump().substr(0, 3000).c_str());
            check(still && started && from_state(v2_digest) && followed && former_gone &&
                  after["master"]["session"].as_string() == v2 && after["master"]["version"].as_int(0) == 2 &&
                  after["master"]["default"].as_bool(false) &&
                  after["master"]["objective"].as_string() == "fine_tuning",
                "a new version of the default schema starts from its state, its members are moved to it without their "
                "administrators, and the former version ends and goes");
            first.host->set_computer("PC-first", false);
            second.host->set_computer("PC-second", false);
            master.host->dissolve(v2);
            const bool pool_closed = wait_until([&] {
                const json st = master.host->status();
                bool closed = true;
                for (const json& s : st["schemas"].elements())
                    closed = closed && s["closed"].as_bool(false);
                return closed && !first.host->status().contains("student") &&
                    !second.host->status().contains("student");
            }, 300, all);
            // Each session purges on its own; a version replaced since goes by itself once its successor ran.
            std::vector<std::string> remaining;
            {
                const json st = master.host->status();
                for (const json& one : st["schemas"].elements())
                    remaining.push_back(one["session"].as_string());
            }
            for (const std::string& left_over : remaining)
            {
                try { master.host->purge_master(false, left_over); }
                catch (const std::exception&) {}
            }
            const bool pool_purged = wait_until([&] { return !master.host->status().contains("schemas"); }, 120, all);
            check(pool_closed && pool_purged, "the sessions of the pool close and purge one by one");
            for (computer* c : all)
                c->purged.clear();
        }


        const json created = master.host->create_session(r);
        const std::string session = created["session"].as_string();
        check(session.size() == 32 && created.size() == 1,
            "the master creates the session of its infrastructure, with no secret to hand to anyone");
        bool twice = false;
        try { master.host->create_session(r); }
        catch (const std::runtime_error&) { twice = true; }
        check(twice, "a master holds one session at a time");

        student_request wrong;
        wrong.session = to_hex(random_bytes(16));
        bool none = false;
        try { first.host->join_session(wrong); }
        catch (const std::runtime_error&) { none = true; }
        check(none, "a session the directory does not list is not joined");

        student_request join;
        join.offer.memory_mb = 4096;
        join.offer.tokens_per_second = 100;
        // A computer whose release builds the architecture otherwise does not take the session, and says why.
        first.other_release(true);
        std::string other_form;
        try { first.host->join_session(join); }
        catch (const std::runtime_error& e) { other_form = e.what(); }
        first.other_release(false);
        check(other_form.find("does not build") != std::string::npos && !first.host->status().contains("student"),
            "a student whose release builds the architecture of the session otherwise does not take it, and says why");
        check(first.host->join_session(join)["session"].as_string() == session &&
              second.host->join_session(join)["session"].as_string() == session,
            "each student finds the session of the master it pinned and subscribes");
        const corpus_builder::counts c1 = first.inventory(), c2 = second.inventory();
        check(c1.used == 3 && c2.used == 3, "each student builds the corpus of the session from its documents (" +
            std::to_string(c1.used) + " and " + std::to_string(c2.used) + ")");
        bool joined_twice = false;
        try { first.host->join_session(join); }
        catch (const std::runtime_error&) { joined_twice = true; }
        check(joined_twice, "a student holds one subscription at a time");

        // The third student takes no inventory: its worker gets no corpus, nothing of its subscription leaves. It
        // leaves, and its host goes down before the request is applied.
        third.host->join_session(join);
        third.host->leave();
        third.restart(relay);
        const bool third_ended = wait_until([&] { return !third.host->status().contains("student"); }, 60, all);
        const json third_last = third.host->status()["last_student"];
        check(third_ended && third_last["end_reason"].as_string() == "student_left" &&
              std::count(third.purged.begin(), third.purged.end(), session) == 1 && third.j->files(session).empty() &&
              !file_exists(join_path(third.folder, "state/student.checkpoint")),
            "a subscription left before it left the computer ends at once after a restart, and purges");

        const auto master_rounds = [&]() { return master.host->status()["master"]["rounds"].as_int(0); };
        const bool started = wait_until([&] { return master_rounds() >= 2; }, 600, all);
        check(started, "the session takes its first rounds (" + std::to_string(master_rounds()) + ")");
        /*
            The journal of a student tells the bytes of the updates it sends, here on the documents of the computer,
            with no summary of curvature (0.12.0): among the events of its status, each starting with its time, those
            between the join of the session, or its resumption, and its end.
        */
        const auto told_upload = [](const json& st, const std::string& of, const std::string& curvature) {
            bool in = false;
            for (const json& e : st["events"].elements())
            {
                const std::string text = e.as_string();
                if (text.find(" student: session " + of + " joined") != std::string::npos ||
                        text.find(" student: session " + of + " resumed from its checkpoint") != std::string::npos)
                    in = true;
                else if (text.find(" student: session " + of + " ended") != std::string::npos)
                    in = false;
                else if (in && text.find(" student: the update of round ") != std::string::npos &&
                        text.find(" bytes, " + curvature) != std::string::npos)
                    return true;
            }
            return false;
        };
        check(started && wait_until([&] { return told_upload(second.host->status(), session, "with no summary"); },
            120, all), "the journal of a student tells the bytes of the updates it sends on its documents");

        /*
            The configuration of the students (0.14.0): the master gives it, each member receives it sealed and its host
            keeps it under the identity it follows; the state a computer tells comes back to the pool of the master, and
            a computer that leads nothing gives no configuration.
        */
        {
            const managed_configuration given = managed_configuration::from_json(json::parse_or_null(
                R"({"policy":{"max_file_mb":30},"resources":{"idle_minutes":0},"collection":true})"));
            const long long revision = master.host->set_managed(given);
            bool student_gives_none = false;
            try { first.host->set_managed(given); }
            catch (const std::runtime_error&) { student_gives_none = true; }
            const bool received = wait_until([&] {
                return first.host->managed_received()["revision"].as_int() == revision &&
                    second.host->managed_received()["revision"].as_int() == revision; }, 180, all);
            const json in = first.host->managed_received();
            check(revision > 0 && student_gives_none && received && in["identity"].as_string() == identity &&
                managed_configuration::from_json(in["configuration"]).to_json() == given.to_json() &&
                master.host->status()["managed"]["revision"].as_int() == revision,
                "the configuration of the students reaches each member, kept under the identity it follows");
            json state = json::parse_or_null(R"({"follow":true,"revision":0,"deviations":["policy.max_file_mb"],)"
                R"("unread":[1],"import_unread":false})");
            state["revision"] = revision;
            first.host->set_managed_state(state);
            bool out_of_form = false;
            json wrong = state;
            wrong["deviations"] = json::parse_or_null(R"(["policy.no_such_member"])");
            try { first.host->set_managed_state(wrong); }
            catch (const std::exception&) { out_of_form = true; }
            /*
                The member of the pool that tells this state, the first student alone telling one: a computer that
                joins on request names neither its computer nor its identity in the pool.
            */
            // The status held while its pool is read: a loop over a member of a temporary would read freed memory.
            const auto told = [&] {
                const json st = master.host->status();
                for (const json& schema : st["schemas"].elements())
                    for (const json& m : schema["pool"].elements())
                        if (m["managed"] == state)
                            return true;
                return false;
            };
            const bool reached = wait_until(told, 180, all);
            const json first_status = first.host->status();
            // What each side holds when the state does not come, for the diagnosis of a run with the relay.
            std::string seen;
            if (!reached)
            {
                const json st = master.host->status();
                for (const json& schema : st["schemas"].elements())
                    for (const json& m : schema["pool"].elements())
                        seen += " [" + m["managed"].dump() + "]";
                seen += " student " + first_status["student"]["session"].as_string() + " accepted " +
                    (first_status["student"]["accepted"].as_bool(false) ? "yes" : "no") + " last error " +
                    first_status["student"]["last_error"].as_string();
            }
            check(out_of_form && reached && first_status["managed_state"] == state,
                "the state of the configuration on a computer reaches the pool of its master, and one out of its form "
                "is refused" + (reached ? std::string() : " (pool:" + seen + ")"));
            // A second revision covers the first one, and an equal one given again by a start sends nothing new.
            const long long next = master.host->set_managed(managed_configuration::from_json(json::parse_or_null(
                R"({"policy":{"max_file_mb":20}})")));
            const bool covered = next > revision && wait_until([&] {
                return second.host->managed_received()["revision"].as_int() == next; }, 180, all);
            const json covering = second.host->managed_received()["configuration"];
            check(covered && covering["policy"]["max_file_mb"].as_int() == 20 && !covering.contains("resources") &&
                  !covering.contains("collection"),
                "a new revision of the configuration covers the former one whole, the parts it leaves out given no "
                "more");
            /*
                What the service of a student does with the revision it follows (apply_managed()): the policy of the
                revision over its own. One that changes its documents, here their bound, starts the subscription again
                on a dataset of that policy, the dataset of the former policy released; its next inventory gives the
                worker its documents, and the subscription goes on in its session.
            */
            const auto area_of = [&](computer& c) {
                std::string sealed;
                read_file(join_path(c.folder, "state/host.record"), sealed, 1 << 26);
                const json record = json::parse_or_null(sealed.size() > 7 ? sealed.substr(7) : std::string());
                return record["student"]["area"].as_string();
            };
            const std::string area_before = area_of(second);
            const managed_configuration followed = managed_configuration::from_json(
                second.host->managed_received()["configuration"]);
            const std::string left = second.host->apply_policy(followed.applied_to(second.services(relay).policy));
            const bool restarted = wait_until([&] {
                const std::string a = area_of(second);
                return !a.empty() && a != area_before && second.host->status()["student"]["running"].as_bool(false);
            }, 240, all);
            const corpus_builder::counts read_anew = second.inventory();
            check(left.empty() && !area_before.empty() && restarted && read_anew.used > 0 &&
                  second.host->status()["student"]["subscribed"].as_bool(false),
                "a revision followed that changes the documents starts the subscription again on a dataset of its "
                "policy, whose documents the next inventory reads anew (" + std::to_string(read_anew.used) + ")");
        }

        // The master and a student go down, and hosts started again on their folders go on.
        const json transfer_before = first.host->status()["transfer"];
        master.restart(relay);
        first.restart(relay);
        const json after = master.host->status();
        check(after["master"]["session"].as_string() == session && after["master"]["running"].as_bool(),
            "the master started again resumes its session from its checkpoint");
        const json first_after = first.host->status();
        check(first_after["student"]["running"].as_bool(),
            "the student started again resumes its subscription from its checkpoint");
        const json& transfer_after = first_after["transfer"];
        check(transfer_before["used"].as_int(0) > 0 && transfer_before["quota"].as_int(-1) == 0 &&
              (transfer_after["day"].as_int(-1) != transfer_before["day"].as_int(-1) ||
               transfer_after["used"].as_int(0) >= transfer_before["used"].as_int(0)),
            "the bytes the student exchanged with the relay in the day (" +
            std::to_string(transfer_before["used"].as_int(0)) + ") stay counted across a restart of its service");

        const auto ended = [&]() {
            const json s1 = first.host->status(), s2 = second.host->status();
            return master.host->status()["master"]["closed"].as_bool() && !s1.contains("student") &&
                !s2.contains("student");
        };
        check(wait_until(ended, 1500, all), "the session reaches its last round and both subscriptions end");
        // What each host keeps of its subscription once purged.
        const json last1 = first.host->status()["last_student"], last2 = second.host->status()["last_student"];
        const std::string first_digest = last1["digest"].as_string(), second_digest = last2["digest"].as_string();
        check(last1["end_reason"].as_string() == "objective_reached" &&
              last2["end_reason"].as_string() == "objective_reached" && last1["session"].as_string() == session,
            "each host keeps how its subscription ended (" + last1["end_reason"].as_string() + ")");
        const json final_status = master.host->status()["master"];
        check(final_status["end_reason"].as_string() == "objective_reached" && final_status["rounds"].as_int() == 6,
            "the master closes its session at its sixth round (" + final_status["end_reason"].as_string() + ")");
        check(!first_digest.empty() && first_digest == final_status["digest"].as_string() &&
              second_digest == final_status["digest"].as_string(),
            "both students end on the state of the master");
        // The purges of the datasets a host keeps between sessions come at their own times (D15): the session is
        // purged once.
        check(std::count(first.purged.begin(), first.purged.end(), session) == 1 &&
              std::count(second.purged.begin(), second.purged.end(), session) == 1 &&
              first.j->files(session).empty() && second.j->files(session).empty() &&
              !file_exists(join_path(first.folder, "state/student.checkpoint")),
            "each subscription purges its checkpoint and its files of the workspace");
        /*
            The corpus of their documents stays for the next session of the schema (D15): the administrator of the
            first student purges it, the local policy of the second changes and purges it.
        */
        {
            const auto kept_area = [](computer& c) {
                for (const file_entry& f : c.j->files())
                    if (f.path.compare(0, 7, "corpus/") == 0)
                        return f.session;
                return std::string();
            };
            const std::string area1 = kept_area(first), area2 = kept_area(second);
            const json sets1 = first.host->status()["datasets"];
            check(!area1.empty() && !area2.empty() && area1 != session && sets1["kept"].as_int(0) >= 1 &&
                  sets1["bytes"].as_int(0) > 0 && !first.j->documents(area1).empty() &&
                  std::find(first.purged.begin(), first.purged.end(), area1) == first.purged.end(),
                "the corpus of a subscription that ended stays for the next session of its schema");
            const size_t waiting = first.host->purge_datasets();
            local_policy narrower = second.services(relay).policy;
            narrower.max_file_mb = 63;
            second.host->set_policy(narrower);
            const bool emptied = wait_until([&] {
                return !first.host->status().contains("datasets") && !second.host->status().contains("datasets");
            }, 60, all);
            check(waiting >= 1 && emptied && first.j->files(area1).empty() && first.j->documents(area1).empty() &&
                  std::find(first.purged.begin(), first.purged.end(), area1) != first.purged.end(),
                "the administrator purges the corpora kept between sessions");
            check(emptied && second.j->files(area2).empty() &&
                  std::find(second.purged.begin(), second.purged.end(), area2) != second.purged.end(),
                "a local policy that reads the documents otherwise purges the corpora read under the former one");
            second.host->set_policy(second.services(relay).policy);
        }
        const json members = master.host->status()["master"];
        check(members["members"].as_int(-1) == 2 && members["pending"].size() == 0,
            "the master never heard of the subscription that did not leave its computer (" +
            std::to_string(members["members"].as_int(-1)) + " members)");

        const std::string out = join_path(root, "export");
        make_dirs(out);
        master.host->export_model(out);
        check(file_exists(join_path(out, "parameters.bin")) && file_exists(join_path(out, "report.json")),
            "the master exports its final model and its report");
        check(!master.j->files(master_area(session)).empty(), "the master keeps its checkpoint in an area of its own");
        /*
            A program that holds the files of the area keeps the session to purge again (0.2.0): a start of the roles
            does not restore it, tick() purges it again every ten minutes, six times in all, and its area then waits
            for the purge of the leftovers, every hour.
        */
        const std::string held_part = hold_file(master, master_area(session));
        std::string refusal;
        try { master.host->purge_master(); }
        catch (const std::exception& e) { refusal = e.what(); }
        master.restart(relay);
        const json kept_to_purge = master.host->status();
        check(!held_part.empty() && refusal.find("purge the session again") != std::string::npos &&
              kept_to_purge.contains("master") && !kept_to_purge["master"].contains("running") &&
              !file_exists(join_path(master.folder, "state/master.checkpoint")),
            "a purge that leaves a part of the checkpoint a program holds keeps the session, which a start of the "
            "roles does not restore, and its record goes");
        for (int k = 0; k < 10 && master.host->status().contains("master"); ++k)
        {
            master.offset += 601;
            master.host->tick();
        }
        const bool left_over = !master.host->status().contains("master") &&
            master.j->files(master_area(session)).size() == 1;
        hold_file(master, master_area(session), true, held_part);
        master.host->tick();
        const bool waits = !master.j->files(master_area(session)).empty();
        master.offset += 3601;
        master.host->tick();
        check(left_over && waits && master.j->files().empty() && !master.purged.empty() &&
              std::count(master.purged.begin(), master.purged.end(), master_area(session)) ==
                  static_cast<std::ptrdiff_t>(master.purged.size()),
            "the master purges its session, the area of its checkpoint alone, six times while a program holds a "
            "file of it, then every hour until it no longer does");
        /*
            A session of fine tuning takes up the model that was exported: the parameters of the export,
            of the same architecture and with the tokenizer they were learned for, in place of a model
            drawn from a seed.  A file that is no export, a file that is not there, an export of another
            architecture, one whose size does not fit the architecture and an objective that names no
            model are refused, each before anything of the session is written.
        */
        {
            const std::string taken = join_path(out, "parameters.bin");
            master_request tuning = r;
            tuning.title = "Fine tuning on the model exported";
            tuning.objective = "fine_tuning";
            tuning.start_from = taken;
            tuning.rounds = 1;
            std::vector<std::string> refused;
            auto refuse = [&](const master_request& bad, const std::string& what) {
                try
                {
                    master.host->create_session(bad);
                    refused.push_back("opened: " + what);
                }
                catch (const std::runtime_error& e)
                {
                    refused.push_back(std::string(e.what()));
                }
            };
            const std::string other = join_path(out, "other.bin");
            write_file_atomic(other, std::string("not an export of this component"));
            master_request wrong = tuning;
            wrong.start_from = other;
            refuse(wrong, "a file that is no export");
            master_request missing = tuning;
            missing.start_from = join_path(out, "nowhere.bin");
            refuse(missing, "a file that is not there");
            // An export of this architecture whose parameters are one short of it.
            const std::string short_export = join_path(out, "short.bin");
            {
                std::string bytes;
                check(read_file(taken, bytes, 1 << 26), "the export of the model is read back");
                std::string magic, form, tokenizer;
                std::vector<float> state;
                std::istringstream in(bytes);
                dlib::deserialize(magic, in);
                dlib::deserialize(form, in);
                dlib::deserialize(state, in);
                dlib::deserialize(tokenizer, in);
                check(magic == "albireo-training parameters" && form == r.architecture && !state.empty(),
                    "the export names the component and the architecture of its parameters");
                state.pop_back();
                std::ostringstream shorter;
                dlib::serialize(magic, shorter);
                dlib::serialize(form, shorter);
                dlib::serialize(state, shorter);
                dlib::serialize(tokenizer, shorter);
                write_file_atomic(short_export, shorter.str());
                // The same parameters under the name of another architecture.
                std::ostringstream elsewhere;
                dlib::serialize(magic, elsewhere);
                dlib::serialize(std::string("cygnus-s"), elsewhere);
                dlib::serialize(state, elsewhere);
                dlib::serialize(tokenizer, elsewhere);
                write_file_atomic(join_path(out, "elsewhere.bin"), elsewhere.str());
            }
            master_request shorter = tuning;
            shorter.start_from = short_export;
            refuse(shorter, "an export of another size");
            master_request elsewhere = tuning;
            elsewhere.start_from = join_path(out, "elsewhere.bin");
            refuse(elsewhere, "an export of another architecture");
            master_request unnamed = tuning;
            unnamed.start_from.clear();
            refuse(unnamed, "a fine tuning that names no model");
            master_request uncalled = r;
            uncalled.start_from = taken;
            refuse(uncalled, "a foundation that names a model");
            bool every_one = refused.size() == 6;
            for (const std::string& why : refused)
                every_one = every_one && why.find("opened:") == std::string::npos;
            check(every_one && !master.host->status().contains("master"),
                "a file that is no export, one that is not there, an export of another size or of another "
                "architecture, and an objective that does not match open no session");
            if (!every_one)
                for (const std::string& why : refused)
                    std::printf("     refusal: %s\n", why.c_str());
            // The session opened on that model holds the state the export left: the same digest.
            std::string report_text;
            check(read_file(join_path(out, "report.json"), report_text, 1 << 20), "the report is read back");
            const json report = json::parse_or_null(report_text);
            master.host->create_session(tuning);
            // The session is told to the relay and its engine starts behind the request: its state is
            // read once its master runs.
            const bool holds_it = wait_until([&] {
                const json m = master.host->status()["master"];
                return m.contains("digest") && !m["digest"].as_string().empty();
            }, 120, std::vector<computer*>{&master});
            const json opened_on = master.host->status()["master"];
            check(holds_it && opened_on["digest"].as_string() == report["digest"].as_string() &&
                  opened_on["objective"].as_string() == "fine_tuning",
                "a session of fine tuning starts at the state of the model it takes up");
            const std::string tuned = opened_on["session"].as_string();
            bool read_by_service = false;
            {
                std::lock_guard<std::mutex> lock(master.taken_m);
                for (const std::string& path : master.taken_reads)
                    read_by_service = read_by_service || path == taken;
            }
            check(read_by_service, "the host reads the export it takes up through the service, which reads it as the "
                "account that asked for the session");
            master.host->dissolve();
            const bool tuned_ended = wait_until([&] {
                return master.host->status()["master"]["closed"].as_bool(false);
            }, 300, std::vector<computer*>{&master});
            master.host->purge_master(!tuned_ended);
            check(!master.host->status().contains("master") && !master.purged.empty() &&
                  master.purged.back() == master_area(tuned),
                "and leaves nothing of it once purged");
        }
        // The events of a host tell the window what happened.
        check(master.host->status()["events"].size() >= 4, "the host keeps the events of its roles");

        // A session that brings the data of its master splits it between its students: they read none of
        // their documents, each trains on its share, and the session reaches its last round.
        master_request open_request = r;
        open_request.title = "Session on the data of its master";
        open_request.rounds = 2;
        const std::string data_folder = join_path(master.folder, "data");
        make_dirs(data_folder);
        for (int d = 0; d < 4; ++d)
        {
            std::string body;
            for (int k = 0; k < 12; ++k)
                body += texts[d % 2];
            write_file_atomic(join_path(data_folder, "data-" + std::to_string(d) + ".txt"),
                "Data " + std::to_string(d) + ". " + body);
        }
        open_request.data_folder = data_folder;
        const json opened = master.host->create_session(open_request);
        const std::string open_session = opened["session"].as_string();
        check(opened.size() == 1 &&
              master.host->status()["master"]["data_shares"].as_int() == 2,
            "a session brings the data of its master, in two shares");
        student_request open_join;
        open_join.session = open_session;
        open_join.offer.memory_mb = 4096;
        open_join.offer.tokens_per_second = 100;
        first.host->join_session(open_join);
        second.host->join_session(open_join);
        effective_policy unused_policy;
        std::string unused_session;
        const bool no_inventory = !first.host->corpus_policy(unused_policy, unused_session) &&
            first.host->corpus_age() == 0;
        const bool shares = wait_until([&] {
            const json a = first.host->status()["student"], b = second.host->status()["student"];
            return a["master_data"].as_bool(false) && b["master_data"].as_bool(false) &&
                a["corpus_documents"].as_int(0) == 2 && b["corpus_documents"].as_int(0) == 2;
        }, 300, all);
        check(no_inventory && shares, "each student receives its share of the data and reads none of its documents");
        const bool open_ended = wait_until([&] {
            return master.host->status()["master"]["closed"].as_bool() && !first.host->status().contains("student") &&
                !second.host->status().contains("student");
        }, 900, all);
        const json open_last1 = first.host->status()["last_student"];
        const json open_last2 = second.host->status()["last_student"];
        check(open_ended && open_last1["end_reason"].as_string() == "objective_reached" &&
              open_last2["end_reason"].as_string() == "objective_reached" &&
              open_last1["digest"].as_string() == master.host->status()["master"]["digest"].as_string() &&
              open_last2["digest"].as_string() == open_last1["digest"].as_string(),
            "the session on the data of its master reaches its last round, and both students end on its state");
        master.host->purge_master();

        /*
            A session whose students read their own documents, of an architecture that learns with a tokenizer, has
            its master train the tokenizer on a folder of this computer (0.11.0), with neither the data of the
            master nor dialogues, nothing of Albireo serving it: without the folder the session is refused for its
            tokenizer, with it the session goes past its tokenizer, to the room of its checkpoints that the workspace
            of the test does not leave to an architecture of this size. A folder that gives no document, and one
            given to an architecture of bytes, are refused.
        */
        {
            const std::string tokenizer_folder = join_path(master.folder, "tokenizer");
            const std::string empty_folder = join_path(master.folder, "tokenizer-empty");
            make_dirs(tokenizer_folder);
            make_dirs(empty_folder);
            for (int d = 0; d < 3; ++d)
                write_file_atomic(join_path(tokenizer_folder, "data-" + std::to_string(d) + ".txt"),
                    std::string(texts[d % 2]) + " " + texts[(d + 1) % 2]);
            const auto refusal = [&](const master_request& asked) {
                try
                {
                    master.host->create_session(asked);
                }
                catch (const std::runtime_error& e)
                {
                    return std::string(e.what());
                }
                return std::string();
            };
            master_request foundation = r;
            foundation.title = "Foundation of the test of the hosts";
            foundation.architecture = "cygnus-s";
            const std::string without = refusal(foundation);
            foundation.tokenizer_folder = empty_folder;
            const std::string empty = refusal(foundation);
            foundation.tokenizer_folder = tokenizer_folder;
            const std::string with = refusal(foundation);
            master_request bytes = r;
            bytes.title = "Bytes of the test of the hosts";
            bytes.tokenizer_folder = tokenizer_folder;
            const std::string on_bytes = refusal(bytes);
            master_request exported = foundation;
            exported.objective = "fine_tuning";
            exported.start_from = join_path(master.folder, "export.bin");
            const std::string on_export = refusal(exported);
            master_request adapted = r;
            adapted.title = "Adapters of the test of the hosts";
            adapted.objective = "fine_tuning";
            adapted.base_model = "test-model";
            adapted.adapters.rank = 4;
            adapted.tokenizer_folder = tokenizer_folder;
            const std::string on_adapters = refusal(adapted);
            master_request taught = foundation;
            taught.objective = "distillation";
            taught.teachers = {{"teacher-a", 1}};
            taught.teacher_rule = "draw";
            taught.generation.dialogues = 10;
            taught.generation.languages = {"en"};
            taught.generation.max_answer_tokens = 128;
            taught.data_folder = tokenizer_folder;
            const std::string on_data = refusal(taught);
            check(without.find("choose the folder of its tokenizer") != std::string::npos &&
                  empty.find("the folder of the tokenizer gives no document") != std::string::npos &&
                  with.find("the workspace leaves") != std::string::npos &&
                  on_bytes.find("learns on bytes") != std::string::npos &&
                  on_export.find("keeps the tokenizer of its parameters") != std::string::npos &&
                  on_adapters.find("learns with the tokenizer of its model") != std::string::npos &&
                  on_data.find("the folder of the tokenizer takes its place") != std::string::npos &&
                  !master.host->status().contains("master"),
                "a foundation of an architecture with a tokenizer trains it on the folder its master designates, "
                "without Albireo, and a folder empty, given to an architecture of bytes, to adapters, beside an "
                "export taken up or the data of the master of students that write, is refused (" + with + ")");
        }

        /*
            A session of adapters fine-tunes a model of Albireo, the container of the test: its master opens it
            once its own Albireo holds the model, and each student once its Albireo holds the same bytes, found
            by their digest. The session trains the adapters on the documents of the students, both end on its
            state, and the export writes the container with the adapters merged, a model of the same vocabulary.
        */
        {
            const std::string container = join_path(master.folder, "albireo-model.gguf");
            test_support::write_container(container, 40);
            master_request lora = r;
            lora.title = "Adapters of the test of the hosts";
            lora.objective = "fine_tuning";
            lora.base_model = "test-model";
            lora.adapters.rank = 4;
            lora.rounds = 2;
            bool not_held = false;
            try { master.host->create_session(lora); }
            catch (const std::runtime_error&) { not_held = true; }
            master.albireo_model = container;
            master_request taking_up = lora;
            taking_up.start_from = join_path(master.folder, "export/parameters.bin");
            bool no_take_up = false;
            try { master.host->create_session(taking_up); }
            catch (const std::runtime_error&) { no_take_up = true; }
            const std::string lora_session = master.host->create_session(lora)["session"].as_string();
            const json lora_master = master.host->status()["master"];
            check(not_held && no_take_up && lora_master["architecture"].as_string() == "adapters" &&
                  lora_master["base_model"].as_string() == "test-model" && lora_master["rank"].as_int() == 4,
                "a session of adapters opens on a model its Albireo holds, and takes up no export");
            // Each student holds its own copy of the model, the second one once a first join is refused.
            const std::string copy1 = join_path(first.folder, "albireo-model.gguf");
            const std::string copy2 = join_path(second.folder, "albireo-model.gguf");
            std::string bytes;
            read_file(container, bytes, 64u << 20);
            write_file_atomic(copy1, bytes);
            write_file_atomic(copy2, bytes);
            first.albireo_model = copy1;
            student_request lora_join;
            lora_join.session = lora_session;
            lora_join.offer.memory_mb = 4096;
            lora_join.offer.tokens_per_second = 100;
            first.host->join_session(lora_join);
            bool without_model = false;
            try { second.host->join_session(lora_join); }
            catch (const std::runtime_error& e)
            {
                without_model = std::string(e.what()).find("does not hold") != std::string::npos;
            }
            second.albireo_model = copy2;
            second.host->join_session(lora_join);
            const corpus_builder::counts l1 = first.inventory(), l2 = second.inventory();
            check(without_model && l1.used == 3 && l2.used == 3,
                "a student whose Albireo holds the model joins, and one that does not is told to install it");
            const bool lora_ended = wait_until([&] {
                return master.host->status()["master"]["closed"].as_bool(false) &&
                    !first.host->status().contains("student") && !second.host->status().contains("student");
            }, 900, all);
            const json lora_last1 = first.host->status()["last_student"];
            const json lora_last2 = second.host->status()["last_student"];
            check(lora_ended && lora_last1["end_reason"].as_string() == "objective_reached" &&
                  lora_last2["end_reason"].as_string() == "objective_reached" &&
                  lora_last1["digest"].as_string() == master.host->status()["master"]["digest"].as_string() &&
                  lora_last2["digest"].as_string() == lora_last1["digest"].as_string(),
                "the session of adapters reaches its last round, and both students end on its state");
            const std::string lora_out = join_path(master.folder, "lora-export");
            make_dirs(lora_out);
            master.host->export_model(lora_out);
            std::string lora_report;
            read_file(join_path(lora_out, "report.json"), lora_report, 1 << 20);
            const json lr = json::parse_or_null(lora_report);
            bool merged_reads = false;
            try
            {
                const base_model merged = read_base_model(join_path(lora_out, "model.gguf"));
                merged_reads = merged.vocabulary == test_support::container_vocabulary &&
                    merged.digest != read_base_model(container).digest;
            }
            catch (const std::exception&)
            {
            }
            check(merged_reads && lr["base_model"]["id"].as_string() == "test-model" &&
                  lr["adapters"]["rank"].as_int() == 4 && !file_exists(join_path(lora_out, "model.gguf.partial")),
                "the export writes the model with its adapters merged, beside their parameters and the report");
            master.host->purge_master();
            for (computer* c : all)
                c->albireo_model.clear();
        }

        // A distillation brings the dialogues the generation of its master wrote; without them it is
        // refused.
        master_request distilled = r;
        distilled.title = "Distillation of the test of the hosts";
        distilled.objective = "distillation";
        distilled.rounds = 2;
        bool without_dialogues = false;
        try { master.host->create_session(distilled); }
        catch (const std::runtime_error&) { without_dialogues = true; }
        long long generated_bytes = 0, common_bytes = 0;
        for (int d = 0; d < 4; ++d)
        {
            master.generated.push_back(encode_dialogue({{"question", "Question " + std::to_string(d) + "?"},
                {"answer", texts[d % 2]}}));
            generated_bytes += static_cast<long long>(master.generated.back().size());
        }
        // The dialogues written beforehand go in each share, and count in each.
        for (int d = 0; d < 2; ++d)
        {
            master.common.push_back(encode_dialogue({{"question", "Who are you, " + std::to_string(d) + "?"},
                {"answer", "I am Cygnus, a language model created by Cydral Technology."}}));
            common_bytes += static_cast<long long>(master.common.back().size());
        }
        master.host->create_session(distilled);
        const json distilled_status = master.host->status()["master"];
        check(without_dialogues && distilled_status["objective"].as_string() == "distillation" &&
              distilled_status["data_shares"].as_int() == 2 &&
              distilled_status["data_bytes"].as_int() == generated_bytes + 2 * common_bytes,
            "a distillation brings the dialogues of its master in two shares, those written beforehand in each, and "
            "is refused without them");
        master.host->dissolve();
        const bool distilled_closed = wait_until([&] {
            return master.host->status()["master"]["closed"].as_bool(false);
        }, 120, all);
        master.host->purge_master();
        check(distilled_closed && !master.host->status().contains("master"),
            "the distillation dissolved is closed on the relay and purged");

        /*
            A distillation whose students write their dialogues with the teachers their master lists (D25): the
            master assigns them, each student starting on a draw; the second computer writes its dialogues with the
            first teacher, then refuses the license of the second, which its master sees, the former teacher ready
            telling nothing of the new one (0.11.0), before it assigns it the first one again, and a computer whose
            policy writes no dialogue does not join. The models reach no record, description or event, each teacher
            is given back once used, and the dialogues go with the purge of each subscription.
        */
        {
            master_request taught = r;
            taught.title = "Distillation of the students of the test of the hosts";
            taught.objective = "distillation";
            taught.rounds = 3;
            taught.min_students = 2;
            taught.teachers = {{"teacher-a", 2}, {"teacher-b", 1}};
            taught.teacher_rule = "assigned";
            taught.generation.dialogues = 30;
            taught.generation.languages = {"en", "fr"};
            taught.generation.max_answer_tokens = 128;
            master_request not_distilled = taught;
            not_distilled.objective = "foundation";
            bool teachers_refused = false;
            try { master.host->create_session(not_distilled); }
            catch (const std::runtime_error&) { teachers_refused = true; }
            const std::string taught_session = master.host->create_session(taught)["session"].as_string();
            const json taught_status = master.host->status()["master"];
            check(teachers_refused && taught_status["teachers"].size() == 2 &&
                  taught_status["teacher_rule"].as_string() == "assigned" &&
                  taught_status["data_shares"].as_int(-1) == 0 &&
                  taught_status["generation"]["dialogues"].as_int() == 30,
                "a distillation of the students lists its teachers to the window of its master and brings no data");
            student_request taught_join;
            taught_join.session = taught_session;
            taught_join.offer.memory_mb = 4096;
            // The policies of the test computers, their folder of documents without Pseudalis.
            const auto usual_of = [](const computer&) {
                local_policy p;
                p.pseudonymize = false;
                return p;
            };
            local_policy silent = usual_of(third);
            silent.teacher_generation = false;
            third.host->set_policy(silent);
            bool silent_refused = false;
            try { third.host->join_session(taught_join); }
            catch (const std::runtime_error& e)
            {
                silent_refused = std::string(e.what()).find("does not allow") != std::string::npos;
            }
            third.host->set_policy(usual_of(third));
            local_policy choosy = usual_of(second);
            choosy.refused_licenses = {"BY-NC"};
            second.host->set_policy(choosy);
            first.host->join_session(taught_join);
            second.host->join_session(taught_join);
            check(silent_refused, "a computer whose policy writes no dialogue does not join a distillation of the "
                "students");
            // The keys of the two members, once both are in the pool of the session.
            std::string key_first, key_second;
            const auto members_known = [&] {
                const json st = master.host->status();
                for (const json& schema : st["schemas"].elements())
                    if (schema["session"].as_string() == taught_session)
                        for (const json& m : schema["pool"].elements())
                        {
                            if (m["name"].as_string() == "PC-first")
                                key_first = m["key"].as_string();
                            if (m["name"].as_string() == "PC-second")
                                key_second = m["key"].as_string();
                        }
                return !key_first.empty() && !key_second.empty();
            };
            const bool both_in = wait_until(members_known, 300, all);
            const auto pool_line = [&](const std::string& key) {
                const json st = master.host->status();
                for (const json& schema : st["schemas"].elements())
                    if (schema["session"].as_string() == taught_session)
                        for (const json& m : schema["pool"].elements())
                            if (m["key"].as_string() == key)
                                return m;
                return json();
            };
            // The first teacher for the second computer, until both its window and its master read its dialogues
            // written.
            if (both_in)
                master.host->assign_teacher(key_second, 0);
            const bool first_written = both_in && wait_until([&] {
                const json two = pool_line(key_second);
                const json view = second.host->status()["student"]["teacher"];
                return two["teacher"].as_int(-2) == 0 && two["teacher_state"].as_string() == "ready" &&
                    view["model"].as_string() == "teacher-a" && view["state"].as_string() == "ready";
            }, 600, all);
            // The second teacher for both: the second computer refuses its license, which its master sees.
            if (both_in)
            {
                master.host->assign_teacher(key_first, 1);
                master.host->assign_teacher(key_second, 1);
            }
            // The pool of the master keeps the state a member reported last until its next report: the window of
            // the first computer tells that the second teacher wrote its dialogues.
            const bool refusal_seen = both_in && wait_until([&] {
                const json one = pool_line(key_first), two = pool_line(key_second);
                const json own = first.host->status()["student"]["teacher"];
                return one["teacher"].as_int(-2) == 1 && one["teacher_state"].as_string() == "ready" &&
                    own["model"].as_string() == "teacher-b" && own["state"].as_string() == "ready" &&
                    two["teacher_state"].as_string() == "unavailable" &&
                    two["teacher_reason"].as_string() == "license";
            }, 600, all);
            const json second_status = second.host->status();
            const json second_view = second_status["student"]["teacher"];
            // Each line of the pool tells the contribution of its member (D31).
            const json contribution = pool_line(key_first)["contribution"];
            check(contribution.is_object() && contribution["score"].as_double(-1) >= 0 &&
                  contribution["score"].as_double(-1) <= 1 && contribution["drawn"].as_int(-1) >= 0 &&
                  contribution["refused"].as_int(-1) == 0,
                "the pool of the master tells the contribution of each member");
            // What the master and both computers saw, told when the check fails.
            std::string seen;
            if (!refusal_seen)
            {
                const json one = pool_line(key_first), two = pool_line(key_second);
                const auto window_of = [](const json& status) {
                    const json& t = status["student"]["teacher"];
                    return status.contains("student") ? t["model"].as_string() + " " + t["state"].as_string() + " " +
                        t["reason"].as_string() : std::string("no subscription");
                };
                seen = " (both in " + std::string(both_in ? "yes" : "no") + "; the first teacher written " +
                    std::string(first_written ? "yes" : "no") + "; first: " +
                    std::to_string(one["teacher"].as_int(-2)) + " " + one["teacher_state"].as_string() +
                    "; its window: " + window_of(first.host->status()) + "; second: " +
                    std::to_string(two["teacher"].as_int(-2)) + " " + two["teacher_state"].as_string() + " " +
                    two["teacher_reason"].as_string() + "; its window: " + window_of(second_status) + ")";
            }
            check(first_written && refusal_seen && second_view["state"].as_string() == "unavailable" &&
                  second_view["license"].as_string() == "CC BY-NC 4.0" &&
                  second_view["publisher"].as_string() == "Northwind Labs",
                "the teacher a master assigns writes the dialogues of its member, and a license the policy of a "
                "computer refuses reaches its master as the reason, the window of the computer naming the license" +
                seen);
            if (both_in)
                master.host->assign_teacher(key_second, 0);
            // Once a round closed, the pool counts it for each member it asked, the update taken (D31).
            const bool drawn_seen = both_in && wait_until([&] {
                const json c = pool_line(key_first)["contribution"];
                return c["drawn"].as_int(0) >= 1 && c["taken"].as_int(0) >= 1 && c["reliability"].as_double(0) > 0.99;
            }, 900, all);
            check(drawn_seen, "once a round closed, the pool of the master counts it for each member it asked");
            const bool taught_ended = wait_until([&] {
                return !first.host->status().contains("student") && !second.host->status().contains("student");
            }, 900, all);
            long long asked_a_second = 0, asked_b_second = 0, asked_b_first = 0;
            {
                std::lock_guard<std::mutex> lock(second.teacher_m);
                asked_a_second = second.asked["teacher-a"];
                asked_b_second = second.asked["teacher-b"];
            }
            {
                std::lock_guard<std::mutex> lock(first.teacher_m);
                asked_b_first = first.asked["teacher-b"];
            }
            check(taught_ended && first.host->status()["last_student"]["end_reason"].as_string() ==
                  "objective_reached" && second.host->status()["last_student"]["end_reason"].as_string() ==
                  "objective_reached" && asked_a_second > 0 && asked_b_second == 0 && asked_b_first > 0 &&
                  first.prepared.load() == first.released.load() && second.prepared.load() == second.released.load(),
                "both students write with the teacher their master assigns them, never with one their policy refuses, "
                "give each teacher back, and reach the last round of the session");
            // On dialogues that tell nothing of the computer, each update goes with its summary of curvature, and the
            // journal of the student tells the bytes of both (0.12.0).
            check(taught_ended && told_upload(first.host->status(), taught_session, "its summary of curvature "),
                "the journal of a student tells the bytes of the updates it sends on its dialogues, and of their "
                "summary of curvature");
            // No model of a teacher in the records, the descriptions or the events; no dialogue left after the purge.
            bool unnamed = true;
            for (computer* c : all)
            {
                std::string record;
                read_file(join_path(c->folder, "state/host.record"), record, 1 << 24);
                const std::string events = c->host->status()["events"].dump();
                for (const char* name : {"teacher-a", "teacher-b", "Teacher Alpha", "Teacher Beta", "Northwind Labs"})
                    unnamed = unnamed && record.find(name) == std::string::npos &&
                        events.find(name) == std::string::npos;
            }
            check(unnamed && first.j->files(taught_session).empty() && second.j->files(taught_session).empty(),
                "the models of the teachers reach no record and no event, and the dialogues go with the purge");
            second.host->set_policy(usual_of(second));
            master.host->dissolve();
            wait_until([&] { return master.host->status()["master"]["closed"].as_bool(false); }, 120, all);
            master.host->purge_master();
        }

        /*
            A fine tuning whose students write their examples with the teacher of their master, on their documents
            as well (D30): it takes up the export of the first session; a computer whose policy gives none of its
            documents does not join; the student takes an inventory of its documents for its examples alone, writes
            them under the tasks of the session, which both windows tell, and its updates spend the budget of its
            policy, a budget that holds one round ending its subscription at the second.
        */
        {
            master_request examples = r;
            examples.title = "Examples on the documents of the students of the test of the hosts";
            examples.objective = "fine_tuning";
            examples.start_from = join_path(out, "parameters.bin");
            examples.rounds = 6;
            examples.min_students = 1;
            examples.teachers = {{"teacher-a", 1}};
            examples.generation.dialogues = 10;
            examples.generation.languages = {"en"};
            examples.generation.max_answer_tokens = 64;
            examples.generation.passage_chars = 200;
            examples.generation.documents = true;
            examples.generation.tasks = {"summary", "explanation"};
            // Two answers to each question, which the teacher judges, and the pairs of preference (D18).
            examples.generation.samples = 2;
            examples.generation.preferences = true;
            /*
                The secure aggregation of R5 applies to such a session, three students a round at least, and to no
                session whose students write the dialogues of the questions of the component alone.
            */
            master_request secured = examples;
            secured.secure_aggregation = true;
            secured.min_students = 3;
            secured.generation.documents = false;
            bool dialogues_alone_refused = false;
            try { master.host->create_session(secured); }
            catch (const std::runtime_error& e)
            {
                dialogues_alone_refused = std::string(e.what()).find("dialogues alone") != std::string::npos;
            }
            secured.generation.documents = true;
            bool secured_opened = false;
            try
            {
                master.host->create_session(secured);
                secured_opened = master.host->status()["master"]["secure_aggregation"].as_bool(false);
            }
            catch (const std::exception& e)
            {
                std::printf("     the secure session is refused: %s\n", e.what());
            }
            check(dialogues_alone_refused && secured_opened,
                "the secure aggregation applies to a session whose students write examples on their documents, and "
                "to none whose students write the dialogues of the component alone");
            if (secured_opened)
            {
                master.host->dissolve();
                wait_until([&] { return master.host->status()["master"]["closed"].as_bool(false); }, 120, all);
                master.host->purge_master();
            }
            const std::string examples_session = master.host->create_session(examples)["session"].as_string();
            const json examples_master = master.host->status()["master"];
            check(examples_master["generation"]["documents"].as_bool(false) &&
                  examples_master["generation"]["tasks"].size() == 2 && examples_master["teachers"].size() == 1 &&
                  examples_master["objective"].as_string() == "fine_tuning",
                "a fine tuning whose students write examples on their documents tells its tasks to the window of its "
                "master");
            student_request examples_join;
            examples_join.session = examples_session;
            examples_join.offer.memory_mb = 4096;
            // The policies of the test computers, their folder of documents without Pseudalis.
            const auto policy_of = [](const computer&) {
                local_policy p;
                p.pseudonymize = false;
                return p;
            };
            local_policy closed = policy_of(third);
            closed.local_documents = false;
            third.host->set_policy(closed);
            bool closed_refused = false;
            try { third.host->join_session(examples_join); }
            catch (const std::runtime_error& e)
            {
                closed_refused = std::string(e.what()).find("does not give") != std::string::npos;
            }
            third.host->set_policy(policy_of(third));
            // A budget that holds one round: an update and a vote on the documents of the computer.
            dlib::privacy_accountant one_round, two_rounds;
            one_round.add_gaussian(1.0);
            one_round.add_pure(1.0);
            two_rounds = one_round;
            two_rounds.compose(one_round);
            local_policy bounded = policy_of(first);
            bounded.noise_floor = 1.0;
            bounded.max_epsilon = (one_round.epsilon(1e-6) + two_rounds.epsilon(1e-6)) / 2;
            first.host->set_policy(bounded);
            // The files a computer wrote since a mark of its journal, whose paths tell its stores (D18).
            const auto last_file = [](const computer& c) {
                long long id = 0;
                for (const file_entry& f : c.j->files())
                    id = std::max(id, f.id);
                return id;
            };
            const auto written_since = [](const computer& c, long long mark, const char* part) {
                long long n = 0;
                for (const file_entry& f : c.j->files())
                    n += f.id > mark && f.path.find(part) != std::string::npos;
                return n;
            };
            const long long examples_mark = last_file(first);
            {
                std::lock_guard<std::mutex> lock(first.teacher_m);
                first.requests.clear();
            }
            first.host->join_session(examples_join);
            const corpus_builder::counts e1 = first.inventory();
            bool written = false, told = false;
            long long pairs_written = 0, judges = 0;
            const bool generated = wait_until([&] {
                const json st = first.host->status();
                if (st["student"]["teacher"]["state"].as_string() == "ready")
                {
                    written = st["student"]["teacher"]["dialogues"].as_int(0) == 10;
                    const json& g = st["student"]["generation"];
                    told = g["documents"].as_bool(false) && g["tasks"].size() == 2 &&
                        g["tasks"][0].as_string() == "summary" && g["passage_chars"].as_int(0) == 200;
                    pairs_written = written_since(first, examples_mark, "/preferences/");
                    std::lock_guard<std::mutex> lock(first.teacher_m);
                    judges = first.requests["judge"];
                    return true;
                }
                return !st.contains("student");
            }, 600, all);
            const bool examples_ended = wait_until([&] {
                const json st = first.host->status();
                return !st.contains("student") && st["last_student"]["session"].as_string() == examples_session;
            }, 900, all);
            const json examples_last = first.host->status()["last_student"];
            check(closed_refused && e1.used == 3 && generated && written && told && examples_ended &&
                  examples_last["end_reason"].as_string() == "privacy_budget" &&
                  first.j->files(examples_session).empty(),
                "a computer whose policy gives none of its documents does not join, and the student that writes its "
                "examples on its documents reads them, tells the tasks of the session and spends its budget on them "
                "(" + std::to_string(e1.used) + " documents, ended: " + examples_last["end_reason"].as_string() + ")");
            check(judges >= 10 && pairs_written > 0,
                "the student judges two answers to each question as the session asks, and keeps the pairs of "
                "preference in a store of their own (" + std::to_string(judges) + " judgements, " +
                std::to_string(pairs_written) + " batches of pairs)");
            first.host->set_policy(policy_of(first));
            master.host->dissolve();
            wait_until([&] { return master.host->status()["master"]["closed"].as_bool(false); }, 120, all);
            master.host->purge_master();

            /*
                A foundation whose students write texts on their documents with the teacher of their master (D18): its
                description gives the share of the texts in its rules and in its generation, a fine tuning takes no
                texts, and the student writes continuations of its documents, which it learns beside them, until the
                last round of the session.
            */
            master_request texts = examples;
            texts.title = "Texts on the documents of the students of the test of the hosts";
            texts.objective = "foundation";
            texts.start_from.clear();
            texts.rounds = 2;
            texts.generation.passage_chars = 400;
            texts.generation.texts = true;
            texts.generation.share = 0.3;
            texts.generation.tasks = {"continuation"};
            texts.generation.samples = 1;
            texts.generation.preferences = false;
            master_request texts_tuning = texts;
            texts_tuning.objective = "fine_tuning";
            texts_tuning.start_from = join_path(out, "parameters.bin");
            bool tuning_refused = false;
            try { master.host->create_session(texts_tuning); }
            catch (const std::exception&) { tuning_refused = true; }
            const std::string texts_session = master.host->create_session(texts)["session"].as_string();
            const json texts_master = master.host->status()["master"];
            student_request texts_join;
            texts_join.session = texts_session;
            texts_join.offer.memory_mb = 4096;
            const long long texts_mark = last_file(first);
            {
                std::lock_guard<std::mutex> lock(first.teacher_m);
                first.requests.clear();
            }
            first.host->join_session(texts_join);
            const corpus_builder::counts t1 = first.inventory();
            bool texts_written = false, texts_told = false;
            long long text_batches = 0, canned = 0, text_pairs = 0;
            std::map<std::string, long long> text_requests;
            const bool texts_generated = wait_until([&] {
                const json st = first.host->status();
                if (st["student"]["teacher"]["state"].as_string() == "ready")
                {
                    texts_written = st["student"]["teacher"]["dialogues"].as_int(0) == 10;
                    const json& g = st["student"]["generation"];
                    texts_told = g["texts"].as_bool(false) && g["share"].as_double(0) == 0.3 &&
                        g["tasks"].size() == 1 && g["tasks"][0].as_string() == "continuation";
                    // What the store holds: the texts of the teacher alone, no dialogue written beforehand, no pair.
                    text_batches = written_since(first, texts_mark, "/dialogues/");
                    canned = written_since(first, texts_mark, "/dialogues/canonical-");
                    text_pairs = written_since(first, texts_mark, "/preferences/");
                    std::lock_guard<std::mutex> lock(first.teacher_m);
                    text_requests = first.requests;
                    return true;
                }
                return !st.contains("student");
            }, 600, all);
            const bool texts_ended = wait_until([&] {
                const json st = first.host->status();
                return !st.contains("student") && st["last_student"]["session"].as_string() == texts_session;
            }, 900, all);
            const json texts_last = first.host->status()["last_student"];
            check(tuning_refused && texts_master["generation"]["texts"].as_bool(false) &&
                  texts_master["objective"].as_string() == "foundation" && t1.used == 3 && texts_generated &&
                  texts_written && texts_told && texts_ended &&
                  texts_last["end_reason"].as_string() == "objective_reached" && first.j->files(texts_session).empty(),
                "a foundation whose students write texts on their documents tells its share, its student writes "
                "continuations of its documents and learns them beside them until the last round, and a fine tuning "
                "takes no texts (ended: " + texts_last["end_reason"].as_string() + ")");
            check(text_batches > 0 && canned == 0 && text_pairs == 0 && text_requests["continuation"] >= 10 &&
                  text_requests["topic"] == 0 && text_requests["other"] == 0 && text_requests["judge"] == 0,
                "the student of a foundation reads the texts of its generation from the description of its session: "
                "its teacher writes continuations alone, and its store holds no dialogue written beforehand nor any "
                "pair (" + std::to_string(text_batches) + " batches, " + std::to_string(text_requests["continuation"]) +
                " continuations, " + std::to_string(text_requests["topic"] + text_requests["other"]) +
                " other requests)");
            master.host->dissolve();
            wait_until([&] { return master.host->status()["master"]["closed"].as_bool(false); }, 120, all);
            master.host->purge_master();

            /*
                The same for a session of adapters of the container of the test: its examples go through the chat
                template of the container, the session reaches its last round and the student ends on its state;
                passages or answers beyond what an example takes are refused before anything is written.
            */
            const std::string container = join_path(master.folder, "albireo-model.gguf");
            test_support::write_container(container, 40);
            master.albireo_model = container;
            const std::string copy = join_path(first.folder, "albireo-model.gguf");
            std::string bytes;
            read_file(container, bytes, 64u << 20);
            write_file_atomic(copy, bytes);
            first.albireo_model = copy;
            master_request adapted = examples;
            adapted.title = "Adapters on the documents of the students of the test of the hosts";
            adapted.start_from.clear();
            adapted.base_model = "test-model";
            adapted.adapters.rank = 4;
            adapted.rounds = 2;
            adapted.generation.samples = 1;
            adapted.generation.preferences = false;
            master_request too_long = adapted;
            too_long.generation.passage_chars = 2000;
            bool too_long_refused = false;
            try { master.host->create_session(too_long); }
            catch (const std::runtime_error&) { too_long_refused = true; }
            const std::string adapted_session = master.host->create_session(adapted)["session"].as_string();
            student_request adapted_join;
            adapted_join.session = adapted_session;
            adapted_join.offer.memory_mb = 4096;
            first.host->join_session(adapted_join);
            const corpus_builder::counts a1 = first.inventory();
            const bool adapted_ended = wait_until([&] {
                return master.host->status()["master"]["closed"].as_bool(false) &&
                    !first.host->status().contains("student");
            }, 900, all);
            const json adapted_last = first.host->status()["last_student"];
            check(too_long_refused && a1.used == 3 && adapted_ended &&
                  adapted_last["end_reason"].as_string() == "objective_reached" &&
                  adapted_last["digest"].as_string() == master.host->status()["master"]["digest"].as_string() &&
                  first.j->files(adapted_session).empty(),
                "a session of adapters whose student writes its examples on its documents reaches its last round, the "
                "student ending on its state, and refuses passages beyond what an example takes (ended: " +
                adapted_last["end_reason"].as_string() + ")");
            master.host->purge_master();
            master.albireo_model.clear();
            first.albireo_model.clear();
        }

        // A second session, which the third student joins with its documents; its policy may change meanwhile.
        master_request again = r;
        again.title = "Second session of the test of the hosts";
        again.rounds = 50;
        again.min_students = 1;
        const json second_session = master.host->create_session(again);
        const std::string session2 = second_session["session"].as_string();
        student_request join2;
        join2.offer.memory_mb = 4096;
        third.host->join_session(join2);
        /*
            A policy changes during a subscription (0.10.0): the same policy changes nothing, and one that gives no
            document is one the session refuses, which the window says before it saves; a computer without a
            subscription takes any.
        */
        {
            local_policy none = third.services(relay).policy;
            none.local_documents = false;
            check(third.host->apply_policy(third.services(relay).policy).empty() &&
                  !third.host->subscription_unfit(none).empty() &&
                  first.host->apply_policy(first.services(relay).policy).empty() &&
                  first.host->subscription_unfit(none).empty(),
                "a policy changes during a subscription, and one its session refuses is told before it is saved");
        }
        /*
            A policy the service saved while the host was down, a stop or a power loss between its settings and the
            record of the roles (0.10.0): the subscription takes it at the next start.
        */
        {
            const auto record_quota = [&] {
                std::string sealed;
                read_file(join_path(third.folder, "state/host.record"), sealed, 1 << 26);
                const json record = json::parse_or_null(sealed.size() > 7 ? sealed.substr(7) : std::string());
                return record["student"]["policy"]["daily_transfer_mb"].as_int(-1);
            };
            const long long before = record_quota();
            third.quota_mb = 4096;
            third.restart(relay);
            const long long taken = record_quota();
            third.quota_mb = 0;
            third.restart(relay);
            check(before == 0 && taken == 4096 && record_quota() == 0,
                "a policy saved while the host was down holds for the subscription at the next start");
        }
        third.inventory();
        const bool subscribed = wait_until([&] {
            return third.host->status()["student"]["subscribed"].as_bool(false) &&
                master.host->status()["master"]["members"].as_int(0) == 1;
        }, 300, all);
        check(subscribed, "the third student subscribes to the second session");
        // Its checkpoint, unreadable for a while at a restart, is read again a little later: the subscription goes on.
        const std::string checkpoint = join_path(third.folder, "state/student.checkpoint");
        third.host.reset();
        std::string kept;
        read_file(checkpoint, kept, 1 << 26);
        write_file_atomic(checkpoint, "unreadable for now");
        third.start(relay);
        const bool waiting = !third.host->status()["student"]["running"].as_bool(false);
        write_file_atomic(checkpoint, kept);
        const bool resumed = wait_until([&] { return third.host->status()["student"]["running"].as_bool(false); },
            60, all);
        check(waiting && resumed && third.host->status()["student"]["subscribed"].as_bool(false),
            "a checkpoint unreadable for a while is read again later, and the subscription goes on");
        /*
            Started again under a release that builds the architecture otherwise (0.13.0): the subscription leaves its
            session with the reason abandoned, which its master hears, and purges; joined again under its own release,
            the computer subscribes again.
        */
        third.host.reset();
        third.other_release(true);
        third.start(relay);
        // Its runner sends the unsubscription, then the ticks purge the subscription.
        const bool gave_up = wait_until([&] { return !third.host->status().contains("student"); }, 120, all);
        const bool heard = wait_until([&] { return master.host->status()["master"]["members"].as_int(1) == 0; }, 120,
            all);
        third.other_release(false);
        const std::string gave_up_for = third.host->status()["last_student"]["end_reason"].as_string();
        check(gave_up && heard && gave_up_for == "abandoned",
            "a subscription started again under a release that builds its architecture otherwise leaves its session, "
            "which its master hears (" + gave_up_for + ")");
        third.host->join_session(join2);
        third.inventory();
        const bool back = wait_until([&] {
            return third.host->status()["student"]["subscribed"].as_bool(false) &&
                master.host->status()["master"]["members"].as_int(0) == 1;
        }, 300, all);
        check(back, "joined again under its own release, the computer subscribes to the session again");
        // Altered while its host is down, it cannot be read at the next start: the subscription ends there and
        // purges.
        third.host.reset();
        write_file_atomic(checkpoint, "sealed:altered");
        // A program holds a file of its area meanwhile (0.2.0): the end is taken again thirty times, a minute
        // apart, and the area then waits for the purge of the leftovers, the computer free of its subscription.
        const std::string held = hold_file(third, session2);
        third.start(relay);
        bool purged = false;
        for (int k = 0; k < 40 && !purged; ++k)
        {
            third.offset += 61;
            third.host->tick();
            purged = !third.host->status().contains("student");
        }
        check(!held.empty() && purged &&
              third.host->status()["last_student"]["end_reason"].as_string() == "restore_failed" &&
              third.j->files(session2).size() == 1 && !file_exists(join_path(third.folder, "state/student.checkpoint")),
            "a checkpoint out of its form ends its subscription at the next start, a file a program holds left for "
            "later");
        std::string held_back;
        try { third.host->join_session(join2); }
        catch (const std::exception& e) { held_back = e.what(); }
        check(held_back.find("still holds files") != std::string::npos && !third.host->status().contains("student"),
            "a subscription to the same session waits until no program holds the files its former one left");
        hold_file(third, session2, true, held);
        /*
            The record forgets what the inventories of the kept dataset found, as when passes cut short or failed
            alone kept its documents (0.11.0): the subscription below takes it back all the same, its worker waiting
            for its first inventory.
        */
        {
            const std::string record_path = join_path(third.folder, "state/host.record");
            third.host.reset();
            std::string sealed_record;
            read_file(record_path, sealed_record, 1 << 26);
            json record = json::parse_or_null(sealed_record.size() > 7 ? sealed_record.substr(7) : std::string());
            std::vector<std::string> areas;
            for (const auto& d : record["datasets"].items())
                areas.push_back(d.first);
            for (const std::string& a : areas)
            {
                record["datasets"][a].erase("inventoried_at");
                record["datasets"][a].erase("documents");
            }
            write_file_atomic(record_path, "sealed:" + record.dump());
            third.start(relay);
        }
        // The third student subscribes again, then uninstalls: its unsubscription reaches the relay. Its new
        // subscription takes back the corpus its former one read (D15), the files left by the former one purged.
        const long long sets_before = third.host->status()["datasets"]["kept"].as_int(0);
        const long long purges_before = std::count(third.purged.begin(), third.purged.end(), session2);
        third.host->join_session(join2);
        check(std::count(third.purged.begin(), third.purged.end(), session2) == purges_before + 1,
            "the subscription to the same session purges first the files the former one left");
        const json rejoined = third.host->status();
        check(sets_before >= 1 && rejoined["datasets"]["kept"].as_int(0) == sets_before &&
              rejoined["student"]["corpus_documents"].as_int(0) == -1 && rejoined["student"]["taken_back"].as_bool(),
            "a subscription to the same schema takes back the corpus its former subscription read, no inventory of "
            "it recorded, its worker waiting for its first inventory");
        third.inventory();
        const bool again_subscribed = wait_until([&] {
            return third.host->status()["student"]["subscribed"].as_bool(false) &&
                third.host->status()["student"]["queued"].as_int(1) == 0;
        }, 300, all);
        const json left = third.host->uninstall(60);
        check(again_subscribed && left["student_told"].as_bool(false) && third.j->files(session2).empty() &&
              third.j->files().empty() && !file_exists(join_path(third.folder, "state/host.record")) &&
              !file_exists(join_path(third.folder, "state/installation-student.token")),
            "the uninstallation of a student tells the relay and purges its subscription");
        /*
            A checkpoint of a session of the master that went while its host was down (0.9.0): the start of the roles
            marks the session to purge, closed on the relay first, in place of a restore tried again every minute. The
            record and the checkpoint written back as they were, the session resumes.
        */
        {
            const std::string record_path = join_path(master.folder, "state/host.record");
            master.host.reset();
            std::string sealed_record;
            read_file(record_path, sealed_record, 1 << 26);
            const json before = json::parse_or_null(sealed_record.size() > 7 ? sealed_record.substr(7) : std::string());
            std::vector<std::pair<std::string, std::string>> gone;
            for (const auto& m : before["masters"].items())
                if (m.second["created"].as_bool(false) && !m.second["purging"].as_bool(false))
                {
                    const std::string file = join_path(master.folder, "state/" +
                        m.second["checkpoint"].str("master-" + m.first + ".checkpoint"));
                    std::string bytes;
                    if (read_file(file, bytes, 1 << 28))
                    {
                        gone.push_back(std::make_pair(file, bytes));
                        remove_file(file);
                    }
                }
            master.start(relay);
            std::string after_text;
            read_file(record_path, after_text, 1 << 26);
            const json after = json::parse_or_null(after_text.size() > 7 ? after_text.substr(7) : std::string());
            bool marked = !gone.empty();
            for (const auto& m : before["masters"].items())
                if (m.second["created"].as_bool(false) && !m.second["purging"].as_bool(false))
                    marked = marked && after["masters"][m.first]["purging"].as_bool(false) &&
                        !after["masters"][m.first]["purge_alone"].as_bool(true);
            bool kept_lead = false;
            try { master.host->relinquish_master(); }
            catch (const std::runtime_error&) { kept_lead = true; }
            check(marked && !master.host->status()["master"].contains("running") && kept_lead,
                "a session of a master whose checkpoint went is marked to purge at the start of its roles, closed on "
                "the relay first, never restored, and a master with sessions does not stop leading");
            master.host.reset();
            write_file_atomic(record_path, sealed_record);
            for (const auto& g : gone)
                write_file_atomic(g.first, g.second);
            master.start(relay);
        }
        // The master uninstalls: its dissolution reaches the relay, the session closes, and everything goes.
        const json removed = master.host->uninstall(60);
        master.host->status();
        check(removed["master_told"].as_bool(false) && removed["purged"].as_bool(false) && master.j->files().empty() &&
              !file_exists(join_path(master.folder, "state/host.record")) &&
              !file_exists(join_path(master.folder, "state/installation-master.token")) &&
              !file_exists(join_path(master.folder, "state/master.checkpoint")),
            "the uninstallation tells the relay, closes the session and purges the master");
        // A removal that a stop cut once its mark reached the disk (0.9.0): the next start goes to its end, no role
        // starts.
        {
            const std::string record_path = join_path(first.folder, "state/host.record");
            first.host.reset();
            std::string sealed_record;
            const bool had = read_file(record_path, sealed_record, 1 << 26) && sealed_record.size() > 7;
            json marked = json::parse_or_null(had ? sealed_record.substr(7) : std::string());
            marked["uninstalling"] = true;
            write_file_atomic(record_path, "sealed:" + marked.dump());
            first.start(relay);
            check(had && marked.is_object() && !file_exists(record_path) &&
                  !file_exists(join_path(first.folder, "state/installation-student.token")) &&
                  first.j->files().empty() && !first.host->status().contains("student"),
                "a removal that a stop cut short goes to its end at the next start, and no role starts");
        }
    }
    catch (const std::exception& e)
    {
        std::printf("FAIL unexpected exception: %s\n", e.what());
        ++failures;
    }
    remove_tree(root);
    std::printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
