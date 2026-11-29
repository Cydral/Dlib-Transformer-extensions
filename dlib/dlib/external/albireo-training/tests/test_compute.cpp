// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    Checks the training of a session split between the service and its worker:
        test_compute <worker program>
    The worker runs as a child process, its pipes the only link, as the service starts it. It
    refuses a text before the tokenizer and a tokenizer it cannot read, builds the form of the tests
    on the texts it is sent with the layout of a model built in this process, gives back a state set
    through its pipe to the last bit and the held-out loss of that state, lowers that loss as it
    trains and gives the squares of the gradients. A state the worker holds already is not sent
    again, a pause holds a request until the worker may compute again, a cancelled request fails
    and the next one succeeds, and a worker killed during a request fails it as a transient failure.
    A master and three students whose models three workers compute then run a session in memory:
    the loss goes down and every student ends with the state of the master to the last bit. A
    command out of the protocol ends a worker with the code 2.
*/

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include "../core/channel.h"
#include "../core/compute.h"
#include "../core/keys.h"
#include "../core/round.h"
#include "../core/schema.h"
#include "../core/session_runner.h"

using namespace albireo;
using namespace albireo::training;

namespace
{
    int failures = 0;

    void check(bool ok, const std::string& what)
    {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
        if (!ok) ++failures;
    }

    std::vector<int> bytes_of(const std::string& text)
    {
        std::vector<int> t;
        for (unsigned char c : text)
            t.push_back(c);
        return t;
    }

    void wait_ms(int ms)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(ms));
    }

    // The worker as the service holds it: a child process, a channel on its pipes, a thread that
    // reads its answers and reports, and the client of its requests.
    class worker_process
    {
    public:
        // The answers go to external when it is given, which then outlives the process.
        explicit worker_process(const std::string& program, worker_client* external = nullptr)
        {
            int in[2], out[2];
            if (pipe(in) != 0 || pipe(out) != 0)
                throw std::runtime_error("pipe");
            pid_ = fork();
            if (pid_ == 0)
            {
                dup2(in[0], 0);
                dup2(out[1], 1);
                close(in[0]);
                close(in[1]);
                close(out[0]);
                close(out[1]);
                execl(program.c_str(), program.c_str(), static_cast<char*>(nullptr));
                _exit(127);
            }
            close(in[0]);
            close(out[1]);
            to_ = in[1];
            from_ = out[0];
            ch_.reset(new channel(fd_channel(from_, to_, data_frame_bytes)));
            if (external)
                client_ = external;
            else
            {
                own_.reset(new worker_client([this](const std::vector<std::string>& frames) { return send(frames); }));
                client_ = own_.get();
            }
            reader_ = std::thread([this] { read(); });
        }

        ~worker_process()
        {
            if (to_ >= 0)
                command("stop");
            wait();
        }

        worker_client& client() { return *client_; }

        void command(const std::string& type)
        {
            json m = json::object();
            m["type"] = type;
            send(std::vector<std::string>(1, m.dump()));
        }

        bool send(const std::vector<std::string>& frames)
        {
            std::lock_guard<std::mutex> lock(send_m_);
            for (const std::string& f : frames)
            {
                if (!ch_->send(f))
                    return false;
                ++sent_;
            }
            return true;
        }

        unsigned long long sent() const { return sent_; }

        // Whether an answer that no request waited for gave this error.
        bool stray(const std::string& error)
        {
            std::lock_guard<std::mutex> lock(stray_m_);
            return std::find(stray_.begin(), stray_.end(), error) != stray_.end();
        }

        void kill_now() { ::kill(pid_, SIGKILL); }

        // Closes the pipe of the commands and returns the exit code, -1 when the worker was killed.
        int wait()
        {
            if (to_ >= 0)
            {
                close(to_);
                to_ = -1;
            }
            if (pid_ > 0)
            {
                int status = 0;
                waitpid(pid_, &status, 0);
                code_ = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
                pid_ = -1;
            }
            if (reader_.joinable())
                reader_.join();
            if (from_ >= 0)
            {
                close(from_);
                from_ = -1;
            }
            return code_;
        }

    private:
        void read()
        {
            std::string frame;
            while (ch_->receive(frame))
            {
                json parsed;
                try
                {
                    parsed = parse_canonical(frame, data_frame_bytes, 6, 1u << 20);
                }
                catch (const std::exception&)
                {
                    break;
                }
                // Read through a constant reference: a member looked up is never added.
                const json& m = parsed;
                const long long frames = m["frames"].as_int(0);
                if (frames < 0 || frames > (1 << 13))
                    break;
                std::vector<std::string> data(static_cast<size_t>(frames));
                bool ok = true;
                for (size_t k = 0; k < data.size() && ok; ++k)
                    ok = ch_->receive(data[k]);
                if (!ok)
                    break;
                const std::string type = m["type"].as_string();
                if ((type == "done" || type == "failed") && !client_->deliver(m, std::move(data)))
                {
                    // An answer no request waits for: the test reads what it says.
                    std::lock_guard<std::mutex> lock(stray_m_);
                    stray_.push_back(m["error"].as_string());
                }
            }
            client_->abandon("the worker ended");
        }

        pid_t pid_ = -1;
        int to_ = -1, from_ = -1, code_ = -1;
        std::unique_ptr<channel> ch_;
        std::unique_ptr<worker_client> own_;
        worker_client* client_ = nullptr;
        std::mutex send_m_;
        std::atomic<unsigned long long> sent_{0};
        std::mutex stray_m_;
        std::vector<std::string> stray_;
        std::thread reader_;
    };

    std::string repeated(const std::string& sentence, int times)
    {
        std::string text;
        for (int k = 0; k < times; ++k)
            text += sentence;
        return text;
    }

    void one_worker(const std::string& program)
    {
        worker_process w(program);
        worker_client& c = w.client();
        w.command("run");
        const std::string text = repeated(
            "Shall I compare thee to a summer's day? Thou art more lovely and more temperate. ", 30);

        // A text before the tokenizer is what a worker started anew sees: a failure to try again once the
        // worker has the session; a tokenizer it cannot read fails for good.
        bool before_tokenizer = false;
        try { send_text(c, text); }
        catch (const worker_failure& e) { before_tokenizer = e.transient(); }
        bool unreadable = false;
        try { send_tokenizer(c, "bpe", "not a tokenizer"); }
        catch (const worker_failure& e) { unreadable = !e.transient(); }
        check(before_tokenizer && unreadable, "a text before the tokenizer and a tokenizer it cannot read are refused");

        send_tokenizer(c, "bytes", "");
        check(send_text(c, text) == static_cast<long long>(text.size()), "the worker keeps a token per byte of a text");
        training_options o;
        o.learning_rate = 3e-3;
        remote_trainable remote(c, "cygnus-test", o);
        auto local = make_trainable("cygnus-test", std::vector<std::vector<int>>(1, bytes_of(text)), o);
        check(remote.layout() == local->layout() && remote.tokens_per_step() == local->tokens_per_step(),
            "the worker builds the layout of a model built here");

        std::vector<float> state, back;
        local->get_parameters(state);
        remote.set_parameters(state);
        remote.get_parameters(back);
        check(back == state, "a state set through the pipe comes back to the last bit");
        const double before = remote.evaluation_loss();
        const double here = local->evaluation_loss();
        std::printf("     held-out loss %.6f in the worker, %.6f here\n", before, here);
        check(std::abs(before - here) < 1e-6, "the worker gives the held-out loss of that state");

        const unsigned long long sent = w.sent();
        remote.set_parameters(back);
        check(w.sent() == sent, "a state the worker holds already is not sent again");

        std::vector<float> squares(state.size(), 0.0f);
        const double last = remote.train_steps(60, 20, &squares);
        const double after = remote.evaluation_loss();
        double total = 0;
        for (float v : squares)
            total += v;
        std::printf("     held-out loss %.4f -> %.4f, last training loss %.4f\n", before, after, last);
        check(std::isfinite(last) && after < 0.7 * before, "the held-out loss goes down as the worker trains");
        check(total > 0, "the worker gives the squares of the gradients of its steps");

        // At a lower intensity, the worker pauses between its steps: the same steps take longer, about as
        // long as the intensity asks.
        const auto timed = [&](double intensity) {
            json m = json::object();
            m["type"] = "run";
            m["intensity"] = intensity;
            w.send(std::vector<std::string>(1, m.dump()));
            const auto t0 = std::chrono::steady_clock::now();
            remote.train_steps(20, 20, nullptr);
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        };
        const double full = timed(1.0);
        const double quarter = timed(0.25);
        timed(1.0);
        std::printf("     20 steps in %.3f s at full intensity, %.3f s at a quarter\n", full, quarter);
        check(quarter > 2.5 * full && quarter < 6 * full + 1,
            "at a quarter of its intensity the worker takes about four times as long");

        // A pause holds the request in progress until the worker may compute again.
        w.command("pause");
        std::atomic<bool> done(false);
        std::thread held([&] { remote.train_steps(1, 1, nullptr); done = true; });
        wait_ms(1500);
        const bool waited = !done;
        w.command("run");
        held.join();
        check(waited && done, "a pause holds a request until the worker may compute again");

        // A cancelled request fails as a transient failure, and the next one succeeds.
        w.command("pause");
        std::atomic<bool> cancelled(false);
        std::thread stopped([&] {
            try { remote.train_steps(1, 1, nullptr); }
            catch (const worker_failure& e) { cancelled = e.transient(); }
        });
        wait_ms(500);
        c.cancel();
        stopped.join();
        w.command("run");
        bool next = false;
        try { next = std::isfinite(remote.train_steps(1, 1, nullptr)); }
        catch (const std::exception&) {}
        check(cancelled && next, "a cancelled request fails and the next one succeeds");

        // A request received while another one runs is refused for a retry, and the worker serves the next.
        w.command("pause");
        std::thread running([&] {
            try { remote.train_steps(1, 1, nullptr); }
            catch (const worker_failure&) {}
        });
        wait_ms(500);
        json extra = json::object();
        extra["type"] = "evaluate";
        extra["id"] = 999999;
        w.send(std::vector<std::string>(1, extra.dump()));
        wait_ms(300);
        const bool busy = w.stray("busy");
        c.cancel();
        running.join();
        w.command("run");
        bool served = false;
        try { served = std::isfinite(remote.evaluation_loss()); }
        catch (const std::exception&) {}
        check(busy && served,
            "a request received while another runs is refused for a retry and the worker serves the next");

        // A request its client abandons is cancelled in the worker, which serves the next.
        w.command("pause");
        std::atomic<bool> abandoned(false);
        std::thread left([&] {
            try { remote.train_steps(1, 1, nullptr); }
            catch (const worker_failure& e) { abandoned = e.transient(); }
        });
        wait_ms(500);
        c.abandon("abandoned by the test");
        left.join();
        wait_ms(300);
        const bool cancelled_there = w.stray("cancelled");
        c.reset();
        w.command("run");
        bool next_served = false;
        for (int attempt = 0; attempt < 100 && !next_served; ++attempt)
        {
            try { next_served = std::isfinite(remote.evaluation_loss()); }
            catch (const worker_failure& e)
            {
                if (!e.transient())
                    break;
                wait_ms(50);
            }
        }
        check(abandoned && cancelled_there && next_served,
            "an abandoned request is cancelled in the worker, which serves the next");

        // A worker killed during a request fails it as a transient failure.
        w.command("pause");
        std::atomic<bool> lost(false);
        std::thread killed([&] {
            try { remote.train_steps(1, 1, nullptr); }
            catch (const worker_failure& e) { lost = e.transient(); }
        });
        wait_ms(500);
        w.kill_now();
        killed.join();
        bool later = false;
        try { remote.evaluation_loss(); }
        catch (const worker_failure& e) { later = e.transient(); }
        check(lost && later && w.wait() == -1,
            "a worker killed during a request fails it and the next as transient failures");
    }

    void session(const std::string& program)
    {
        const char* const sentences[3] = {
            "Shall I compare thee to a summer's day? Thou art more lovely and more temperate. ",
            "Let me not to the marriage of true minds admit impediments. Love is not love which alters. ",
            "My mistress' eyes are nothing like the sun; coral is far more red than her lips' red. "
        };
        training_options o;
        o.learning_rate = 3e-3;
        std::vector<std::unique_ptr<worker_process>> workers;
        std::vector<std::unique_ptr<remote_trainable>> models;
        for (int k = 0; k < 3; ++k)
        {
            workers.emplace_back(new worker_process(program));
            workers.back()->command("run");
            send_tokenizer(workers.back()->client(), "bytes", "");
            send_text(workers.back()->client(), repeated(sentences[k], 30));
            o.seed = 11 + k;
            models.emplace_back(new remote_trainable(workers.back()->client(), "cygnus-test", o));
        }
        std::vector<float> initial;
        o.seed = 99;
        auto seed_model = make_trainable("cygnus-test",
            std::vector<std::vector<int>>(1, bytes_of(repeated(sentences[0], 30))), o);
        seed_model->get_parameters(initial);

        memory_relay relay;
        const std::string id = new_identifier();
        session_settings settings;
        settings.uplink.bits = 8;
        settings.uplink.keep_fraction = 1;
        settings.downlink.bits = 8;
        settings.downlink.keep_fraction = 1;
        settings.inner_steps = 6;
        settings.rounds = 8;
        // The session runs its rounds to the end.
        settings.stop.plateau_rounds = 0;
        settings.stop.rejected_rounds = 0;
        settings.stop.divergence_rounds = 0;
        settings.stop.empty_days = 0;
        settings.stop.quorum_days = 0;
        student_privacy privacy;
        privacy.local_data = false;
        master_engine master(relay, id, seed_model->layout(), initial, settings);
        std::vector<std::unique_ptr<student_engine>> students;
        for (int k = 0; k < 3; ++k)
        {
            students.emplace_back(new student_engine(relay, id, master.sign_public(), master.agree_public(),
                *models[static_cast<size_t>(k)], settings, privacy, 5 + k));
            master.admit(students.back()->sign_public(), students.back()->agree_public());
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
        check(master.finished(), "a session whose students the workers compute reaches its last round");
        bool same = true;
        size_t refused = master.refusals().size();
        for (auto& s : students)
        {
            same = same && s->state() == master.state();
            refused += s->refusals().size();
        }
        const auto& h = master.history();
        const double first = h.empty() ? 0 : h.front().loss;
        const double last = h.empty() ? 0 : h.back().loss;
        std::printf("     loss at the state of the rounds %.4f -> %.4f, %zu refusals\n", first, last, refused);
        check(same && refused == 0, "every student ends with the state of the master to the last bit");
        check(h.size() == static_cast<size_t>(settings.rounds) && last < first, "the loss goes down over the rounds");
    }

    // A worker the test can kill and start again, as the service does, with one client and the
    // generation the session sees.
    struct restartable_worker
    {
        explicit restartable_worker(const std::string& p)
            : program(p), client([this](const std::vector<std::string>& frames) {
                  std::lock_guard<std::mutex> lock(m);
                  return process != nullptr && process->send(frames);
              })
        {
        }

        ~restartable_worker()
        {
            std::lock_guard<std::mutex> lock(m);
            process.reset();
        }

        void start()
        {
            std::lock_guard<std::mutex> lock(m);
            process.reset(new worker_process(program, &client));
            process->command("run");
            client.reset();
            ++generation;
        }

        // The reader of the killed process has abandoned the client once this returns.
        void kill()
        {
            worker_process* p = nullptr;
            {
                std::lock_guard<std::mutex> lock(m);
                p = process.get();
            }
            p->kill_now();
            p->wait();
        }

        // The client outlives the process, whose reader still hands it over the end of the worker.
        std::string program;
        std::mutex m;
        worker_client client;
        std::unique_ptr<worker_process> process;
        std::atomic<unsigned long> generation{0};
    };

    void reload_between_requests(const std::string& program)
    {
        // A worker started anew between two requests of a round holds a model of its own: the call that
        // needs the parameters fails for a retry until they are set again.
        restartable_worker w(program);
        w.start();
        const std::string text = repeated(
            "Shall I compare thee to a summer's day? Thou art more lovely and more temperate. ", 30);
        training_options o;
        worker_trainable t(w.client, w.generation, [text](worker_client& c) {
            send_tokenizer(c, "bytes", std::string());
            send_text(c, text);
        }, "cygnus-test", o);
        auto local = make_trainable("cygnus-test", std::vector<std::vector<int>>(1, bytes_of(text)), o);
        std::vector<float> state;
        local->get_parameters(state);
        t.set_parameters(state);
        t.train_steps(2, 1, nullptr);
        w.kill();
        w.start();
        bool refused = false;
        std::vector<float> after;
        try { t.get_parameters(after); }
        catch (const worker_failure& e) { refused = e.transient(); }
        t.set_parameters(state);
        std::vector<float> back;
        t.get_parameters(back);
        check(refused && back == state,
            "a worker started anew between two requests gives no parameters before they are set again");
    }

    void runners(const std::string& program)
    {
        const char* const sentences[2] = {
            "Shall I compare thee to a summer's day? Thou art more lovely and more temperate. ",
            "Let me not to the marriage of true minds admit impediments. Love is not love which alters. "
        };
        memory_relay relay;
        const std::string id = new_identifier();
        session_settings settings;
        settings.uplink.bits = 8;
        settings.uplink.keep_fraction = 1;
        settings.downlink.bits = 8;
        settings.downlink.keep_fraction = 1;
        settings.inner_steps = 4;
        settings.rounds = 6;
        settings.min_students = 2;
        // The clock of the session runs 1500 times faster than the computation: rounds of six hours of that
        // clock leave a worker slowed down (sanitizers, a loaded computer) the time of its steps, and the
        // session ends on its rounds alone.
        settings.round_seconds = 6 * 3600;
        settings.stop.plateau_rounds = 0;
        settings.stop.rejected_rounds = 0;
        settings.stop.divergence_rounds = 0;
        settings.stop.empty_days = 0;
        settings.stop.quorum_days = 0;
        training_options o;
        o.learning_rate = 3e-3;
        auto seed_model = make_trainable("cygnus-test",
            std::vector<std::vector<int>>(1, bytes_of(repeated(sentences[0], 30))), o);
        std::vector<float> initial;
        seed_model->get_parameters(initial);
        master_engine master(relay, id, seed_model->layout(), initial, settings);
        std::atomic<long long> now(1000);

        std::vector<std::unique_ptr<restartable_worker>> workers;
        std::vector<std::unique_ptr<student_runner>> students;
        std::atomic<int> feeds(0);
        for (int k = 0; k < 2; ++k)
        {
            workers.emplace_back(new restartable_worker(program));
            workers.back()->start();
            student_session s;
            s.session = id;
            s.master_sign_der = master.sign_public();
            s.master_agree_der = master.agree_public();
            s.settings = settings;
            s.privacy.local_data = false;
            s.architecture = "cygnus-test";
            s.training = o;
            s.training.seed = 21 + k;
            s.seed = 31 + k;
            s.poll_seconds = 0.02;
            s.retry_seconds = 0.05;
            const std::string text = repeated(sentences[k], 30);
            students.emplace_back(new student_runner(relay, workers.back()->client, workers.back()->generation,
                [text, &feeds](worker_client& c) {
                    send_tokenizer(c, "bytes", std::string());
                    send_text(c, text);
                    ++feeds;
                },
                s, [&now] { return now.load(); }));
            students.back()->start();
        }
        bool killed = false;
        const auto t0 = std::chrono::steady_clock::now();
        while (!master.finished() && std::chrono::steady_clock::now() - t0 < std::chrono::minutes(10))
        {
            const bool moved = master.step(now);
            if (!killed && master.history().size() >= 2)
            {
                // The worker of the first student dies during the session, and the service starts another.
                workers[0]->kill();
                wait_ms(200);
                workers[0]->start();
                killed = true;
            }
            if (!moved)
            {
                now += 30;
                wait_ms(20);
            }
        }
        // The clock of the session goes on while the members read the close, at the pause the master gave.
        for (int i = 0; i < 500; ++i)
        {
            if (students[0]->snapshot().finished && students[1]->snapshot().finished)
                break;
            now += 30;
            wait_ms(20);
        }
        bool same = true;
        for (auto& s : students)
        {
            const student_runner::status st = s->snapshot();
            same = same && st.finished && st.end_reason == "objective_reached" && st.digest == master.digest();
            std::printf("     runner: finished %d, reason %s, round %lld, error \"%s\"\n", st.finished,
                st.end_reason.c_str(), st.round, st.last_error.c_str());
        }
        size_t updates = 0;
        for (const round_record& r : master.history())
            updates += r.updates;
        std::printf("     %zu rounds, %zu updates, %d feeds of a worker\n", master.history().size(), updates,
            feeds.load());
        check(master.finished() && same && feeds.load() == 3,
            "students run by their threads survive the death of a worker and end with the state of the master");
        for (auto& s : students)
            s->stop();
    }
}

int main(int argc, char** argv)
{
    std::signal(SIGPIPE, SIG_IGN);
    const std::string program = argc > 1 ? argv[1] : "./albireo-training-worker";
    try
    {
        one_worker(program);
        session(program);
        reload_between_requests(program);
        runners(program);
        {
            worker_process w(program);
            w.send(std::vector<std::string>(1, "not a command"));
            check(w.wait() == 2, "a command out of the protocol ends the worker with the code 2");
        }
    }
    catch (const std::exception& e)
    {
        check(false, std::string("exception: ") + e.what());
    }
    std::printf("%s\n", failures ? "FAILED" : "all checks passed");
    return failures ? 1 : 0;
}
