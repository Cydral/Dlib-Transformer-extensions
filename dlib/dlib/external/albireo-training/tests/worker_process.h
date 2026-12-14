// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_TESTS_WORKER_PROCESS_H_
#define ALBIREO_TRAINING_TESTS_WORKER_PROCESS_H_

// The worker of the tests, as the service holds it, on the systems of POSIX.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include "../core/channel.h"
#include "../core/compute.h"
#include "../core/schema.h"

namespace test_support
{
    using namespace albireo;
    using namespace albireo::training;

    // The engine the workers of a test start with (--engine), empty for the one the worker chooses.
    inline std::string& worker_engine()
    {
        static std::string engine;
        return engine;
    }

    // The worker as the service holds it: a child process, a channel on its pipes, a thread that
    // reads its answers and reports, and the client of its requests.
    class worker_process
    {
    public:
        // The answers go to external when it is given, which then outlives the process.
        explicit worker_process(const std::string& program, worker_client* external = nullptr,
            const std::string& engine = worker_engine())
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
                if (engine.empty())
                    execl(program.c_str(), program.c_str(), static_cast<char*>(nullptr));
                else
                    execl(program.c_str(), program.c_str(), "--engine", engine.c_str(), static_cast<char*>(nullptr));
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

        // The engine the worker reported at its start, or "error:" and its reason, empty when it ended without a
        // report; waits for that report, 60 s at most.
        std::string engine()
        {
            std::unique_lock<std::mutex> lock(engine_m_);
            engine_cv_.wait_for(lock, std::chrono::seconds(60), [this] { return engine_known_; });
            return engine_;
        }

        // Whether an answer that no request waited for gave this error.
        bool stray(const std::string& error)
        {
            std::lock_guard<std::mutex> lock(stray_m_);
            return std::find(stray_.begin(), stray_.end(), error) != stray_.end();
        }

        // How many answers that no request waited for gave this error.
        size_t strays(const std::string& error)
        {
            std::lock_guard<std::mutex> lock(stray_m_);
            return static_cast<size_t>(std::count(stray_.begin(), stray_.end(), error));
        }

        void kill_now()
        {
            if (pid_ > 0)
                ::kill(pid_, SIGKILL);
        }

        /*
            Waits for the worker to end by itself, the pipe of its commands left open as the service holds it,
            seconds at most: returns its exit code, -1 when it was killed, -2 when it still runs then.
        */
        int wait_end(int seconds)
        {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
            while (pid_ > 0)
            {
                int status = 0;
                const pid_t ended = waitpid(pid_, &status, WNOHANG);
                if (ended == pid_)
                {
                    code_ = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
                    pid_ = -1;
                    break;
                }
                if (ended < 0 || std::chrono::steady_clock::now() > deadline)
                    return -2;
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            return code_;
        }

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
                // As the service reads them: no more frames than the request sent last allows.
                const long long frames = m["frames"].as_int(0);
                if (frames < 0 || frames > client_->answer_frames(data_frame_bytes))
                    break;
                std::vector<std::string> data(static_cast<size_t>(frames));
                bool ok = true;
                for (size_t k = 0; k < data.size() && ok; ++k)
                    ok = ch_->receive(data[k]);
                if (!ok)
                    break;
                const std::string type = m["type"].as_string();
                if (type == "engine")
                {
                    std::lock_guard<std::mutex> lock(engine_m_);
                    engine_ = m.contains("error") ? "error:" + m["error"].as_string() : m["variant"].as_string();
                    engine_known_ = true;
                    engine_cv_.notify_all();
                }
                if ((type == "done" || type == "failed") && !client_->deliver(m, std::move(data)))
                {
                    // An answer no request waits for: the test reads what it says.
                    std::lock_guard<std::mutex> lock(stray_m_);
                    stray_.push_back(m["error"].as_string());
                }
            }
            client_->abandon("the worker ended");
            std::lock_guard<std::mutex> lock(engine_m_);
            engine_known_ = true;
            engine_cv_.notify_all();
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
        std::mutex engine_m_;
        std::condition_variable engine_cv_;
        std::string engine_;
        bool engine_known_ = false;
        std::thread reader_;
    };
}

#endif // ALBIREO_TRAINING_TESTS_WORKER_PROCESS_H_
