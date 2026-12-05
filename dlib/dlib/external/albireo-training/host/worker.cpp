// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    albireo-training-worker: the process that computes, started by the service under the token of
    LocalService with a low integrity, alone in a job whose hard cap of the processor the service
    moves with the protection rules, without network. It reads its commands on its standard input
    and writes its answers and reports on its standard output, one frame of a channel each:
        {"type":"run","intensity":x}
                            lets it compute, at the intensity x in [0.05, 1] (1 without it): after each
                            step, from one request to the next, it pauses as long as the step took times
                            (1 - x) / x, two minutes at most at a time, the rest of a longer step owed to
                            the next pause, so that the computation keeps the share of its cap the
                            protection gives it; a higher intensity ends a pause at once;
        {"type":"pause"}    holds every computation before its next step, the worker staying in
                            memory;
        {"type":"stop"}     ends it;
        {"type":"measure"}  adds a fixed load of floating point products, computed while the worker
                            may compute, which the measures of the caps use;
        {"type":"probe","write":[...],"read":[...],"connect":"host:port"}
                            tries to write a file in each folder of "write", to list each folder of
                            "read" and to open a connection, and reports what succeeded: the service
                            checks with it, on the computer, that the confinement holds;
        {"type":"cancel","id":n}
                            abandons the request n of the session before its next step;
    and the requests of the training of a session (core/compute.h), computed one at a time by a
    thread of their own while this one keeps reading the commands. Every second it reports its
    progress: the steps trained, whether it may compute and whether a request is in progress.
*/
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "../../albireo/common/json.h"
#include "../../albireo/common/platform.h"
#include "../core/channel.h"
#include "../core/compute.h"
#include "../core/probe.h"
#include "../core/schema.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

using namespace albireo;
using namespace albireo::training;

namespace
{
    std::atomic<bool> computing(false);
    std::atomic<bool> measuring(false);
    std::atomic<double> intensity(1.0);
    std::atomic<bool> ending(false);
    std::atomic<unsigned long long> loads(0);
    std::mutex send_m;

    // computing, ending and the cancellation of the request in progress, waited for by its thread.
    std::mutex gate_m;
    std::condition_variable gate_cv;
    long long cancelled_id = 0;

    // The request handed to the thread of the session, one at a time.
    std::mutex job_m;
    std::condition_variable job_cv;
    bool job_ready = false, job_busy = false;
    long long job_id = 0;
    json job_request;
    std::vector<std::string> job_data;

    void wake()
    {
        {
            std::lock_guard<std::mutex> lock(gate_m);
        }
        gate_cv.notify_all();
        {
            std::lock_guard<std::mutex> lock(job_m);
        }
        job_cv.notify_all();
    }

    bool send_frames(channel& ch, const std::vector<std::string>& frames)
    {
        std::lock_guard<std::mutex> lock(send_m);
        for (const std::string& f : frames)
            if (!ch.send(f))
                return false;
        return true;
    }

    void measure_load()
    {
        std::vector<float> a(4096, 1.0001f), b(4096, 0.9999f);
        while (!ending)
        {
            if (!computing || !measuring)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                continue;
            }
            float s = 0;
            for (int r = 0; r < 64; ++r)
                for (size_t i = 0; i < a.size(); ++i)
                    s += a[i] * b[i];
            a[0] = s > 0 ? 1.0001f : 1.0f;
            ++loads;
        }
    }

    void run_session(channel& ch, compute_session& session, std::atomic<int>& code)
    {
        // The pace of the computation, kept from one request to the next: each stretch of computation, from
        // one call of may_compute to the next or to the end of its request, owes a rest in proportion to it
        // at the intensity of its end, taken at the next call, two minutes at most at a time.
        // The time between two requests rests as well.
        double owed = 0;
        bool computing_stretch = false;
        std::chrono::steady_clock::time_point started, ended = std::chrono::steady_clock::now();
        const auto end_stretch = [&owed, &computing_stretch, &started, &ended] {
            if (!computing_stretch)
                return;
            computing_stretch = false;
            ended = std::chrono::steady_clock::now();
            const double share = intensity.load();
            const double took = std::chrono::duration<double>(ended - started).count();
            owed = share < 1 ? std::min(600.0, owed + took * (1 - share) / share) : 0.0;
        };
        while (true)
        {
            json request;
            std::vector<std::string> data;
            long long id = 0;
            {
                std::unique_lock<std::mutex> lock(job_m);
                job_cv.wait(lock, [] { return job_ready || ending; });
                if (ending)
                    return;
                request = std::move(job_request);
                data = std::move(job_data);
                id = job_id;
                job_ready = false;
            }
            // Waits while the service holds the worker paused; false once the request is abandoned. Between two
            // steps, of a request or of two, a technical pause keeps the computation at its intensity.
            const auto may_compute = [id, &owed, &computing_stretch, &started, &ended, &end_stretch] {
                end_stretch();
                std::unique_lock<std::mutex> lock(gate_m);
                double share = intensity.load();
                while (true)
                {
                    gate_cv.wait(lock, [id] { return computing || ending || cancelled_id == id; });
                    if (ending || cancelled_id == id)
                        break;
                    // What the worker spent paused or waiting for a request rests too; a higher intensity
                    // forgives the rest owed.
                    const auto now = std::chrono::steady_clock::now();
                    owed = std::max(0.0, owed - std::chrono::duration<double>(now - ended).count());
                    ended = now;
                    const double current = intensity.load();
                    if (current > share + 0.01 || current >= 1)
                        owed = 0;
                    share = current;
                    if (owed <= 0)
                        break;
                    gate_cv.wait_for(lock, std::chrono::duration<double>(std::min(120.0, owed)), [id, share] {
                        return ending || cancelled_id == id || !computing || intensity.load() > share + 0.01;
                    });
                }
                computing_stretch = true;
                started = std::chrono::steady_clock::now();
                return !ending && cancelled_id != id;
            };
            std::vector<std::string> answer;
            try
            {
                answer = session.handle(request, data, may_compute);
            }
            catch (const std::exception&)
            {
                code = 2;
                ending = true;
                wake();
                return;
            }
            end_stretch();
            data.clear();
            {
                std::lock_guard<std::mutex> lock(job_m);
                job_busy = false;
            }
            if (!send_frames(ch, answer))
            {
                ending = true;
                wake();
                return;
            }
        }
    }
}

int main()
{
#if defined(_WIN32)
    // The libraries it loads by their name come from System32 alone (CMakeLists.txt).
    SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32);
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
    channel ch = handle_channel(GetStdHandle(STD_INPUT_HANDLE), GetStdHandle(STD_OUTPUT_HANDLE), data_frame_bytes);
#else
    channel ch = fd_channel(0, 1, data_frame_bytes);
#endif
    std::atomic<int> code(0);
    compute_session session;
    std::vector<std::thread> threads;
    const unsigned n = std::max(1u, std::thread::hardware_concurrency());
    for (unsigned k = 0; k < n; ++k)
        threads.emplace_back(measure_load);
    std::thread worker([&ch, &session, &code] { run_session(ch, session, code); });
    std::thread reporter([&ch, &session] {
        unsigned long long last = 0;
        while (!ending)
        {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            const unsigned long long now = loads + session.steps();
            json m = json::object();
            m["type"] = "progress";
            m["steps"] = session.steps();
            m["rate"] = now - last;
            m["computing"] = computing.load();
            {
                std::lock_guard<std::mutex> lock(job_m);
                m["busy"] = job_busy;
            }
            last = now;
            if (!send_frames(ch, std::vector<std::string>(1, m.dump())))
            {
                ending = true;
                wake();
            }
        }
    });
    std::string frame;
    while (!ending && ch.receive(frame))
    {
        json request;
        std::string type;
        try
        {
            if (frame.size() > control_frame_bytes)
                throw schema_error("a command longer than its bound");
            request = parse_canonical(frame, control_frame_bytes, 4, 256);
            type = static_cast<const json&>(request)["type"].as_string();
        }
        catch (const std::exception&)
        {
            code = 2;
            break;
        }
        if (type == "run" || type == "pause")
        {
            {
                std::lock_guard<std::mutex> lock(gate_m);
                computing = type == "run";
                if (type == "run")
                {
                    const double x = static_cast<const json&>(request)["intensity"].as_double(1.0);
                    intensity = std::isfinite(x) ? std::max(0.05, std::min(1.0, x)) : 1.0;
                }
            }
            gate_cv.notify_all();
        }
        else if (type == "measure") measuring = true;
        else if (type == "stop") break;
        else if (type == "cancel")
        {
            {
                std::lock_guard<std::mutex> lock(gate_m);
                cancelled_id = static_cast<const json&>(request)["id"].as_int();
            }
            gate_cv.notify_all();
        }
        else if (type == "probe")
        {
            json answer;
            try
            {
                answer = run_probe(request);
            }
            catch (const std::exception&)
            {
                code = 2;
                break;
            }
            if (!send_frames(ch, std::vector<std::string>(1, answer.dump())))
                break;
        }
        else
        {
            // A request of the session and its data frames, read before any other command.
            std::vector<std::string> data;
            bool ok = true;
            try
            {
                const size_t frames = compute_session::announced_frames(request);
                data.resize(frames);
                for (size_t k = 0; k < frames && ok; ++k)
                    ok = ch.receive(data[k]);
            }
            catch (const std::exception&)
            {
                ok = false;
            }
            if (!ok)
            {
                code = 2;
                break;
            }
            std::unique_lock<std::mutex> lock(job_m);
            if (job_busy)
            {
                // The client abandoned the request in progress, which runs until its next pause: this
                // one is refused, to be sent again.
                lock.unlock();
                std::vector<std::string> answer;
                try
                {
                    answer = compute_session::busy(request);
                }
                catch (const std::exception&)
                {
                    code = 2;
                    break;
                }
                if (!send_frames(ch, answer))
                    break;
                continue;
            }
            job_request = std::move(request);
            job_data = std::move(data);
            job_id = static_cast<const json&>(job_request)["id"].as_int();
            job_ready = true;
            job_busy = true;
            job_cv.notify_all();
        }
    }
    ending = true;
    wake();
    for (auto& t : threads)
        t.join();
    worker.join();
    reporter.join();
    return code;
}
