// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    albireo-training-worker: the process that computes, started by the service under the token of
    LocalService with a low integrity, alone in a job whose hard cap of the processor the service
    moves with the protection rules, without network.
        albireo-training-worker [--engine cpu|cpu-avx2|cuda|openvino]
    At its start it loads the engine that computes the requests of a session (core/engine_api.h),
    the one of its argument or, without it, the most capable engine of the processor that the
    processor runs and that loads (core/engine_loader.h), opens its device, and reports it as its
    first frame:
        {"type":"engine","variant":v,"build":b[,"extended_memory":n]}
                            n being the bytes of the card that the extended memory of the engine "cuda"
                            manages, when it started (0.15.0);
                            or {"type":"engine","error":code,"message":m} before it ends with the
                            code 3, code being one of those of engine_library::load(), "arguments",
                            "device" (no device of the engine that the worker may use), "runtime"
                            (the runtime of the device did not start) or "memory" (too little memory
                            on the device, or for the session);
    then it reads its commands on its standard input and writes its answers and reports on its
    standard output, one frame of a channel each:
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
    and the requests of the training of a session (core/compute.h), computed one at a time by the
    engine on a thread of their own while this one keeps reading the commands. A request out of the
    protocol or a failure of the engine ends the worker with the code 2, a device that failed in a
    request (its memory taken meanwhile, a reset of its driver) with the code 4, the request left
    unanswered. Every second it
    reports its progress: the steps trained, whether it may compute and whether a request is in
    progress.
*/
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "../../albireo/common/json.h"
#include "../../albireo/common/platform.h"
#include "../core/channel.h"
#include "../core/engine_loader.h"
#include "../core/probe.h"
#include "../core/schema.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

using namespace albireo;
using namespace albireo::training;

namespace
{
    /*
        Ends the process at once with code, from any thread: the main thread may wait on the pipe for a command that
        never comes, no answer is due, and the runtime of a device that failed is not unloaded. The service reads the
        code (2 or 4) as soon as the process ends.
    */
    [[noreturn]] void end_now(int code)
    {
#if defined(_WIN32)
        TerminateProcess(GetCurrentProcess(), static_cast<UINT>(code));
#endif
        _exit(code);
    }

    /*
        The engine cuda starts the extended memory of its card as it opens its device (0.15.0), before its probe of the
        card, which may still refuse it: the subsystem keeps a thread with an exit handler in the library of the
        engine, and under Windows such a handler runs as the library is unloaded at the end of the process, once every
        other thread was ended wherever it stood. A worker that loaded that engine therefore ends at once once its
        frames are written (finish()), whatever its device answered, as it does after a failure; the driver releases
        the card of a process that ends.
    */
    std::atomic<bool> extended_card(false);

    int finish(int code)
    {
        if (extended_card)
            end_now(code);
        return code;
    }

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

    // The request handed to the thread of the session, one at a time: its frame and its data frames.
    std::mutex job_m;
    std::condition_variable job_cv;
    bool job_ready = false, job_busy = false;
    long long job_id = 0;
    std::string job_request;
    std::vector<std::string> job_data;

    // The engine the worker loaded, and its session.
    engine_library engine;
    albireo_training_engine* session = nullptr;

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

    /*
        Where an engine writes the frames of an answer: on the pipe, under the lock of the writers, which the first
        frame takes and the end of the call to the engine releases, so that a report never comes between two
        frames of an answer. Before its first frame, first() runs once.
    */
    struct answer_sink
    {
        channel* ch = nullptr;
        std::function<void()> first;
        std::unique_lock<std::mutex> lock{send_m, std::defer_lock};
    };

    int ALBIREO_TRAINING_ENGINE_CALL take_frame(void* context, const char* bytes, size_t size)
    {
        answer_sink& s = *static_cast<answer_sink*>(context);
        try
        {
            if (!s.lock.owns_lock())
            {
                if (s.first)
                    s.first();
                s.lock.lock();
            }
            return s.ch->send(std::string(bytes, size)) ? 1 : 0;
        }
        catch (...)
        {
            return 0;
        }
    }

    // What the engine asks before each load, step and evaluation: the gate of the worker.
    int ALBIREO_TRAINING_ENGINE_CALL ask_gate(void* context)
    {
        try
        {
            return (*static_cast<const std::function<bool()>*>(context))() ? 1 : 0;
        }
        catch (...)
        {
            return 0;
        }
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

    void run_session(channel& ch)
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
            std::string request;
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
            /*
                The engine computes the request on the data frames held here, then writes its answer: the worker is
                free again before its first frame, as the client sends the next request once it read the answer.
            */
            std::vector<const char*> frames(data.size());
            std::vector<size_t> sizes(data.size());
            for (size_t k = 0; k < data.size(); ++k)
            {
                frames[k] = data[k].data();
                sizes[k] = data[k].size();
            }
            std::function<bool()> gate = may_compute;
            answer_sink sink;
            sink.ch = &ch;
            bool freed = false;
            sink.first = [&end_stretch, &freed] {
                end_stretch();
                std::lock_guard<std::mutex> lock(job_m);
                job_busy = false;
                freed = true;
            };
            const int outcome = engine.handle_request(session, request.data(), request.size(), frames.data(),
                sizes.data(), frames.size(), ask_gate, &gate, take_frame, &sink);
            if (sink.lock.owns_lock())
                sink.lock.unlock();
            if (outcome != ALBIREO_TRAINING_ENGINE_DONE)
            {
                // A request out of the protocol or a failure of the engine ends the worker at once with the code 2,
                // a device that failed with the code 4, which the service tells apart; a pipe that broke ends it.
                if (outcome == ALBIREO_TRAINING_ENGINE_INVALID)
                    end_now(2);
                if (outcome == ALBIREO_TRAINING_ENGINE_DEVICE_FAILED)
                    end_now(4);
                ending = true;
                wake();
                return;
            }
            if (!freed)
                sink.first();
            data.clear();
        }
    }

    // The engine of the argument, or the most capable engine of the processor that the processor runs and that loads.
    bool load_engine(const std::string& wanted, std::string& code, std::string& error)
    {
        const std::string folder = executable_dir();
        if (!wanted.empty())
            return engine.load(folder, wanted, code, error);
        for (const std::string& variant : processor_variants())
        {
            if (!processor_runs(variant))
                continue;
            if (engine.load(folder, variant, code, error))
                return true;
        }
        return false;
    }
}

int main(int argc, char** argv)
{
#if defined(_WIN32)
    // The libraries it loads by their name come from System32 alone (CMakeLists.txt).
    SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32);
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
    channel ch = handle_channel(GetStdHandle(STD_INPUT_HANDLE), GetStdHandle(STD_OUTPUT_HANDLE), data_frame_bytes);
#else
    channel ch = fd_channel(0, 1, data_frame_bytes);
#endif
    // The engine first, which the first frame reports.
    {
        std::string wanted, code, error;
        bool loaded = false;
        if (argc == 3 && std::string(argv[1]) == "--engine")
            wanted = argv[2];
        if (argc != 1 && wanted.empty())
        {
            code = "arguments";
            error = "albireo-training-worker [--engine <variant>]";
        }
        else if (load_engine(wanted, code, error))
        {
            // The device of the engine before its session: a device the worker cannot use is refused at once.
            if (engine.variant() == "cuda")
                extended_card = true;
            const int device = engine.open_device();
            if (device == ALBIREO_TRAINING_ENGINE_DEVICE_READY)
            {
                session = engine.create();
                loaded = session != nullptr;
                if (!loaded)
                {
                    code = "memory";
                    error = "the engine " + engine.variant() + " could not start its session";
                }
            }
            else
            {
                code = device == ALBIREO_TRAINING_ENGINE_DEVICE_MEMORY ? "memory" :
                    device == ALBIREO_TRAINING_ENGINE_DEVICE_NONE ? "device" : "runtime";
                error = "the engine " + engine.variant() + " found " + (code == "memory" ?
                    "too little free memory on its device" : code == "device" ? "no device it may use" :
                    "a runtime of its device that does not start");
            }
        }
        json m = json::object();
        m["type"] = "engine";
        if (loaded)
        {
            m["variant"] = engine.variant();
            m["build"] = std::string(engine.build());
            const long long extended = engine.device_memory();
            if (extended > 0)
                m["extended_memory"] = extended;
        }
        else
        {
            m["error"] = code;
            m["message"] = error;
        }
        const bool told = send_frames(ch, std::vector<std::string>(1, m.dump()));
        if (!loaded)
            return finish(3);
        if (!told)
            return finish(0);
    }
    int code = 0;   // 2 once the main thread reads a command out of the protocol
    std::vector<std::thread> threads;
    const unsigned n = std::max(1u, std::thread::hardware_concurrency());
    for (unsigned k = 0; k < n; ++k)
        threads.emplace_back(measure_load);
    std::thread worker([&ch] { run_session(ch); });
    std::thread reporter([&ch] {
        unsigned long long last = 0;
        while (!ending)
        {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            const unsigned long long steps = engine.steps(session);
            const unsigned long long now = loads + steps;
            json m = json::object();
            m["type"] = "progress";
            m["steps"] = steps;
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
            const long long frames = engine.announced(frame.data(), frame.size());
            if (frames < 0)
            {
                code = 2;
                break;
            }
            std::vector<std::string> data(static_cast<size_t>(frames));
            bool ok = true;
            for (size_t k = 0; k < data.size() && ok; ++k)
                ok = ch.receive(data[k]);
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
                answer_sink sink;
                sink.ch = &ch;
                const int outcome = engine.busy(frame.data(), frame.size(), take_frame, &sink);
                if (sink.lock.owns_lock())
                    sink.lock.unlock();
                if (outcome == ALBIREO_TRAINING_ENGINE_INVALID)
                {
                    code = 2;
                    break;
                }
                if (outcome != ALBIREO_TRAINING_ENGINE_DONE)
                    break;
                continue;
            }
            job_id = static_cast<const json&>(request)["id"].as_int();
            job_request = std::move(frame);
            frame.clear();
            job_data = std::move(data);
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
    // The session goes with its memory; the library of the engine stays until the process ends (engine_loader.h).
    engine.destroy(session);
    return finish(code);
}
