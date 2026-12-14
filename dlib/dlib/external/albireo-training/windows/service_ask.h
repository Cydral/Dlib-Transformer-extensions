// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_WINDOWS_SERVICE_ASK_H_
#define ALBIREO_TRAINING_WINDOWS_SERVICE_ASK_H_

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <system_error>
#include <thread>

#include "../../albireo/common/json.h"
#include "../core/channel.h"
#include "service_pipe.h"

/*
    One request to the service and its answer, for the icon and the window: a frame of JSON on an instance of the
    pipe of the service, whose server is checked to be the service (service_pipe.h). The window lets the service act
    as its account for an export and for the staging of an export or of a new session for an administrator (D21):
    the service writes the files of the export, and reads the export a session takes up, as that account. A staged
    export, which the elevated program sends, names its change, and the service writes it as the account that
    staged it: that program lends nothing.
*/

namespace albireo
{
namespace training
{
namespace win
{
    inline bool ask_service(const json& request, json& reply)
    {
        const std::string& type = request["type"].as_string();
        const std::string& action = request["action"].as_string();
        const bool export_request = (type == "master_export" && !request.contains("staged")) ||
            (type == "stage" && (action == "export" || action == "create"));
        HANDLE pipe = open_service_pipe(L"\\\\.\\pipe\\albireo-training", GENERIC_READ | GENERIC_WRITE,
            export_request);
        if (pipe == INVALID_HANDLE_VALUE)
            return false;
        channel ch = handle_channel(pipe, pipe, 1 << 20);
        std::string frame;
        const bool ok = ch.send(request.dump()) && ch.receive(frame);
        CloseHandle(pipe);
        if (!ok)
            return false;
        reply = json::parse_or_null(frame);
        return reply.is_object();
    }

    /*
        Runs ask(), a request to the service made on the calling thread, within seconds (0.10.0): a service that
        accepts the connection and does not answer has the reads and writes of that thread cancelled
        (CancelSynchronousIo), again every fifth of a second until ask() returns, which then fails. For a thread that
        must stay responsive, the one of the icon or of an installer. A request that cannot be bounded, its watcher
        not started, is not made; one that throws fails, its watcher ended first.
    */
    template <typename asking>
    inline bool within_seconds(int seconds, asking ask)
    {
        // What the watcher shares with the calling thread, which ends the watcher whatever way ask() returns.
        struct watch
        {
            HANDLE self = nullptr;
            std::mutex m;
            std::condition_variable cv;
            bool done = false;
            std::thread watcher;

            ~watch()
            {
                {
                    std::lock_guard<std::mutex> lock(m);
                    done = true;
                }
                cv.notify_all();
                if (watcher.joinable())
                    watcher.join();
                if (self)
                    CloseHandle(self);
            }
        } w;
        if (!DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &w.self, 0, FALSE,
                DUPLICATE_SAME_ACCESS))
        {
            w.self = nullptr;
            return false;
        }
        try
        {
            w.watcher = std::thread([&w, seconds] {
                std::unique_lock<std::mutex> lock(w.m);
                if (w.cv.wait_for(lock, std::chrono::seconds(seconds), [&] { return w.done; }))
                    return;
                while (!w.done)
                {
                    CancelSynchronousIo(w.self);
                    w.cv.wait_for(lock, std::chrono::milliseconds(200), [&] { return w.done; });
                }
            });
        }
        catch (const std::system_error&)
        {
            return false;
        }
        try
        {
            return ask();
        }
        catch (const std::exception&)
        {
            return false;
        }
    }

    // ask_service() within seconds (within_seconds()).
    inline bool ask_service_within(const json& request, json& reply, int seconds)
    {
        return within_seconds(seconds, [&] { return ask_service(request, reply); });
    }
}
}
}

#endif // ALBIREO_TRAINING_WINDOWS_SERVICE_ASK_H_
