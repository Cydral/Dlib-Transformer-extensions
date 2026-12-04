// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.

#if !defined(_WIN32_WINNT)
#define _WIN32_WINNT 0x0A00
#endif

#include <dlib/external/httplib/httplib.h>

#include "albireo_request.h"

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

#include "../../albireo/common/platform.h"

namespace albireo
{
namespace training
{
    bool send_stoppable(const service_client& albireo, const std::string& path, const json& body, json& out,
        std::string& error, int timeout_seconds, const std::function<bool()>& stopped)
    {
        out = json();
        if (stopped && stopped())
        {
            error = "stopped";
            return false;
        }
        // The token of the data folder of Albireo, read at each request as service_client reads it.
        std::string token;
        if (!read_file(join_path(albireo.data_dir(), "admin.token"), token, 4096))
        {
            error = "the administration token of Albireo cannot be read";
            return false;
        }
        const size_t first = token.find_first_not_of(" \t\r\n");
        token = first == std::string::npos ? std::string() :
            token.substr(first, token.find_last_not_of(" \t\r\n") - first + 1);
        httplib::SSLClient client("localhost", albireo.port());
        client.set_ca_cert_path(join_path(join_path(albireo.data_dir(), "certificates"),
            "albireo-authority.crt").c_str());
        client.enable_server_certificate_verification(true);
        client.set_connection_timeout(3);
        client.set_read_timeout(timeout_seconds);
        client.set_write_timeout(timeout_seconds);
        client.set_keep_alive(false);
        // The watcher closes the connection as long as the stop holds, so that a request that starts meanwhile
        // ends as well.
        std::mutex m;
        std::condition_variable cv;
        bool done = false, cut = false;
        std::thread watcher;
        // The watcher ends and is joined whatever the request throws.
        struct ending
        {
            std::mutex& m;
            std::condition_variable& cv;
            bool& done;
            std::thread& watcher;
            ~ending()
            {
                {
                    std::lock_guard<std::mutex> lock(m);
                    done = true;
                }
                cv.notify_all();
                if (watcher.joinable())
                    watcher.join();
            }
        } ends{m, cv, done, watcher};
        watcher = std::thread([&] {
            std::unique_lock<std::mutex> lock(m);
            while (!done)
            {
                cv.wait_for(lock, std::chrono::milliseconds(250));
                if (done || !stopped)
                    continue;
                lock.unlock();
                const bool stop = stopped();
                if (stop)
                    client.stop();
                lock.lock();
                cut = cut || stop;
            }
        });
        const httplib::Headers headers = {{"X-Albireo-Admin", token}};
        httplib::Result r = client.Post(path, headers, body.dump(), "application/json");
        {
            std::lock_guard<std::mutex> lock(m);
            done = true;
        }
        cv.notify_all();
        watcher.join();
        bool stopped_here = false;
        {
            std::lock_guard<std::mutex> lock(m);
            stopped_here = cut;
        }
        // An answer read whole before the stop is kept.
        if (!r)
        {
            error = stopped_here ? std::string("stopped") : httplib::to_string(r.error());
            return false;
        }
        out = json::parse_or_null(r->body);
        if (r->status >= 400)
        {
            const json& e = out["error"];
            error = e.is_string() ? e.as_string() : e["message"].is_string() ? e["message"].as_string() :
                "status " + std::to_string(r->status);
            return false;
        }
        return true;
    }
}
}
