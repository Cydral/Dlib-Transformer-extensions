// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#if !defined(_WIN32_WINNT)
#define _WIN32_WINNT 0x0A00
#endif

#include <dlib/external/httplib/httplib.h>

#include "albireo_request.h"

#include <windows.h>

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

#include "../../albireo/common/platform.h"

namespace albireo
{
namespace training
{
    bool albireo_link::installed()
    {
        std::wstring raw(32767, L'\0');
        DWORD size = static_cast<DWORD>(raw.size() * sizeof(wchar_t));
        if (RegGetValueW(HKEY_LOCAL_MACHINE, L"Software\\Albireo", L"DataDir", RRF_RT_REG_SZ | RRF_SUBKEY_WOW6464KEY,
                nullptr, &raw[0], &size) != ERROR_SUCCESS)
            return false;
        return raw[0] != L'\0';
    }

    bool albireo_link::trusted(std::string& why) const
    {
        const std::string dir = data_dir();
        if (!installed() || dir.empty())
        {
            why = "Albireo is not installed";
            return false;
        }
        const std::string certificates = join_path(dir, "certificates");
        const std::string settings = join_path(dir, "settings.json");
        if (!folder_admin_only(dir) || !folder_admin_only(certificates) ||
            !owned_by_system(join_path(certificates, "albireo-authority.crt")) ||
            !owned_by_system(join_path(dir, "admin.token")) || (file_exists(settings) && !owned_by_system(settings)))
        {
            why = "the data folder of Albireo is not protected";
            return false;
        }
        return true;
    }

    bool albireo_link::get(const std::string& path, json& out, std::string& error, int timeout_seconds) const
    {
        out = json();
        return trusted(error) && service_client::get(path, out, error, timeout_seconds);
    }

    bool albireo_link::send(const char* method, const std::string& path, const json& body, json& out,
        std::string& error, int timeout_seconds) const
    {
        out = json();
        return trusted(error) && service_client::send(method, path, body, out, error, timeout_seconds);
    }

    bool albireo_link::poll(const std::string& path, json& out, std::string& error, int timeout_seconds) const
    {
        out = json();
        return trusted(error) && service_client::poll(path, out, error, timeout_seconds);
    }

    bool albireo_link::upload(const std::string& path, const std::string& file,
        const std::function<bool(uint64_t, uint64_t)>& progress, json& out, std::string& error) const
    {
        out = json();
        return trusted(error) && service_client::upload(path, file, progress, out, error);
    }

    bool send_stoppable(const albireo_link& albireo, const std::string& path, const json& body, json& out,
        std::string& error, int timeout_seconds, const std::function<bool()>& stopped, const char* method)
    {
        out = json();
        if (stopped && stopped())
        {
            error = "stopped";
            return false;
        }
        if (!albireo.trusted(error))
            return false;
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
        /*
            The answer is read within its bound as it arrives (16 MiB, far beyond an answer at the bound of tokens a
            teacher receives), never buffered beyond it (0.2.0).
        */
        const size_t max_answer = 16u << 20;
        std::string answer;
        bool too_large = false;
        httplib::Request req;
        req.method = method ? method : "POST";
        req.path = path;
        req.headers = {{"X-Albireo-Admin", token}, {"Content-Type", "application/json"}};
        req.body = body.dump();
        req.content_receiver = [&answer, &too_large, max_answer](const char* data, size_t length, uint64_t,
                                                                 uint64_t) {
            if (answer.size() + length > max_answer)
            {
                too_large = true;
                return false;
            }
            answer.append(data, length);
            return true;
        };
        httplib::Result r = client.send(req);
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
        if (too_large)
        {
            error = "the answer of Albireo exceeds its bound";
            return false;
        }
        if (!r)
        {
            error = stopped_here ? std::string("stopped") : httplib::to_string(r.error());
            return false;
        }
        out = json::parse_or_null(answer);
        if (r->status >= 400)
        {
            // Read through a constant view: the other operator[] would turn an answer without a body into an object.
            const json& e = static_cast<const json&>(out)["error"];
            error = e.is_string() ? e.as_string() : e["message"].is_string() ? e["message"].as_string() :
                "status " + std::to_string(r->status);
            return false;
        }
        return true;
    }
}
}
