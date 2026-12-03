// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "updater.h"

#include "../../albireo/common/platform.h"
#include "../../albireo/host/http_fetch.h"
#include "../common/version.h"
#include "../core/feed.h"

#if defined(_WIN32)
#include <windows.h>
#endif

namespace albireo
{
namespace training
{
    namespace
    {
        bool plain_version(const std::string& v)
        {
            return !v.empty() && v.size() <= 32 && v.find_first_not_of("0123456789.") == std::string::npos;
        }

        std::string trimmed(std::string s)
        {
            while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' '))
                s.pop_back();
            return s;
        }

        // The installers the component takes: an update is never larger.
        const uint64_t max_installer_bytes = 512u << 20;
    }

    training_updater::training_updater(const std::string& distribution_url, const std::string& updates_dir,
        std::function<std::string()> albireo_version)
        : url_(distribution_url), dir_(updates_dir), albireo_version_(std::move(albireo_version))
    {
    }

    training_updater::~training_updater()
    {
        cancel();
    }

    void training_updater::check_async()
    {
        bool idle = false;
        if (cancelled_ || !busy_.compare_exchange_strong(idle, true))
            return;
        if (thread_.joinable())
            thread_.join();
        thread_ = std::thread([this] {
            check();
            busy_ = false;
        });
    }

    void training_updater::cancel()
    {
        cancelled_ = true;
        if (thread_.joinable())
            thread_.join();
    }

    json training_updater::status() const
    {
        std::lock_guard<std::mutex> lock(m_);
        json s = json::object();
        s["state"] = state_;
        s["version"] = ALBIREO_TRAINING_VERSION;
        if (!available_.empty())
            s["available"] = available_;
        if (!error_.empty())
            s["error"] = error_;
        s["notes"] = notes_;
        s["checked_at"] = checked_at_;
        return s;
    }

    void training_updater::set_state(const std::string& state, const std::string& error)
    {
        std::lock_guard<std::mutex> lock(m_);
        state_ = state;
        error_ = error;
        if (state != "checking" && state != "downloading")
            checked_at_ = static_cast<long long>(now_unix());
    }

    std::string training_updater::installer_path(const std::string& version) const
    {
        return join_path(dir_, "albireo-training-setup-" + version + ".exe");
    }

    void training_updater::check()
    {
        set_state("checking");
        std::string body, signature, error;
        if (!http_get(url_ + "/feed.json", body, error, 1u << 20) ||
                !http_get(url_ + "/feed.json.sig", signature, error, 4096))
        {
            set_state("error", "the feed of the updates cannot be read: " + without_queries(error));
            return;
        }
        signature = trimmed(signature);
        feed_entry e;
        if (!read_feed(body, signature, training_feed_public_key_pem, e, error))
        {
            set_state("error", error);
            return;
        }
        const update_verdict verdict = judge_update(e, ALBIREO_TRAINING_VERSION,
            albireo_version_ ? albireo_version_() : std::string(), ALBIREO_TRAINING_INTEGRATION);
        {
            std::lock_guard<std::mutex> lock(m_);
            available_ = e.version;
            notes_ = e.notes.is_object() ? e.notes : json::object();
        }
        if (verdict == update_verdict::up_to_date)
            return set_state("up_to_date");
        if (verdict == update_verdict::waits_for_albireo)
            return set_state("waits_for_albireo");
        if (!plain_version(e.version) || e.size > max_installer_bytes)
            return set_state("error", "the feed names a version or a size out of their bounds");
        const std::string path = installer_path(e.version);
        if (!installer_matches(path, e))
        {
            set_state("downloading");
            std::string installer;
            if (cancelled_ || !http_get(url_ + "/" + e.file, installer, error, static_cast<size_t>(e.size) + 1, 20,
                    1800) || installer.size() != e.size)
                return set_state("error", "the installer cannot be downloaded: " + without_queries(error));
            if (!make_dirs(dir_) || !write_file_atomic(path, installer))
                return set_state("error", "the installer cannot be written in the updates folder");
        }
        if (!installer_matches(path, e))
        {
            remove_file(path);
            return set_state("error", "the installer does not match the signed feed");
        }
        // The update staged before goes; the signed feed of this one stays beside its installer for apply().
        std::string text;
        if (read_file(join_path(dir_, "staged.json"), text, 4096))
        {
            const std::string former = json::parse_or_null(text)["version"].as_string();
            if (plain_version(former) && former != e.version)
            {
                remove_file(installer_path(former));
                remove_file(join_path(dir_, "feed-" + former + ".json"));
                remove_file(join_path(dir_, "feed-" + former + ".json.sig"));
            }
        }
        json staged = json::object();
        staged["version"] = e.version;
        if (!write_file_atomic(join_path(dir_, "feed-" + e.version + ".json"), body) ||
                !write_file_atomic(join_path(dir_, "feed-" + e.version + ".json.sig"), signature) ||
                !write_file_atomic(join_path(dir_, "staged.json"), staged.dump()))
            return set_state("error", "the staged update cannot be written in the updates folder");
        set_state("ready");
    }

    bool training_updater::apply(std::string& error)
    {
        std::string text, body, signature;
        const std::string version = read_file(join_path(dir_, "staged.json"), text, 4096) ?
            json::parse_or_null(text)["version"].as_string() : std::string();
        if (!plain_version(version))
        {
            error = "no update is ready";
            return false;
        }
        // The installer is checked against the signed feed that announced it, once more, right before it starts.
        feed_entry e;
        if (!read_file(join_path(dir_, "feed-" + version + ".json"), body, 1u << 20) ||
                !read_file(join_path(dir_, "feed-" + version + ".json.sig"), signature, 4096) ||
                !read_feed(body, signature, training_feed_public_key_pem, e, error) || e.version != version)
        {
            if (error.empty())
                error = "the feed of the staged update cannot be read";
            remove_file(join_path(dir_, "staged.json"));
            return false;
        }
        const std::string path = installer_path(version);
#if defined(_WIN32)
        // Held open and shared for reading only from its check to the start of its process.
        const HANDLE held = CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL, nullptr);
        if (held == INVALID_HANDLE_VALUE || !installer_matches(path, e))
        {
            if (held != INVALID_HANDLE_VALUE)
                CloseHandle(held);
            error = "the installer of version " + version + " does not match its signed feed";
            remove_file(join_path(dir_, "staged.json"));
            return false;
        }
        // Detached from the service, which the installer stops and starts again.
        std::wstring command = L"\"" + widen(path) + L"\" /update /silent";
        STARTUPINFOW si = {};
        si.cb = sizeof(si);
        PROCESS_INFORMATION pi = {};
        const bool started = CreateProcessW(nullptr, &command[0], nullptr, nullptr, FALSE,
                DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB, nullptr, nullptr, &si, &pi) ||
            CreateProcessW(nullptr, &command[0], nullptr, nullptr, FALSE, DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP,
                nullptr, nullptr, &si, &pi);
        const DWORD failure = started ? 0 : GetLastError();
        CloseHandle(held);
        if (!started)
        {
            error = "the installer cannot start (error " + std::to_string(failure) + ")";
            return false;
        }
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        // An installer that fails is not started again at every request.
        remove_file(join_path(dir_, "staged.json"));
        return true;
#else
        (void)path;
        error = "the updates are installed by the installer of Windows";
        return false;
#endif
    }

}
}
