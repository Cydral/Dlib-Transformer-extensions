// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "updater.h"

#include <chrono>
#include "../../albireo/common/platform.h"
#include "../../albireo/host/crypto.h"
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

        bool feed_key_set()
        {
            return training_feed_public_key_pem[0] != 0;
        }

        /*
            The installers the component takes: an executable of Windows holds less than 4 GiB, and an installer that
            carries the runtimes of the devices weighs a gigabyte (D17). make_feed.py refuses a larger one.
        */
        const uint64_t max_installer_bytes = (uint64_t(4) << 30) - 1;

#if defined(_WIN32)
        unsigned long long creation_time(HANDLE process)
        {
            FILETIME created, ended, kernel, user;
            if (!GetProcessTimes(process, &created, &ended, &kernel, &user))
                return 0;
            return static_cast<unsigned long long>(created.dwHighDateTime) << 32 | created.dwLowDateTime;
        }

        // Whether the process of that identifier, created at that time when it was known, still runs.
        bool still_runs(unsigned long pid, unsigned long long created)
        {
            const HANDLE p = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
            if (!p)
                return false;
            const bool runs = (created == 0 || creation_time(p) == created) &&
                              WaitForSingleObject(p, 0) == WAIT_TIMEOUT;
            CloseHandle(p);
            return runs;
        }
#endif
    }

    training_updater::training_updater(const std::string& distribution_url, const std::string& updates_dir,
        const std::string& newest_path, std::function<std::string()> albireo_version)
        : url_(distribution_url), dir_(updates_dir), newest_path_(newest_path),
          albireo_version_(std::move(albireo_version))
    {
        // A download that a stop or a crash cut leaves its file, which no download is writing now.
        remove_tree(dir_ + ".download");
        std::string text;
        const json staged = read_file(join_path(dir_, "staged.json"), text, 4096) ? json::parse_or_null(text) : json();
        const std::string version = staged["version"].as_string();
        if (plain_version(version) && compare_versions(version, ALBIREO_TRAINING_VERSION) > 0)
        {
            staged_ = version;
            staged_ready_ = true;
            if (staged.contains("process"))
            {
                // An installation started before this start of the service: under way while its process runs.
                installing_version_ = version;
                installer_pid_ = static_cast<unsigned long>(staged["process"].as_int(0));
                installer_created_ = static_cast<unsigned long long>(staged["created"].as_int(0));
                installing();
            }
        }
        else
        {
            // What an update installed since, or nothing staged: the folder leaves nothing behind.
            remove_tree(dir_);
        }
        text.clear();
        if (read_file(newest_path_, text, 4096))
        {
            const json newest = json::parse_or_null(text);
            if (plain_version(newest["version"].as_string()))
            {
                newest_version_ = newest["version"].as_string();
                newest_expires_ = newest["expires"].as_int(0);
            }
        }
        if (!feed_key_set())
            state_ = "off";
    }

    training_updater::~training_updater()
    {
        cancel();
#if defined(_WIN32)
        if (installer_)
            CloseHandle(static_cast<HANDLE>(installer_));
#endif
    }

    bool training_updater::check_async(bool download)
    {
        std::lock_guard<std::mutex> lock(thread_m_);
        if (cancelled_ || busy_)
            return false;
        // The thread before has left busy_ under this lock: it ends without waiting for anything more.
        if (thread_.joinable())
            thread_.join();
        busy_ = true;
        try
        {
            thread_ = std::thread([this, download] {
                try
                {
                    check(download);
                }
                catch (const std::exception& e)
                {
                    set_state("error", e.what());
                }
                std::lock_guard<std::mutex> done(thread_m_);
                busy_ = false;
            });
        }
        catch (const std::exception&)
        {
            busy_ = false;
            return false;
        }
        return true;
    }

    void training_updater::cancel()
    {
        cancelled_ = true;
        // A second cancellation waits for the end of the thread the first one joins.
        std::lock_guard<std::mutex> one(cancel_m_);
        std::thread ending;
        {
            std::lock_guard<std::mutex> lock(thread_m_);
            ending.swap(thread_);
        }
        // Joined outside the lock, which the thread takes once more as it ends.
        if (ending.joinable())
            ending.join();
    }

    void training_updater::purge()
    {
        cancel();
        std::lock_guard<std::mutex> stage(stage_m_);
        drop_staged();
        remove_tree(dir_ + ".download");
        remove_file(newest_path_);
        std::lock_guard<std::mutex> lock(m_);
        newest_version_.clear();
        newest_expires_ = 0;
        install_error_.clear();
    }

    bool training_updater::installing()
    {
        if (installing_version_.empty())
            return false;
        bool runs = false;
#if defined(_WIN32)
        if (installer_)
            runs = WaitForSingleObject(static_cast<HANDLE>(installer_), 0) == WAIT_TIMEOUT;
        else
            runs = installer_pid_ != 0 && still_runs(installer_pid_, installer_created_);
        if (!runs && installer_)
        {
            CloseHandle(static_cast<HANDLE>(installer_));
            installer_ = nullptr;
        }
#endif
        if (runs)
            return true;
        // The installer ended, and this service still runs the version it had: the installation did not complete.
        install_error_ = "the installation of version " + installing_version_ + " did not complete";
        installing_version_.clear();
        installer_pid_ = 0;
        installer_created_ = 0;
        return false;
    }

    json training_updater::status()
    {
        std::lock_guard<std::mutex> lock(m_);
        const bool under_way = installing();
        json s = json::object();
        s["state"] = under_way ? std::string("installing") : state_;
        if (!under_way && !error_.empty())
        {
            s["error"] = error_;
            s["code"] = code_;
        }
        s["version"] = ALBIREO_TRAINING_VERSION;
        if (!available_.empty())
            s["available"] = available_;
        if (under_way)
            s["installing"] = installing_version_;
        else if (!staged_.empty() && staged_ready_)
        {
            s["staged"] = staged_;
            // The version installs without anyone, unless an installation of it did not complete.
            s["automatic"] = install_error_.empty();
            s["judged_at"] = judged_at_;
        }
        if (!install_error_.empty())
            s["install_error"] = install_error_;
        s["checked_at"] = checked_at_;
        return s;
    }

    void training_updater::set_state(const std::string& state, const std::string& error, const std::string& code)
    {
        std::lock_guard<std::mutex> lock(m_);
        // The installation under way stays the state told until it ends the service.
        if (installing())
            return;
        state_ = state;
        error_ = error;
        code_ = error.empty() ? std::string() : code.empty() ? std::string("invalid") : code;
        if (state != "checking" && state != "downloading")
            checked_at_ = static_cast<long long>(now_unix());
    }

    std::string training_updater::installer_path(const std::string& version) const
    {
        return join_path(dir_, "albireo-training-setup-" + version + ".exe");
    }

    bool training_updater::write_staged(const json& staged) const
    {
        return write_file_atomic(join_path(dir_, "staged.json"), staged.dump());
    }

    void training_updater::drop_staged()
    {
        {
            std::lock_guard<std::mutex> lock(m_);
            staged_.clear();
            staged_ready_ = false;
        }
        remove_tree(dir_);
    }

    void training_updater::check(bool download)
    {
        std::string staged;
        {
            std::lock_guard<std::mutex> lock(m_);
            if (installing())
                return;
            staged = staged_;
        }
        // Without the key of the feed nothing could verify: nothing is fetched.
        if (!feed_key_set())
            return set_state("off");
        // An installer an update ran from, which its folder could not remove while it ran, goes now.
        if (staged.empty())
        {
            std::lock_guard<std::mutex> stage(stage_m_);
            remove_tree(dir_);
        }
        set_state("checking");
        std::string body, signature, error;
        http_answer answer;
        if (!http_get(url_ + "/feed.json", body, error, 1u << 20, 20, 120, &answer) ||
                !http_get(url_ + "/feed.json.sig", signature, error, 4096, 20, 120, &answer))
        {
            // A website that holds no feed, its own answer, publishes no version yet: nothing is wrong here.
            if (answer.status == 404 && !answer.redirected)
                return set_state("not_published");
            return set_state("error", "the feed of the updates cannot be read: " + without_queries(error),
                "unreachable");
        }
        signature = trimmed(signature);
        feed_entry e;
        if (!read_feed(body, signature, training_feed_public_key_pem, e, error))
            return set_state("error", error);
        // A feed older than one already read, by its version or the time it holds until, is a copy replayed.
        {
            std::unique_lock<std::mutex> lock(m_);
            const int order = newest_version_.empty() ? 1 : compare_versions(e.version, newest_version_);
            if (order < 0 || (order == 0 && e.expires < newest_expires_))
            {
                lock.unlock();
                return set_state("error", "the feed served is older than one already read");
            }
            newest_version_ = e.version;
            newest_expires_ = e.expires;
            available_ = e.version;
        }
        json newest = json::object();
        newest["version"] = e.version;
        newest["expires"] = e.expires;
        write_file_atomic(newest_path_, newest.dump());
        const std::string albireo = albireo_version_ ? albireo_version_() : std::string();
        const update_verdict verdict = judge_update(e, ALBIREO_TRAINING_VERSION, albireo, ALBIREO_TRAINING_INTEGRATION);
        // The version staged, judged again against the Albireo in place from its own signed feed.
        bool staged_fits = false;
        if (!staged.empty())
        {
            if (staged == e.version)
            {
                staged_fits = verdict == update_verdict::newer;
            }
            else
            {
                std::string staged_body, staged_signature, unused;
                feed_entry held;
                staged_fits = read_file(join_path(dir_, "feed-" + staged + ".json"), staged_body, 1u << 20) &&
                    read_file(join_path(dir_, "feed-" + staged + ".json.sig"), staged_signature, 4096) &&
                    read_feed(staged_body, staged_signature, training_feed_public_key_pem, held, unused) &&
                    held.version == staged && judge_update(held, ALBIREO_TRAINING_VERSION, albireo,
                    ALBIREO_TRAINING_INTEGRATION) == update_verdict::newer;
            }
            std::lock_guard<std::mutex> lock(m_);
            staged_ready_ = staged_fits;
            judged_at_ = static_cast<long long>(now_unix());
        }
        const bool newer_than_staged = staged.empty() || compare_versions(e.version, staged) > 0;
        if (verdict != update_verdict::newer || (!newer_than_staged && e.version != staged))
            return set_state(staged_fits ? "ready" : verdict == update_verdict::up_to_date && staged.empty() ?
                "up_to_date" : "waits_for_albireo");
        if (!plain_version(e.version) || e.size > max_installer_bytes)
            return set_state("error", "the feed names a version or a size out of their bounds", "invalid");
        const std::string path = installer_path(e.version);
        std::lock_guard<std::mutex> stage(stage_m_);
        {
            std::lock_guard<std::mutex> lock(m_);
            if (installing())
                return;
        }
        // The version staged already, whose installer still matches: nothing is written again, and an installation
        // of it that did not complete stays told.
        if (e.version == staged && installer_matches(path, e))
            return set_state("ready");
        if (!download)
            return set_state("error", "the connection is metered: the installer of version " + e.version +
                " downloads once it is not", "metered");
        set_state("downloading");
        answer = http_answer();
        /*
            The installer goes to a file as it arrives, in a folder beside the updates folder, which keeps the version
            it stages until the new one is whole, its size bounded by the feed and its hash computed on the way: an
            installer that carries the runtimes of the devices weighs a gigabyte, which never lies whole in memory.
            A download takes half an hour, and as long again for each 128 KiB a second its size asks.
        */
        const std::string downloads = dir_ + ".download";
        const std::string partial = join_path(downloads, "installer.partial");
        remove_tree(downloads);
#if defined(_WIN32)
        // The volume of the data folder keeps a gigabyte free besides the installer, for the other programs.
        ULARGE_INTEGER available = {};
        if (GetDiskFreeSpaceExW(widen(parent_path(dir_)).c_str(), &available, nullptr, nullptr) &&
                available.QuadPart < e.size + (1ull << 30))
            return set_state("error", "the volume of the data folder lacks room for the installer of version " +
                e.version, "write");
#endif
        new_file out;
        if (!make_dirs(downloads) || !out.create(partial))
        {
            remove_tree(downloads);
            return set_state("error", "the update cannot be written in the updates folder", "write");
        }
        sha256_stream digest;
        uint64_t received = 0;
        bool written = true;
        const auto allowed = std::chrono::seconds(1800 + static_cast<long long>(e.size / (128u << 10)));
        const auto started = std::chrono::steady_clock::now();
        const auto receive = [&](const char* data, size_t n) {
            if (cancelled_ || n > e.size - received || std::chrono::steady_clock::now() - started > allowed)
                return false;
            digest.update(data, n);
            received += n;
            written = out.write(data, n);
            return written;
        };
        const bool fetched = !cancelled_ && http_get_range(url_ + "/" + e.file, 0, -1, receive, error, nullptr,
            &answer);
        const bool closed = out.close();
        if (!fetched || !written || !closed || received != e.size || digest.hex() != e.sha256)
        {
            remove_tree(downloads);
            if (!written || !closed)
                return set_state("error", "the update cannot be written in the updates folder", "write");
            // The feed may come online before the installer it names, while a publication copies them.
            if (!cancelled_ && answer.status == 404 && !answer.redirected)
                return set_state("error", "the installer of version " + e.version + " is not online yet",
                    "not_published");
            return set_state("error", "the installer cannot be downloaded whole: " + without_queries(error),
                "download");
        }
        // The folder keeps the files of the version it stages alone.
        drop_staged();
        json named = json::object();
        named["version"] = e.version;
        const bool moved = make_dirs(dir_) && rename_file(partial, path);
        remove_tree(downloads);
        if (!moved || !installer_matches(path, e) ||
                !write_file_atomic(join_path(dir_, "feed-" + e.version + ".json"), body) ||
                !write_file_atomic(join_path(dir_, "feed-" + e.version + ".json.sig"), signature) ||
                !write_staged(named))
        {
            drop_staged();
            return set_state("error", "the update cannot be written in the updates folder", "write");
        }
        {
            std::lock_guard<std::mutex> lock(m_);
            staged_ = e.version;
            staged_ready_ = true;
            judged_at_ = static_cast<long long>(now_unix());
            install_error_.clear();
        }
        set_state("ready");
    }

    bool training_updater::apply_staged(std::string& version, std::string& error)
    {
        {
            std::lock_guard<std::mutex> lock(m_);
            if (installing() || staged_.empty() || !staged_ready_ || !install_error_.empty())
                return false;
            version = staged_;
        }
        return apply(version, error);
    }

    bool training_updater::apply(const std::string& named, std::string& error)
    {
        // An installation waits for no download: it is refused while the folder is written.
        std::unique_lock<std::mutex> stage(stage_m_, std::try_to_lock);
        if (!stage.owns_lock())
        {
            error = "the updates folder is in use by a download or an installation: try again in a moment";
            return false;
        }
        std::string version;
        {
            std::lock_guard<std::mutex> lock(m_);
            if (installing())
            {
                error = "the installation of version " + installing_version_ + " is under way";
                return false;
            }
            version = staged_;
        }
        if (version.empty() || version != named)
        {
            error = "no update of version " + named + " is ready";
            return false;
        }
        // The installer is checked against the signed feed that announced it, once more, right before it starts,
        // and the update judged again: Albireo may have changed since.
        std::string body, signature;
        feed_entry e;
        if (!read_file(join_path(dir_, "feed-" + version + ".json"), body, 1u << 20) ||
                !read_file(join_path(dir_, "feed-" + version + ".json.sig"), signature, 4096) ||
                !read_feed(body, signature, training_feed_public_key_pem, e, error) || e.version != version)
        {
            error = "the feed of the staged update cannot be read" + (error.empty() ? std::string() : ": " + error);
            drop_staged();
            return false;
        }
        if (judge_update(e, ALBIREO_TRAINING_VERSION, albireo_version_ ? albireo_version_() : std::string(),
                ALBIREO_TRAINING_INTEGRATION) != update_verdict::newer)
        {
            error = "version " + version + " needs another version of Albireo than the one in place";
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
            drop_staged();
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
        // The process named in staged.json, so that a start of the service while it runs starts no other.
        const unsigned long long created = creation_time(pi.hProcess);
        json staged = json::object();
        staged["version"] = version;
        staged["started"] = static_cast<long long>(now_unix());
        staged["process"] = static_cast<long long>(pi.dwProcessId);
        staged["created"] = static_cast<long long>(created);
        write_staged(staged);
        std::lock_guard<std::mutex> lock(m_);
        if (installer_)
            CloseHandle(static_cast<HANDLE>(installer_));
        installer_ = pi.hProcess;
        installer_pid_ = pi.dwProcessId;
        installer_created_ = created;
        installing_version_ = version;
        install_error_.clear();
        return true;
#else
        (void)path;
        error = "the updates are installed by the installer of Windows";
        return false;
#endif
    }

}
}
