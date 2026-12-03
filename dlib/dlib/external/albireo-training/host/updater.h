// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_HOST_UPDATER_H_
#define ALBIREO_TRAINING_HOST_UPDATER_H_

#include <atomic>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

#include "../../albireo/common/json.h"

namespace albireo
{
namespace training
{

    class training_updater
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The updates of the component. The feed (feed.json and its detached signature
                feed.json.sig, core/feed.h) is read from the folder of the distribution, its
                signature checked with the key built into the component; a feed older than one
                already read, by its version or the time it holds until, is refused, so that a copy
                replayed stages nothing (the newest feed read is kept beside the updates folder). A
                feed that announces a newer version has its installer downloaded into the updates
                folder, checked whole against the size and the SHA-256 the feed gives, and kept under
                the name of its version with the signed feed beside it, which staged.json names.
                apply() reads that feed again, judges the update again against the version of
                Albireo in place, holds the installer open and shared for reading only, checks it
                once more and starts it in its update mode, detached from the service, which the
                installer stops and starts again. The addresses of the distribution appear in no
                answer.

                The folder keeps the files of one version, the newest staged: a feed that announces
                an older version later leaves it in place. A version staged that is not newer than
                the component goes at the start with every other file of the folder. An installation
                is under way while its process runs, which staged.json names, so that a start of the
                service meanwhile starts no other; a process that ended with the component as it was
                is an installation that did not complete, told apart from the state of the checks
                until the next installation or a newer version staged.

                status() gives the state ("off" while the component holds no key of its feed, "idle",
                "checking", "up_to_date", "downloading", "ready", "waits_for_albireo", "installing"
                or "error"), the version in place, the version the feed announces, the version
                staged when it is ready to install, the version installing, the last error of the
                checks and the installation that did not complete ("install_error").

            THREAD SAFETY
                One thread checks at a time. An installation waits for no download: it is refused
                while the folder is written.
        !*/
    public:
        // newest_path: where the newest feed read is kept, outside the updates folder.
        training_updater(const std::string& distribution_url, const std::string& updates_dir,
            const std::string& newest_path, std::function<std::string()> albireo_version);
        ~training_updater();
        training_updater(const training_updater&) = delete;
        training_updater& operator=(const training_updater&) = delete;

        // Checks the feed and downloads its installer on a thread of its own; a check under way is left alone.
        void check_async();
        // Ends a check under way and refuses the next ones: the service stops, or its data is purged.
        void cancel();
        // Ends the checks and removes the updates folder and the newest feed read: the component is uninstalled.
        void purge();
        json status();

        // Starts the installer of the update staged, when it is the version named; false with the reason otherwise.
        bool apply(const std::string& version, std::string& error);

    private:
        void check();
        void set_state(const std::string& state, const std::string& error = std::string());
        // Whether the process of an installation runs; an installation that ended is told as one that did not
        // complete. m_ held.
        bool installing();
        std::string installer_path(const std::string& version) const;
        bool write_staged(const json& staged) const;
        // Empties the folder; stage_m_ held.
        void drop_staged();

        const std::string url_, dir_, newest_path_;
        std::function<std::string()> albireo_version_;
        std::mutex m_;                    // the state below
        std::mutex thread_m_;             // thread_ and busy_
        std::mutex cancel_m_;             // one cancellation at a time, each waiting for the end of the thread
        std::mutex stage_m_;              // the files of the folder
        std::thread thread_;
        bool busy_ = false;
        std::atomic<bool> cancelled_{false};
        std::string state_ = "idle", available_, staged_, error_;
        bool staged_ready_ = false;       // the version staged judged newer and fit for the Albireo in place
        std::string install_error_;       // the installation that did not complete, apart from the checks
        long long checked_at_ = 0;
        std::string newest_version_;      // the newest feed read: its version and the time it holds until
        long long newest_expires_ = 0;
        // The installation under way: its version, its process (a handle while this service started it) and the
        // identifier and the time of creation of that process.
        std::string installing_version_;
        void* installer_ = nullptr;
        unsigned long installer_pid_ = 0;
        unsigned long long installer_created_ = 0;
    };

}
}

#endif // ALBIREO_TRAINING_HOST_UPDATER_H_
