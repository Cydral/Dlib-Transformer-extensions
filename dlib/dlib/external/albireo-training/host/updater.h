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
                signature checked with the key built into the component; a feed that announces a
                newer version has its installer downloaded into the updates folder, checked against
                the size and the SHA-256 the feed gives, and kept under the name of its version with
                the signed feed beside it, which staged.json names. apply() reads that feed again,
                holds the installer open and shared for reading only, checks it once more and starts
                it in its update mode, detached from the service, which the installer stops and
                starts again. The addresses of the distribution appear in no answer.

                status() gives the state ("idle", "checking", "up_to_date", "downloading", "ready",
                "waits_for_albireo" or "error"), the version in place, the version available, its
                notes in every language the feed gives and the last error.
        !*/
    public:
        training_updater(const std::string& distribution_url, const std::string& updates_dir,
            std::function<std::string()> albireo_version);
        ~training_updater();
        training_updater(const training_updater&) = delete;
        training_updater& operator=(const training_updater&) = delete;

        // Checks the feed and downloads its installer on a thread of its own; a check under way is left alone.
        void check_async();
        // Ends a check under way and refuses the next ones: the service stops.
        void cancel();
        json status() const;

        // Starts the installer of the update staged; false with the reason otherwise.
        bool apply(std::string& error);

    private:
        void check();
        void set_state(const std::string& state, const std::string& error = std::string());
        std::string installer_path(const std::string& version) const;

        const std::string url_, dir_;
        std::function<std::string()> albireo_version_;
        mutable std::mutex m_;
        std::thread thread_;
        std::atomic<bool> busy_{false}, cancelled_{false};
        std::string state_ = "idle", available_, error_;
        json notes_ = json::object();
        long long checked_at_ = 0;
    };

}
}

#endif // ALBIREO_TRAINING_HOST_UPDATER_H_
