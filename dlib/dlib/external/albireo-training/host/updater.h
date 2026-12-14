// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_HOST_UPDATER_H_
#define ALBIREO_TRAINING_HOST_UPDATER_H_

#include <algorithm>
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
                installer stops and starts again; apply_staged() does so at the start of the
                service for the version staged, unless an installation of it did not complete. The
                addresses of the distribution appear in no answer.

                The folder keeps the files of one version, the newest staged: a feed that announces
                an older version later leaves it in place. A version staged that is not newer than
                the component goes at the start with every other file of the folder. An installation
                is under way while its process runs, which staged.json names, so that a start of the
                service meanwhile starts no other; a process that ended with the component as it was
                is an installation that did not complete, told apart from the state of the checks
                until the next installation or a newer version staged.

                status() gives the state ("off" while the component holds no key of its feed, "idle",
                "checking", "up_to_date", "not_published" while the website holds no feed,
                "downloading", "ready", "waits_for_albireo", "installing" or "error"), the version
                in place, the version the feed announces, the version staged when it is ready to
                install and whether it installs without anyone ("automatic": false once an installation
                of it did not complete) with the time a check last judged it against the Albireo in
                place ("judged_at"), the version installing, the last
                error of the checks with its code ("unreachable": the feed cannot be read from the
                website; "not_published": the website does not hold the installer the feed names
                yet; "download": the installer cannot be downloaded whole; "metered": the installer
                waits for a connection that is not metered; "invalid": the feed or the version it
                names is refused; "write": the updates folder cannot be written), the time of the end
                of the last check and the installation that did not complete ("install_error").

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

        // Checks the feed and, when download holds, downloads its installer, on a thread of its own; false when a check
        // under way is left alone, or the checks were cancelled.
        bool check_async(bool download = true);
        // Ends a check under way and refuses the next ones: the service stops, or its data is purged.
        void cancel();
        // Ends the checks and removes the updates folder and the newest feed read: the component is uninstalled.
        void purge();
        json status();

        // Starts the installer of the update staged, when it is the version named; false with the reason otherwise.
        bool apply(const std::string& version, std::string& error);
        /*!
            ensures
                - Starts the installer of the version staged, as apply() does, at the start of the service or at
                  the moment staged_install_moment gives while it runs: the update is installed then without
                  anyone. Returns false, staging nothing else, when no version is ready, when an installation of
                  it runs or did not complete (the administrator installs it then from the menu of the icon, or a
                  later version replaces it), and when apply() refuses it, with its reason in error.
                - version receives the version started.
        !*/
        bool apply_staged(std::string& version, std::string& error);

    private:
        void check(bool download);
        void set_state(const std::string& state, const std::string& error = std::string(),
            const std::string& code = std::string());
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
        std::string state_ = "idle", available_, staged_, error_, code_;
        bool staged_ready_ = false;       // the version staged judged newer and fit for the Albireo in place
        std::string install_error_;       // the installation that did not complete, apart from the checks
        long long checked_at_ = 0;
        long long judged_at_ = 0;         // when a check last judged the version staged against the Albireo in place
        std::string newest_version_;      // the newest feed read: its version and the time it holds until
        long long newest_expires_ = 0;
        // The installation under way: its version, its process (a handle while this service started it) and the
        // identifier and the time of creation of that process.
        std::string installing_version_;
        void* installer_ = nullptr;
        unsigned long installer_pid_ = 0;
        unsigned long long installer_created_ = 0;
    };

    /*!
        ensures
            - Returns the minutes to wait before the next check of the updates after a check that could not read the
              website or found the installer it names missing ("unreachable", "not_published", "download"): a
              website out of reach for a while, a computer that wakes before its network, a publication under way.
              previous is the wait given after the failure before, 0 after a check that ended otherwise: 15 minutes
              after a first failure, twice previous after each further one, six hours at most.
    !*/
    inline int update_retry_minutes(int previous)
    {
        return previous > 0 ? std::min(2 * previous, 360) : 15;
    }

    class update_schedule
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                When the service reads the feed of the updates, in seconds of its clock: two minutes after its
                start, then six hours after each check, at once when a user asks. A check that could not read the
                website or found the installer missing ("unreachable", "not_published", "download") comes again
                after update_retry_minutes(), and any other end brings the waits back. No check starts on its own
                while the connection is metered: a check due waits until it is not, and the one a user asks meanwhile
                reads the feed without downloading an installer, which a check makes once the connection is free
                ("metered").
        !*/
    public:
        explicit update_schedule(double start) : next_(start + 120) {}

        // Whether a check starts at time now, asked by a user or due; download says whether it may download.
        bool due(double now, bool metered, bool asked, bool& download)
        {
            download = !metered;
            if (asked || (now >= next_ && !metered))
            {
                next_ = now + 6 * 3600;
                return true;
            }
            return false;
        }

        // The end of a check as the status of the updater gives it: the time it ended and the code of its failure.
        void ended(double now, long long checked_at, const std::string& code)
        {
            if (checked_at == last_ended_)
                return;
            last_ended_ = checked_at;
            if (code == "unreachable" || code == "not_published" || code == "download")
            {
                retry_ = update_retry_minutes(retry_);
                next_ = std::min(next_, now + 60.0 * retry_);
            }
            else if (code == "metered")
            {
                next_ = std::min(next_, now);
            }
            else if (checked_at > 0)
            {
                retry_ = 0;
            }
        }

        double next() const { return next_; }
        int retry_minutes() const { return retry_; }

    private:
        double next_;
        int retry_ = 0;
        long long last_ended_ = -1;
    };

    class staged_install_moment
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                When the service installs, while it runs, the version staged that it installs at its start
                (training_updater::apply_staged()): Windows may keep the service running for weeks, on a computer
                never stopped and on one whose fast startup resumes the service at each start of the computer in
                place of starting it again. The version installs at the first resume of the computer after it was
                staged, or once it waited a day, at the first moment the service could stop: no process of the
                worker runs, and no generation with Albireo, no reading of the documents and no operation of an
                administrator. Each of these occasions gives one attempt; after an attempt, the next one waits for
                another resume or another day, and after an attempt that the updater refused, for another day or
                for a resume once a check of the updates judged the version again since.
        !*/
    public:
        /*!
            ensures
                - Returns whether the service starts the installer of the version staged now, at time now in
                  seconds of its clock. version is the version staged that installs without anyone, empty
                  without one; resumed whether the computer resumed since the last call; quiet whether the
                  service could stop now; judged_at when a check of the updates last judged the version staged
                  against the Albireo in place, as the status of the updater gives it (judged_at).
                - A resume before the version was staged counts for nothing.
        !*/
        bool due(double now, const std::string& version, bool resumed, bool quiet, long long judged_at)
        {
            if (version != version_)
            {
                version_ = version;
                since_ = now;
                resumed_ = false;
                refused_ = false;
            }
            if (version_.empty())
                return false;
            if (refused_ && judged_at != attempt_judged_at_)
                refused_ = false;
            resumed_ = resumed_ || (resumed && !refused_);
            if (!quiet || (!resumed_ && now - since_ < 24 * 3600.0))
                return false;
            resumed_ = false;
            since_ = now;
            attempt_judged_at_ = judged_at;
            return true;
        }

        // The attempt due() gave last was refused by the updater: no resume gives another one until a check of the
        // updates judges the version again, a day still giving one.
        void refused() { refused_ = true; }

    private:
        std::string version_;
        double since_ = 0;
        bool resumed_ = false;
        bool refused_ = false;
        long long attempt_judged_at_ = 0;
    };

}
}

#endif // ALBIREO_TRAINING_HOST_UPDATER_H_
