// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_WINDOWS_MODEL_ICON_VIEW_H_
#define ALBIREO_TRAINING_WINDOWS_MODEL_ICON_VIEW_H_

#include <map>
#include <string>
#include "../../../albireo/common/json.h"

/*
    What the icon of the zone of notification shows, from what the service answers and from the progress
    that the installer of an update writes; the window of the component tells the same update in its own words.
    Nothing here reads a file, a process or the clock, so that every rule is tested on any system.
*/

namespace albireo
{
namespace training
{
namespace window_model
{
    enum class icon_frame { rest, busy, off, update };

    struct icon_view
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The icon at one reading: the frame it shows, or the two frames it shows in turn when it
                blinks (600 ms each, while Windows plays its animations); the state its tooltip names under
                the product and its version, as a key of the texts of the window, with the version, the step
                and the percentage that text names; the update the menu offers to install; and what the last
                check of the updates says under the entry "Check for updates".
        !*/
        icon_frame first = icon_frame::off;
        icon_frame second = icon_frame::off;
        bool blink = false;
        // "tip_absent", "tip_installing", "update_installing", "disabled", "computing", "tip_master", "tip_waiting".
        std::string state;
        std::string version;        // the version an installation under way installs
        std::string step;           // its step: "stop", "copy", "configure" or "start", while the service is away
        int percent = -1;           // the share of the copy of the programs, 0 to 100, -1 for the other steps
        std::string ready;          // the version of an update ready to install, which the menu offers
        bool ready_automatic = false;   // it installs at the next start of the service, from the menu alone otherwise
        // The version of an update in place cut before its end, which a start of the service through the installer
        // of its folder settles (0.9.0); empty for none.
        std::string update_cut;
        // What the last check says: "off" (the component holds no key of its feed: no entry), empty (nothing to
        // say), "checking", "up_to_date", "waits_for_albireo", "unreachable" (website out of reach),
        // "not_published" (the update is not online yet), "download" (its download failed), "metered" (its
        // download waits for a connection that is not metered) or "failed"; check_error is its whole text.
        std::string check;
        std::string check_error;
        // With "metered", the version the feed announces, which the menu offers an administrator to download at
        // once over that connection.
        std::string download;
        /*
            The menu Accelerator (D16, D17): the choice of the settings, "auto", "cpu", "cpu-avx2", "cuda" or
            "openvino", empty while the service gives none, which leaves the menu grayed; the engine the worker
            computes with, or else the one it would start with, engine_running telling which, empty when no engine
            runs on the computer; and, for each engine that cannot run, why: "processor" (the processor lacks its
            instructions), "missing" (not installed), "device" (no device of the engine on the computer), "retry"
            (set aside for a while, tried again within retry_minutes, rounded up, one at least) or "failed" (set aside
            for another reason until a restart or another choice).
        */
        std::string accelerator;
        std::string engine;
        bool engine_running = false;
        std::map<std::string, std::string> engine_problems;
        std::map<std::string, long long> retry_minutes;
    };

    // The key of the name of an engine in the table of the texts: "accel_cpu", "accel_cpu_avx2", "accel_cuda" or
    // "accel_openvino", the last for any other variant.
    const char* engine_text(const std::string& variant);

    /*!
        ensures
            - Returns what the icon shows. status is what the service answered, null while it does not answer;
              progress is the progress of an update that the installer writes (setup-progress.json of the data
              folder), null without it; now is the time of the clock in seconds since 1970, and installer_runs
              whether the process that progress names still runs.
            - While the service does not answer, or answers without the state of the computation as it does while
              it starts, an update under way, a progress that changed within the last ten minutes, or whose
              installer runs and started within the last hour, shows the frames off and at rest in turn and names
              its version, its step and, for the copy, its percentage ("tip_installing"); otherwise the frame off
              ("tip_absent"), for which the window warns.
            - While the service answers, an update that installs shows the frames off and at rest in turn
              ("update_installing"); the component off shows the frame off ("disabled"); computing, or leading a
              session, the frame at rest and the busy frame in turn ("computing", "tip_master"); otherwise the
              frame at rest ("tip_waiting"). An update ready to install marks the frame at rest, and the frame off
              of the component off.
            - The accelerator comes from status["accelerator"] (engines_status() of the service), each value out of
              its choices ignored, as if absent; the seconds before an engine set aside is tried again come from
              status["engine_retry"], by variant (0.10.0).
            - A version, a step or a time out of their form is ignored, as if absent.
    !*/
    icon_view view_of_icon(const json& status, const json& progress, long long now, bool installer_runs);

    // Whether v is a version as the component writes them: digits and dots, 32 characters at most.
    bool plain_version(const std::string& v);
}
}
}

#endif // ALBIREO_TRAINING_WINDOWS_MODEL_ICON_VIEW_H_
