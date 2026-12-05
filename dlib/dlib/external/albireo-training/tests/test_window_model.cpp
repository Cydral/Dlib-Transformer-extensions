// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    Checks what the icon of the zone of notification shows (windows/model/icon_view.h):
        test_window_model
    The service away, an update under way names its version, its step and the share of its copy, the frames
    off and at rest in turn, while its installer runs or within ten minutes of its last change; a progress out
    of its form, too old or of another operation is ignored. The service answering, the component off, at
    work, leading a session or waiting shows its frames and its state, an update ready marks the frame at
    rest, an update that installs blinks, and the last check of the updates says its failure in its words.
*/

#include <cstdio>
#include <string>

#include "../windows/model/icon_view.h"

using namespace albireo;
using namespace albireo::training::window_model;

namespace
{
    int failures = 0;

    void check(bool ok, const std::string& what)
    {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
        if (!ok)
            ++failures;
    }

    json progress(const std::string& step, long long permille, long long at)
    {
        json p = json::object();
        p["operation"] = "update";
        p["version"] = "0.2.0";
        p["previous"] = "0.1.0";
        p["started"] = at - 30;
        p["time"] = at;
        p["step"] = step;
        p["permille"] = permille;
        p["pid"] = 4242;
        return p;
    }

    json service(bool enabled, bool compute)
    {
        json s = json::object();
        s["version"] = "0.1.0";
        s["enabled"] = enabled;
        s["compute"] = compute;
        json u = json::object();
        u["state"] = "up_to_date";
        u["version"] = "0.1.0";
        u["checked_at"] = 1000;
        s["update"] = u;
        return s;
    }

    void service_away()
    {
        const long long now = 1800000000;
        icon_view v = view_of_icon(json(), json(), now, false);
        check(v.first == icon_frame::off && v.second == icon_frame::off && !v.blink && v.state == "tip_absent",
            "the service away and no update: the frame off, which the window warns of");
        v = view_of_icon(json(), progress("copy", 415, now - 20), now, true);
        check(v.blink && v.first == icon_frame::off && v.second == icon_frame::rest && v.state == "tip_installing" &&
            v.version == "0.2.0" && v.step == "copy" && v.percent == 50,
            "an update under way blinks off and at rest, its version, its step and half of its copy named");
        v = view_of_icon(json(), progress("stop", 60, now - 500), now, false);
        check(v.state == "tip_installing" && v.step == "stop" && v.percent == -1,
            "its installer gone, a progress changed within ten minutes still counts, the stop without a share");
        v = view_of_icon(json(), progress("start", 780, now - 3000), now, true);
        check(v.state == "tip_installing" && v.step == "start",
            "an installer that runs and started within the hour counts whatever the age of its last change");
        v = view_of_icon(json(), progress("copy", 300, now - 4000), now, true);
        check(v.state == "tip_absent",
            "a progress whose installer started more than an hour ago is the service away, its process running or not");
        v = view_of_icon(json(), progress("configure", 740, now - 601), now, false);
        check(v.state == "tip_absent" && !v.blink,
            "a progress left ten minutes ago by an installer that ended is the service away");
        json other = progress("copy", 300, now);
        other["operation"] = "uninstall";
        check(view_of_icon(json(), other, now, true).state == "tip_absent", "another operation is no update");
        json wrong = progress("copy", 300, now);
        wrong["version"] = "0.2.0\n\x1b[2J";
        check(view_of_icon(json(), wrong, now, true).state == "tip_absent", "a version out of its form is ignored");
        wrong = progress("erase", 300, now);
        check(view_of_icon(json(), wrong, now, true).state == "tip_absent", "a step out of its form is ignored");
        wrong = progress("copy", 300, now + 3600);
        check(view_of_icon(json(), wrong, now, false).state == "tip_absent",
            "a time ahead of the clock by more than a minute is ignored");
        wrong = progress("copy", 5000, now);
        v = view_of_icon(json(), wrong, now, true);
        check(v.state == "tip_installing" && v.percent == -1, "a share out of its bounds is not named");
        json half = json::object();
        half["state"] = "up_to_date";
        check(view_of_icon(half, progress("copy", 300, now), now, true).state == "tip_installing",
            "an answer without the state of the computation, a service that starts, is the service away");
    }

    void service_answers()
    {
        const long long now = 1800000000;
        json s = service(false, false);
        icon_view v = view_of_icon(s, json(), now, false);
        check(v.first == icon_frame::off && !v.blink && v.state == "disabled" && v.check == "up_to_date",
            "the component off: the frame off");
        s = service(true, true);
        v = view_of_icon(s, json(), now, false);
        check(v.blink && v.first == icon_frame::rest && v.second == icon_frame::busy && v.state == "computing",
            "computing: the frames at rest and busy in turn");
        s = service(true, false);
        v = view_of_icon(s, json(), now, false);
        check(!v.blink && v.first == icon_frame::rest && v.state == "tip_waiting", "waiting: the frame at rest");
        json master = json::object();
        master["running"] = true;
        s["roles"] = json::object();
        s["roles"]["master"] = master;
        v = view_of_icon(s, json(), now, false);
        check(v.blink && v.second == icon_frame::busy && v.state == "tip_master", "leading a session blinks too");
        s["roles"]["master"]["ended"] = true;
        check(view_of_icon(s, json(), now, false).state == "tip_waiting", "a session ended leads nothing");

        s = service(true, false);
        s["update"]["state"] = "ready";
        s["update"]["staged"] = "0.2.0";
        s["update"]["automatic"] = true;
        v = view_of_icon(s, json(), now, false);
        check(v.first == icon_frame::update && v.ready == "0.2.0" && v.ready_automatic && v.check.empty(),
            "an update ready marks the frame at rest, installs at the next start, and the menu offers its version");
        s["update"]["automatic"] = false;
        check(!view_of_icon(s, json(), now, false).ready_automatic,
            "an update whose installation did not complete waits for the menu");
        s["update"]["automatic"] = true;
        s["enabled"] = false;
        check(view_of_icon(s, json(), now, false).first == icon_frame::update, "the component off too");
        s["enabled"] = true;
        s["compute"] = true;
        v = view_of_icon(s, json(), now, false);
        check(v.blink && v.first == icon_frame::update && v.second == icon_frame::busy,
            "computing, the marked frame and the busy frame in turn");
        s["update"]["installing"] = "0.2.0";
        v = view_of_icon(s, progress("stop", 60, now), now, true);
        check(v.blink && v.first == icon_frame::off && v.second == icon_frame::rest &&
            v.state == "update_installing" && v.version == "0.2.0" && v.ready.empty(),
            "an update that installs blinks off and at rest, and the menu offers nothing to install");
        s["update"]["installing"] = "0.2.0; del";
        check(view_of_icon(s, json(), now, false).state == "computing", "a version installing out of its form is none");
    }

    void checks_of_the_updates()
    {
        const long long now = 1800000000;
        json s = service(true, false);
        s["update"]["state"] = "error";
        s["update"]["code"] = "unreachable";
        s["update"]["error"] = "the feed of the updates cannot be read: no answer";
        icon_view v = view_of_icon(s, json(), now, false);
        check(v.check == "unreachable" && v.check_error == "the feed of the updates cannot be read: no answer",
            "a website out of reach is named, with its whole text");
        s["update"]["code"] = "not_published";
        check(view_of_icon(s, json(), now, false).check == "not_published", "an installer not online yet is named");
        s["update"]["code"] = "download";
        check(view_of_icon(s, json(), now, false).check == "download", "a download cut short is named");
        check(v.download.empty(), "a website out of reach offers no download");
        s["update"]["code"] = "metered";
        s["update"]["available"] = "0.2.1";
        v = view_of_icon(s, json(), now, false);
        check(v.check == "metered" && v.download == "0.2.1",
            "an installer that waits for a connection that is not metered is named, and offered to download");
        s["update"]["available"] = "0.2.1 & more";
        check(view_of_icon(s, json(), now, false).download.empty(), "a version out of its form is offered to none");
        s["update"]["code"] = "invalid";
        check(view_of_icon(s, json(), now, false).check == "failed", "a feed refused is a failed check");
        s["update"]["state"] = "checking";
        check(view_of_icon(s, json(), now, false).check == "checking", "a check under way");
        s["update"]["state"] = "downloading";
        check(view_of_icon(s, json(), now, false).check == "checking", "a download under way is the check");
        s["update"]["state"] = "not_published";
        check(view_of_icon(s, json(), now, false).check == "up_to_date",
            "a website that publishes no version yet leaves the computer up to date");
        s["update"]["state"] = "waits_for_albireo";
        check(view_of_icon(s, json(), now, false).check == "waits_for_albireo", "an update waiting for Albireo");
        s["update"]["state"] = "off";
        check(view_of_icon(s, json(), now, false).check == "off",
            "a component without the key of its feed offers no check");
        check(plain_version("1.10.2") && !plain_version("") && !plain_version("1.0-beta") &&
            !plain_version(std::string(33, '1')), "the versions keep their form");
    }
}

int main()
{
    try
    {
        service_away();
        service_answers();
        checks_of_the_updates();
    }
    catch (const std::exception& e)
    {
        std::printf("FAIL unexpected failure: %s\n", e.what());
        ++failures;
    }
    std::printf(failures ? "FAILED: %d failure(s)\n" : "PASSED: %d failure(s)\n", failures);
    return failures ? 1 : 0;
}
