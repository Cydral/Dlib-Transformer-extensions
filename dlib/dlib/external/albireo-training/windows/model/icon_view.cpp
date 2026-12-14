// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "icon_view.h"

#include <algorithm>

namespace albireo
{
namespace training
{
namespace window_model
{
    const char* engine_text(const std::string& variant)
    {
        return variant == "cpu" ? "accel_cpu" : variant == "cpu-avx2" ? "accel_cpu_avx2" : variant == "cuda" ?
            "accel_cuda" : "accel_openvino";
    }

    bool plain_version(const std::string& v)
    {
        return !v.empty() && v.size() <= 32 && v.find_first_not_of("0123456789.") == std::string::npos;
    }

    namespace
    {
        // A version of the answer of the service or of the progress, or empty when out of its form.
        std::string version_of(const json& v)
        {
            return v.is_string() && plain_version(v.as_string()) ? v.as_string() : std::string();
        }

        // What the last check of the updates says under the entry of the menu, from the state of the updater.
        void read_check(const json& update, icon_view& view)
        {
            const std::string state = update["state"].as_string();
            if (state == "off")
            {
                view.check = "off";
            }
            else if (state == "checking" || state == "downloading")
            {
                view.check = "checking";
            }
            else if (state == "up_to_date" || state == "not_published")
            {
                view.check = "up_to_date";
            }
            else if (state == "waits_for_albireo")
            {
                view.check = "waits_for_albireo";
            }
            else if (state == "error")
            {
                const std::string code = update["code"].as_string();
                view.check = code == "unreachable" || code == "not_published" || code == "download" ||
                    code == "metered" ? code : std::string("failed");
                view.check_error = update["error"].as_string();
                if (code == "metered")
                    view.download = version_of(update["available"]);
            }
        }
    }

    icon_view view_of_icon(const json& status, const json& progress, long long now, bool installer_runs)
    {
        icon_view view;
        if (!status.is_object() || !status.contains("compute"))
        {
            // The service away: an update under way says where it stands, the frames off and at rest in turn.
            const std::string version = version_of(progress["version"]);
            const std::string step = progress["step"].as_string();
            const long long at = progress["time"].as_int(-1), started = progress["started"].as_int(-1);
            const bool known_step = step == "stop" || step == "copy" || step == "configure" || step == "start";
            // A progress changed within ten minutes, or whose installer runs and started within the hour: a progress
            // left by a process that ended long ago, whose identifier another process took, stays out.
            const bool under_way = progress["operation"].as_string() == "update" && !version.empty() && known_step &&
                at > 0 && now >= at - 60 && (now - at <= 600 || (installer_runs && started > 0 &&
                now - started <= 3600));
            if (under_way)
            {
                view.first = icon_frame::off;
                view.second = icon_frame::rest;
                view.blink = true;
                view.state = "tip_installing";
                view.version = version;
                view.step = step;
                if (step == "copy")
                {
                    const long long permille = progress["permille"].as_int(-1);
                    // The copy runs from 100 to 730 thousandths of the whole installation.
                    if (permille >= 100 && permille <= 730)
                        view.percent = static_cast<int>((permille - 100) * 100 / 630);
                }
                return view;
            }
            view.state = "tip_absent";
            return view;
        }

        // The menu Accelerator, each value within its choices.
        const json& accelerator = status["accelerator"];
        const auto engine_of = [](const json& v) {
            const std::string e = v.as_string();
            return e == "cpu" || e == "cpu-avx2" || e == "cuda" || e == "openvino" ? e : std::string();
        };
        const std::string setting = accelerator["setting"].as_string();
        if (setting == "auto" || !engine_of(accelerator["setting"]).empty())
            view.accelerator = setting;
        view.engine = engine_of(accelerator["engine"]);
        view.engine_running = !view.engine.empty();
        if (view.engine.empty())
            view.engine = engine_of(accelerator["next"]);
        for (const json& e : accelerator["engines"].elements())
        {
            const std::string variant = engine_of(e["variant"]);
            if (variant.empty() || e["usable"].as_bool(true))
                continue;
            /*
                What the computer lacks, while the engine is not set aside: its instructions, its file or its device.
                An engine set aside for a while is tried again, whatever the reason; any other set-aside waits for a
                restart or a change.
            */
            const std::string why = e["reason"].as_string();
            std::string& problem = view.engine_problems[variant];
            // The seconds before it is tried again, which move by themselves (0.10.0).
            const json& retry = status["engine_retry"][e["variant"].as_string()];
            if (retry.is_number())
            {
                problem = "retry";
                const long long seconds = std::max(0LL, retry.as_int(0));
                view.retry_minutes[variant] = std::max(1LL, (seconds + 59) / 60);
            }
            else if (!e["set_aside"].as_bool(false) && (why == "processor" || why == "missing" || why == "device"))
                problem = why;
            else if (why == "processor")
                problem = why;
            else
                problem = "failed";
        }

        const json& update = status["update"];
        view.ready = version_of(update["staged"]);
        view.ready_automatic = !view.ready.empty() && update["automatic"].as_bool(false);
        // A version the plan did not give in its form is "?", which still names an update cut.
        const std::string cut = status["update_interrupted"].as_string();
        view.update_cut = cut == "?" ? cut : version_of(status["update_interrupted"]);
        const std::string installing = version_of(update["installing"]);
        read_check(update, view);
        if (!installing.empty())
        {
            view.first = icon_frame::off;
            view.second = icon_frame::rest;
            view.blink = true;
            view.state = "update_installing";
            view.version = installing;
            view.ready.clear();
            return view;
        }
        const icon_frame rest = view.ready.empty() ? icon_frame::rest : icon_frame::update;
        const json& master = status["roles"]["master"];
        const bool leads = master["running"].as_bool(false) && !master["ended"].as_bool(false);
        if (!status["enabled"].as_bool(false))
        {
            view.first = view.second = view.ready.empty() ? icon_frame::off : icon_frame::update;
            view.state = "disabled";
        }
        else if (status["compute"].as_bool(false) || leads)
        {
            view.first = rest;
            view.second = icon_frame::busy;
            view.blink = true;
            view.state = status["compute"].as_bool(false) ? "computing" : "tip_master";
        }
        else
        {
            view.first = view.second = rest;
            view.state = "tip_waiting";
        }
        return view;
    }
}
}
}
