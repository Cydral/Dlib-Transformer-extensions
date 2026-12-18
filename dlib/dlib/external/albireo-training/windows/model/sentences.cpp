// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "sentences.h"

#include <set>

namespace albireo
{
namespace training
{
namespace window_model
{
    namespace
    {
        std::string count(long long v)
        {
            return std::to_string(v);
        }

        std::string or_dash(const std::string& v)
        {
            return v.empty() ? std::string("-") : v;
        }
    }

    std::string end_words(const std::string& reason, language l)
    {
        static const std::set<std::string> told = {"objective_reached", "excluded", "master_stopped", "student_left",
            "abandoned", "policy_changed", "privacy_budget", "converged", "time_limit", "moved", "inactive",
            "harmful_updates", "session_closed"};
        return told.count(reason) ? text("end_" + reason, l) : or_dash(reason);
    }

    std::string teacher_words(const std::string& model, const json& albireo_models)
    {
        for (const json& m : albireo_models.elements())
            if (m["id"].as_string() == model)
            {
                std::string w = m["name"].as_string().empty() ? model : m["name"].as_string();
                if (!m["publisher"].as_string().empty())
                    w += ", " + m["publisher"].as_string();
                if (!m["license"].as_string().empty())
                    w += ", " + m["license"].as_string();
                return w;
            }
        return model;
    }

    std::string plain_refusal(const std::string& error)
    {
        // The words of the errors of the service and of the relay (relay.php), the most precise first.
        static const char* const known[][2] = {
            {"creation of a session needs a grant of the operator", "refusal_grant_missing"},
            {"grant of the operator entered is for another installation", "refusal_grant_installation"},
            {"grant is for another installation", "refusal_grant_installation"},
            {"grant of the operator entered expired", "refusal_grant_expired"},
            {"grant has expired or is not valid yet", "refusal_grant_dates"},
            {"grant of the operator entered is not valid yet", "refusal_grant_not_yet"},
            {"grant of the operator entered is for another relay", "refusal_grant_relay"},
            {"grant is for another relay", "refusal_grant_relay"},
            {"grant of the operator entered is not signed", "refusal_grant_signature"},
            {"grant is not signed by the operator", "refusal_grant_signature"},
            {"grant of the operator entered is not in its form", "refusal_grant_form"},
            {"grant is not in its form", "refusal_grant_form"},
            {"grant was revoked", "refusal_grant_revoked"},
            {"grant allows no open session", "refusal_grant_sessions"},
            {"holds as many open sessions as it may", "refusal_grant_sessions"},
            {"serves the infrastructures of its masters", "refusal_infrastructure"},
            {"is refused by the operator of the relay", "refusal_banned"},
            {"master of this infrastructure has no open session", "refusal_no_open_session"},
            {"holds no identity of a master", "refusal_not_master"},
            {"follows a master already: it cannot lead one", "refusal_follows"},
            {"leads this infrastructure: it follows no master", "refusal_leads"},
            {"folders of a configuration are given from the window of an administrator", "refusal_managed_folders"},
            {"a generation of dialogues is under way", "refusal_generation_running"},
            {"an export is under way", "refusal_export_running"},
            {"the component is off, or its workspace is not ready", "refusal_component_off"},
            {"the roles are stopping", "refusal_roles_stopping"},
            {"the relay did not answer", "refusal_relay_silent"},
        };
        for (const auto& k : known)
            if (error.find(k[0]) != std::string::npos)
                return k[1];
        return std::string();
    }

    std::string schema_line(const json& s, language l)
    {
        std::string line = s["schema"].as_string() + "   " + say("schema_version", l,
            {{"{n}", count(s["version"].as_int(1))}});
        if (s["default"].as_bool(false))
            line += "   (" + text("schema_default", l) + ")";
        if (s["ended"].as_bool(false) || s["closed"].as_bool(false))
            line += "   - " + end_words(s["end_reason"].as_string(), l);
        return line;
    }
}
}
}
