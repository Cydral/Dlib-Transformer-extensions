// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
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
            "policy_changed", "privacy_budget", "converged", "time_limit", "moved", "inactive", "harmful_updates"};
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
