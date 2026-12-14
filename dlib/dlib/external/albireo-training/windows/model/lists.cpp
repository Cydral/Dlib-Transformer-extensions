// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "lists.h"

#include "../../core/policy.h"
#include "requests.h"
#include "sentences.h"

namespace albireo
{
namespace training
{
namespace window_model
{
    namespace
    {
        void add(choice_list& list, const std::string& line, const std::string& value)
        {
            list.lines.push_back(line);
            list.values.push_back(value);
        }

        std::string joined(const json& items)
        {
            std::string w;
            for (const json& item : items.elements())
                w += (w.empty() ? "" : "; ") + item.as_string();
            return w;
        }

        const char* yes_no(bool v)
        {
            return v ? "yes" : "no";
        }
    }

    int choice_list::index_of(const std::string& value) const
    {
        for (size_t i = 0; i < values.size(); ++i)
            if (values[i] == value)
                return static_cast<int>(i);
        return -1;
    }

    choice_list architecture_list(const json& architectures)
    {
        choice_list list;
        for (const json& a : architectures.elements())
            add(list, a.as_string(), a.as_string());
        return list;
    }

    choice_list schema_list(const json& roles, language l)
    {
        choice_list list;
        for (const json& s : roles["schemas"].elements())
            if (s["default"].as_bool(false))
                add(list, schema_line(s, l), s["session"].as_string());
        for (const json& s : roles["schemas"].elements())
            if (!s["default"].as_bool(false))
                add(list, schema_line(s, l), s["session"].as_string());
        add(list, text("schema_new", l), new_schema);
        return list;
    }

    choice_list teacher_list(const json& roles, const std::string& schema, const json& albireo_models, language l)
    {
        choice_list list;
        add(list, text("teacher_draw", l), "-1");
        long long rank = 0;
        for (const json& t : shown_master(roles, schema)["teachers"].elements())
        {
            add(list, std::to_string(rank + 1) + ". " + teacher_words(t["model"].as_string(), albireo_models),
                std::to_string(rank));
            ++rank;
        }
        return list;
    }

    choice_list teacher_pick_list(const json& albireo_models, language l)
    {
        choice_list list;
        for (const json& m : albireo_models.elements())
        {
            const std::string id = m["id"].as_string();
            add(list, id + "   (" + text(m["installed"].as_bool(false) ? "installed" : "to_download", l) +
                (m["served"].as_bool(false) ? ", " + text("served", l) : std::string()) + ")", id);
        }
        return list;
    }

    choice_list base_model_list(const json& albireo_models)
    {
        choice_list list;
        add(list, "-", "-");
        for (const json& m : albireo_models.elements())
            if (m["installed"].as_bool(false))
                add(list, m["id"].as_string(), m["id"].as_string());
        return list;
    }

    choice_list protection_list(double noise_floor, double max_epsilon, language l, int& level)
    {
        choice_list list;
        for (int k = 0; k < protection_level_count; ++k)
            add(list, text("protection_" + std::to_string(k), l), std::to_string(k));
        level = protection_level_of(noise_floor, max_epsilon);
        if (level < 0)
        {
            add(list, say("protection_own", l, {{"{n}", decimal(noise_floor, 2, l)},
                {"{e}", max_epsilon > 0 ? decimal(max_epsilon, 2, l) : std::string("-")}}), "own");
            level = protection_level_count;
        }
        return list;
    }

    std::map<std::string, std::string> policy_values(const json& p)
    {
        std::map<std::string, std::string> v;
        if (!p.is_object() || !p.contains("pseudonymize"))
            return v;
        std::string families;
        for (const json& f : p["families"].elements())
            families += (families.empty() ? "" : ";") + f.as_string();
        v["families"] = families;
        v["max_file_mb"] = std::to_string(p["max_file_mb"].as_int(25));
        v["pseudonymize"] = yes_no(p["pseudonymize"].as_bool(false));
        v["import_pseudonymize"] = yes_no(p["import_pseudonymize"].as_bool(false));
        v["local_documents"] = yes_no(p["local_documents"].as_bool(true));
        v["teacher_generation"] = yes_no(p["teacher_generation"].as_bool(true));
        v["refused_licenses"] = joined(p["refused_licenses"]);
        v["teacher_documents"] = yes_no(p["teacher_documents"].as_bool(true));
        v["daily_transfer_mb"] = std::to_string(p["daily_transfer_mb"].as_int(0));
        return v;
    }

    std::map<std::string, std::string> folder_values(const json& account)
    {
        std::map<std::string, std::string> v;
        const json& f = account["folders"];
        if (!f.is_object())
            return v;
        v["included_folders"] = joined(f["included_folders"]);
        v["excluded_folders"] = joined(f["excluded_folders"]);
        v["import_folder"] = f["import_folder"].as_string();
        return v;
    }
}
}
}
