// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.

#include "policy.h"

#include <initializer_list>

#include <algorithm>

#include "../../albireo/host/crypto.h"
#include "schema.h"

namespace albireo
{
namespace training
{

    const std::vector<std::string>& document_families()
    {
        static const std::vector<std::string> v = { "word", "powerpoint", "excel", "pdf", "text", "markdown", "html",
            "data", "code" };
        return v;
    }

    const std::vector<std::string>& default_document_families()
    {
        static const std::vector<std::string> v = { "word", "powerpoint", "excel", "pdf", "text", "markdown",
            "html" };
        return v;
    }

    const std::vector<std::string>& rule_languages()
    {
        static const std::vector<std::string> v = { "bg", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr",
            "ga", "hr", "hu", "it", "lt", "lv", "mt", "nl", "pl", "pt", "ro", "sk", "sl", "sv" };
        return v;
    }

    namespace
    {
        json string_array(const std::vector<std::string>& v)
        {
            json a = json::array();
            for (const std::string& s : v)
                a.push_back(s);
            return a;
        }

        // The members of a, in the order of a, that b holds too.
        std::vector<std::string> common(const std::vector<std::string>& a, const std::vector<std::string>& b)
        {
            std::vector<std::string> out;
            for (const std::string& s : a)
                if (std::find(b.begin(), b.end(), s) != b.end())
                    out.push_back(s);
            return out;
        }

        std::vector<std::string> folder_list(const json& a, const std::string& path)
        {
            std::vector<std::string> out;
            for (size_t i = 0; i < a.size(); ++i)
            {
                const json& e = a[i];
                if (!e.is_string() || e.as_string().empty() || e.as_string().size() > 1024 ||
                    !clean_text(e.as_string(), false))
                    throw schema_error(path + "[" + std::to_string(i) + "]: folder expected");
                out.push_back(e.as_string());
            }
            return out;
        }

        std::vector<std::string> extension_list(const json& a, const std::string& path)
        {
            std::vector<std::string> out;
            for (size_t i = 0; i < a.size(); ++i)
            {
                const json& e = a[i];
                bool ok = e.is_string() && !e.as_string().empty() && e.as_string().size() <= 16;
                for (char c : e.as_string())
                    ok = ok && ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'));
                if (!ok)
                    throw schema_error(path + "[" + std::to_string(i) + "]: extension in lower case expected");
                out.push_back(e.as_string());
            }
            return out;
        }

        privacy_rules read_privacy(strict_object o)
        {
            privacy_rules p;
            p.noise_multiplier = o.number("noise_multiplier", 0, 100, 0);
            p.max_epsilon = o.number("max_epsilon", 0, 1000, 0);
            p.delta = o.number("delta", 1e-12, 1e-2, 1e-6);
            o.done();
            return p;
        }

        json write_privacy(const privacy_rules& p)
        {
            json o = json::object();
            o["noise_multiplier"] = p.noise_multiplier;
            o["max_epsilon"] = p.max_epsilon;
            o["delta"] = p.delta;
            return o;
        }
    }

    master_rules master_rules::from_json(const json& value, const std::string& path)
    {
        strict_object o(value, path, 16);
        master_rules r;
        r.families = o.has("families") ? o.choices("families", document_families()) : std::vector<std::string>();
        r.languages = o.has("languages") ? o.choices("languages", rule_languages()) : std::vector<std::string>();
        // Lengths and ages come from closed lists, so that no rule isolates one document by its
        // exact length or by the day it was changed.
        r.min_chars = o.integer("min_chars", 0, 1000000000, 0);
        r.max_chars = o.integer("max_chars", 0, 1000000000, 0);
        r.max_age_days = o.integer("max_age_days", 0, 36500, 0);
        const auto listed = [&](const char* name, long long v, std::initializer_list<long long> allowed) {
            for (long long a : allowed)
                if (a == v) return;
            throw schema_error(path + "." + name + ": value outside its list");
        };
        listed("min_chars", r.min_chars, {0, 200, 500, 1000, 2000, 5000, 10000});
        listed("max_chars", r.max_chars, {0, 10000, 20000, 50000, 100000, 200000, 500000, 1000000});
        listed("max_age_days", r.max_age_days, {0, 30, 90, 180, 365, 730, 1825, 3650});
        r.max_tokens = o.integer("max_tokens", 0, 1000000000000LL, 0);
        r.min_letter_share = o.number("min_letter_share", 0, 1, 0);
        r.max_repetition = o.number("max_repetition", 0, 1, 1);
        r.pseudonymize = o.boolean("pseudonymize", false);
        r.master_data = o.boolean("master_data", false);
        if (o.has("privacy"))
            r.privacy = read_privacy(o.object("privacy", 8));
        o.done();
        if (r.max_chars != 0 && r.max_chars < 2 * r.min_chars)
            throw schema_error(path + ": max_chars below twice min_chars");
        return r;
    }

    json master_rules::to_json() const
    {
        json o = json::object();
        o["families"] = string_array(families);
        o["languages"] = string_array(languages);
        o["min_chars"] = min_chars;
        o["max_chars"] = max_chars;
        o["max_age_days"] = max_age_days;
        o["max_tokens"] = max_tokens;
        o["min_letter_share"] = min_letter_share;
        o["max_repetition"] = max_repetition;
        o["pseudonymize"] = pseudonymize;
        // Only when set, so that a session without the data of its master keeps the rules of release R2.
        if (master_data)
            o["master_data"] = true;
        o["privacy"] = write_privacy(privacy);
        return o;
    }

    local_policy local_policy::from_json(const json& value, const std::string& path)
    {
        strict_object o(value, path, 32);
        local_policy p;
        if (o.has("families"))
            p.families = o.choices("families", document_families());
        if (o.has("included_folders"))
            p.included_folders = folder_list(o.array("included_folders", 256), path + ".included_folders");
        if (o.has("excluded_folders"))
            p.excluded_folders = folder_list(o.array("excluded_folders", 256), path + ".excluded_folders");
        if (o.has("excluded_extensions"))
            p.excluded_extensions = extension_list(o.array("excluded_extensions", 256), path + ".excluded_extensions");
        p.max_file_mb = o.integer("max_file_mb", 1, 4096, 64);
        p.pseudonymize = o.boolean("pseudonymize", true);
        if (o.has("import_folder"))
        {
            json one = json::array();
            one.push_back(o.text("import_folder", 1024));
            p.import_folder = folder_list(one, path + ".import_folder")[0];
        }
        p.import_pseudonymize = o.boolean("import_pseudonymize", true);
        p.keep_cities = o.boolean("keep_cities", true);
        p.date_shift_days = o.integer("date_shift_days", 7, 3650, 180);
        p.public_master_local_documents = o.boolean("public_master_local_documents", false);
        p.accept_master_data = o.boolean("accept_master_data", true);
        p.master_data_mb = o.integer("master_data_mb", 0, 1 << 24, 4096);
        p.noise_floor = o.number("noise_floor", 0, 100, 0);
        p.max_epsilon = o.number("max_epsilon", 0, 1000, 0);
        p.public_noise_floor = o.number("public_noise_floor", 0, 100, 1);
        p.public_max_epsilon = o.number("public_max_epsilon", 0, 1000, 10);
        p.delta = o.number("delta", 1e-12, 1e-2, 1e-6);
        o.done();
        return p;
    }

    json local_policy::to_json() const
    {
        json o = json::object();
        o["families"] = string_array(families);
        o["included_folders"] = string_array(included_folders);
        o["excluded_folders"] = string_array(excluded_folders);
        o["excluded_extensions"] = string_array(excluded_extensions);
        o["max_file_mb"] = max_file_mb;
        o["pseudonymize"] = pseudonymize;
        if (!import_folder.empty())
            o["import_folder"] = import_folder;
        o["import_pseudonymize"] = import_pseudonymize;
        o["keep_cities"] = keep_cities;
        o["date_shift_days"] = date_shift_days;
        o["public_master_local_documents"] = public_master_local_documents;
        o["accept_master_data"] = accept_master_data;
        o["master_data_mb"] = master_data_mb;
        o["noise_floor"] = noise_floor;
        o["max_epsilon"] = max_epsilon;
        o["public_noise_floor"] = public_noise_floor;
        o["public_max_epsilon"] = public_max_epsilon;
        o["delta"] = delta;
        return o;
    }

    json effective_policy::to_json() const
    {
        json o = json::object();
        o["local_documents"] = local_documents;
        o["master_data"] = master_data;
        o["families"] = string_array(families);
        o["languages"] = string_array(languages);
        o["included_folders"] = string_array(included_folders);
        o["excluded_folders"] = string_array(excluded_folders);
        o["excluded_extensions"] = string_array(excluded_extensions);
        o["max_file_mb"] = max_file_mb;
        o["min_chars"] = min_chars;
        o["max_chars"] = max_chars;
        o["max_age_days"] = max_age_days;
        o["max_tokens"] = max_tokens;
        o["min_letter_share"] = min_letter_share;
        o["max_repetition"] = max_repetition;
        o["pseudonymize"] = pseudonymize;
        o["import_folder"] = import_folder;
        o["import_pseudonymize"] = import_pseudonymize;
        o["import_families"] = string_array(import_families);
        o["keep_cities"] = keep_cities;
        o["date_shift_days"] = date_shift_days;
        o["accept_master_data"] = accept_master_data;
        o["master_data_mb"] = master_data_mb;
        o["privacy"] = write_privacy(privacy);
        return o;
    }

    effective_policy effective_policy::from_json(const json& value)
    {
        strict_object o(value, "effective", 32);
        effective_policy e;
        e.local_documents = o.boolean("local_documents");
        e.master_data = o.boolean("master_data", false);
        e.families = o.choices("families", document_families());
        e.languages = o.choices("languages", rule_languages());
        e.included_folders = folder_list(o.array("included_folders", 256), "effective.included_folders");
        e.excluded_folders = folder_list(o.array("excluded_folders", 256), "effective.excluded_folders");
        e.excluded_extensions = extension_list(o.array("excluded_extensions", 256), "effective.excluded_extensions");
        e.max_file_mb = o.integer("max_file_mb", 1, 4096);
        e.min_chars = o.integer("min_chars", 0, 1000000000);
        e.max_chars = o.integer("max_chars", 0, 1000000000);
        e.max_age_days = o.integer("max_age_days", 0, 36500);
        e.max_tokens = o.integer("max_tokens", 0, 1000000000000LL);
        e.min_letter_share = o.number("min_letter_share", 0, 1);
        e.max_repetition = o.number("max_repetition", 0, 1);
        e.pseudonymize = o.boolean("pseudonymize");
        const std::string import = o.text("import_folder", 1024, std::string());
        if (!import.empty())
        {
            json one = json::array();
            one.push_back(import);
            e.import_folder = folder_list(one, "effective.import_folder")[0];
        }
        e.import_pseudonymize = o.boolean("import_pseudonymize", true);
        if (o.has("import_families"))
            e.import_families = o.choices("import_families", document_families());
        e.keep_cities = o.boolean("keep_cities", true);
        e.date_shift_days = o.integer("date_shift_days", 7, 3650, 180);
        e.accept_master_data = o.boolean("accept_master_data");
        e.master_data_mb = o.integer("master_data_mb", 0, 1 << 24);
        e.privacy = read_privacy(o.object("privacy", 8));
        o.done();
        return e;
    }

    std::string effective_policy::fingerprint() const
    {
        return sha256_hex(to_json().dump());
    }

    effective_policy intersect(const local_policy& local, const master_rules& rules, bool public_master)
    {
        effective_policy e;
        e.master_data = rules.master_data;
        e.local_documents = !rules.master_data && (!public_master || local.public_master_local_documents);
        if (e.local_documents)
        {
            e.families = rules.families.empty() ? local.families : common(local.families, rules.families);
            e.included_folders = local.included_folders;
            e.excluded_folders = local.excluded_folders;
            e.excluded_extensions = local.excluded_extensions;
            // A session whose families the computer refuses all reads no local document.
            e.local_documents = !e.families.empty();
        }
        e.languages = rules.languages;
        e.max_file_mb = local.max_file_mb;
        e.min_chars = rules.min_chars;
        e.max_chars = rules.max_chars;
        e.max_age_days = rules.max_age_days;
        e.max_tokens = rules.max_tokens;
        e.min_letter_share = rules.min_letter_share;
        e.max_repetition = rules.max_repetition;
        // The documents of the computer: the stricter of the computer and the master. The import
        // folder: the computer alone, the folder of the user taking its own pseudonymization (section 6).
        e.pseudonymize = local.pseudonymize || rules.pseudonymize;
        if (e.local_documents && !local.import_folder.empty())
        {
            e.import_folder = local.import_folder;
            e.import_pseudonymize = local.import_pseudonymize;
            e.import_families = rules.families.empty() ? document_families() :
                common(document_families(), rules.families);
            e.excluded_folders.push_back(local.import_folder);
        }
        e.keep_cities = local.keep_cities;
        e.date_shift_days = local.date_shift_days;
        e.accept_master_data = local.accept_master_data;
        e.master_data_mb = local.accept_master_data ? local.master_data_mb : 0;
        e.privacy.noise_multiplier = std::max(local.noise_floor, rules.privacy.noise_multiplier);
        if (local.max_epsilon > 0 && rules.privacy.max_epsilon > 0)
            e.privacy.max_epsilon = std::min(local.max_epsilon, rules.privacy.max_epsilon);
        else
            e.privacy.max_epsilon = std::max(local.max_epsilon, rules.privacy.max_epsilon);
        e.privacy.delta = std::min(local.delta, rules.privacy.delta);
        // A public master that the computer lets read its documents gets noise and a budget by
        // default (decisions D2 and D13).
        if (public_master && e.local_documents)
        {
            e.privacy.noise_multiplier = std::max(e.privacy.noise_multiplier, local.public_noise_floor);
            if (local.public_max_epsilon > 0)
                e.privacy.max_epsilon = e.privacy.max_epsilon > 0 ?
                    std::min(e.privacy.max_epsilon, local.public_max_epsilon) : local.public_max_epsilon;
        }
        return e;
    }

}
}
