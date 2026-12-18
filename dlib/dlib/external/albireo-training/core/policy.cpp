// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#include "policy.h"

#include <initializer_list>

#include <algorithm>

#include "../../albireo/host/crypto.h"
#include "protection.h"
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
        std::string lower_ascii(std::string s)
        {
            for (char& c : s)
                if (c >= 'A' && c <= 'Z')
                    c = static_cast<char>(c - 'A' + 'a');
            return s;
        }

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

        /*
            The names of a path after its root, separated by separator: none empty, "." or "..", and on Windows none
            that ends with a dot or a space, which Windows drops, so that the path an account saves is the one the walk
            opens and compares. Empty names: the root itself.
        */
        bool plain_names(const std::string& names, char separator, bool windows)
        {
            if (names.empty())
                return true;
            for (size_t start = 0;;)
            {
                const size_t end = names.find(separator, start);
                const std::string name = names.substr(start, end == std::string::npos ? std::string::npos :
                    end - start);
                if (name.empty() || name == "." || name == "..")
                    return false;
                if (windows && (name.back() == '.' || name.back() == ' '))
                    return false;
                if (end == std::string::npos)
                    return true;
                start = end + 1;
            }
        }

        /*
            A folder an account names for its documents (document_folders): a full path of a drive on Windows, a letter,
            ":" and "\" then names without the characters Windows refuses in a name, without ":", which would name a
            stream, and without "\\", which would name a share or a device; a path from "/" elsewhere, where the tests
            run. Its names are plain (plain_names()).
        */
        bool account_folder_form(const std::string& f)
        {
            if (f.empty() || f.size() > 1024 || !clean_text(f, false))
                return false;
#if defined(_WIN32)
            const bool drive = f.size() >= 3 && ((f[0] >= 'A' && f[0] <= 'Z') || (f[0] >= 'a' && f[0] <= 'z')) &&
                f[1] == ':' && f[2] == '\\';
            return drive && f.find_first_of("*?\"<>|/:", 2) == std::string::npos &&
                f.find("\\\\") == std::string::npos && plain_names(f.substr(3), '\\', true);
#else
            return f[0] == '/' && plain_names(f.substr(1), '/', false);
#endif
        }

        std::vector<std::string> account_folder_list(const json& a, const std::string& path)
        {
            std::vector<std::string> out;
            for (size_t i = 0; i < a.size(); ++i)
            {
                const json& e = a[i];
                if (!e.is_string() || !account_folder_form(e.as_string()))
                    throw schema_error(path + "[" + std::to_string(i) + "]: the full path of a folder of a drive "
                        "expected");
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

        // The texts of licenses a computer refuses: 64 bytes at most each, of text on one line, given once each.
        std::vector<std::string> license_list(const json& a, const std::string& path)
        {
            std::vector<std::string> out;
            for (size_t i = 0; i < a.size(); ++i)
            {
                const json& e = a[i];
                const bool ok = e.is_string() && !e.as_string().empty() && e.as_string().size() <= 64 &&
                    clean_text(e.as_string(), false) && e.as_string().find('\t') == std::string::npos;
                if (!ok)
                    throw schema_error(path + "[" + std::to_string(i) + "]: a text of 64 bytes at most expected");
                for (const std::string& seen : out)
                    if (lower_ascii(seen) == lower_ascii(e.as_string()))
                        throw schema_error(path + "[" + std::to_string(i) + "]: a text given twice");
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
        r.generated = o.boolean("generated", false);
        r.generated_documents = o.boolean("generated_documents", false);
        r.generated_share = o.number("generated_share", 0, 0.5, 0);
        if (o.has("privacy"))
            r.privacy = read_privacy(o.object("privacy", 8));
        o.done();
        if (r.max_chars != 0 && r.max_chars < 2 * r.min_chars)
            throw schema_error(path + ": max_chars below twice min_chars");
        if (r.master_data && r.generated)
            throw schema_error(path + ": a session brings the data of its master or has its students write theirs, "
                "not both");
        if (r.generated_documents && !r.generated)
            throw schema_error(path + ".generated_documents: the students write examples on their documents in a "
                "session whose students write their dialogues");
        if (r.generated_share != 0 && (r.generated_share < 0.05 || !r.generated_documents))
            throw schema_error(path + ".generated_share: from 0.05 to 0.5, for the texts the students write on their "
                "documents");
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
        if (generated)
            o["generated"] = true;
        if (generated_documents)
            o["generated_documents"] = true;
        if (generated_share > 0)
            o["generated_share"] = generated_share;
        o["privacy"] = write_privacy(privacy);
        return o;
    }

    document_folders document_folders::from_json(const json& value, const std::string& path)
    {
        strict_object o(value, path, 3);
        document_folders f;
        if (o.has("included_folders"))
            f.included_folders = account_folder_list(o.array("included_folders", 64), path + ".included_folders");
        if (o.has("excluded_folders"))
            f.excluded_folders = account_folder_list(o.array("excluded_folders", 64), path + ".excluded_folders");
        const std::string import = o.text("import_folder", 1024, std::string());
        if (!import.empty())
        {
            json one = json::array();
            one.push_back(import);
            f.import_folder = account_folder_list(one, path + ".import_folder")[0];
        }
        o.done();
        return f;
    }

    json document_folders::to_json() const
    {
        json o = json::object();
        o["included_folders"] = string_array(included_folders);
        o["excluded_folders"] = string_array(excluded_folders);
        o["import_folder"] = import_folder;
        return o;
    }

    local_policy local_policy::from_json(const json& value, const std::string& path, document_folders* former)
    {
        strict_object o(value, path, 32);
        local_policy p;
        if (o.has("families"))
            p.families = o.choices("families", document_families());
        // The folders of a policy of an earlier delivery, which now belong to the accounts (D20).
        document_folders old;
        if (o.has("included_folders"))
            old.included_folders = folder_list(o.array("included_folders", 256), path + ".included_folders");
        if (o.has("excluded_folders"))
            old.excluded_folders = folder_list(o.array("excluded_folders", 256), path + ".excluded_folders");
        if (o.has("excluded_extensions"))
            p.excluded_extensions = extension_list(o.array("excluded_extensions", 256), path + ".excluded_extensions");
        p.max_file_mb = o.integer("max_file_mb", 1, 4096, p.max_file_mb);
        p.pseudonymize = o.boolean("pseudonymize", false);
        if (o.has("import_folder"))
        {
            json one = json::array();
            one.push_back(o.text("import_folder", 1024));
            old.import_folder = folder_list(one, path + ".import_folder")[0];
        }
        p.import_pseudonymize = o.boolean("import_pseudonymize", false);
        p.keep_cities = o.boolean("keep_cities", true);
        p.date_shift_days = o.integer("date_shift_days", 7, 3650, 180);
        p.local_documents = o.boolean("local_documents", true);
        p.accept_master_data = o.boolean("accept_master_data", true);
        p.master_data_mb = o.integer("master_data_mb", 0, 1 << 24, 4096);
        p.noise_floor = o.number("noise_floor", 0, 100, 0);
        p.max_epsilon = o.number("max_epsilon", 0, 1000, 0);
        p.delta = o.number("delta", 1e-12, 1e-2, 1e-6);
        p.teacher_generation = o.boolean("teacher_generation", true);
        if (o.has("refused_licenses"))
            p.refused_licenses = license_list(o.array("refused_licenses", 16), path + ".refused_licenses");
        p.teacher_documents = o.boolean("teacher_documents", true);
        p.daily_transfer_mb = o.integer("daily_transfer_mb", 0, 1 << 24, 0);
        // A quota under a few chunks of 8 MiB would hold the student back every day.
        if (p.daily_transfer_mb != 0 && p.daily_transfer_mb < 64)
            throw schema_error(path + ".daily_transfer_mb: 0 for no bound, or 64 MB at least");
        o.done();
        if (former)
            *former = old;
        return p;
    }

    std::string refused_license(const local_policy& policy, const std::string& license)
    {
        const std::string held = lower_ascii(license);
        for (const std::string& text : policy.refused_licenses)
            if (held.find(lower_ascii(text)) != std::string::npos)
                return text;
        return std::string();
    }

    json local_policy::to_json() const
    {
        json o = json::object();
        o["families"] = string_array(families);
        o["excluded_extensions"] = string_array(excluded_extensions);
        o["max_file_mb"] = max_file_mb;
        o["pseudonymize"] = pseudonymize;
        o["import_pseudonymize"] = import_pseudonymize;
        o["keep_cities"] = keep_cities;
        o["date_shift_days"] = date_shift_days;
        o["local_documents"] = local_documents;
        o["accept_master_data"] = accept_master_data;
        o["master_data_mb"] = master_data_mb;
        o["noise_floor"] = noise_floor;
        o["max_epsilon"] = max_epsilon;
        o["delta"] = delta;
        o["teacher_generation"] = teacher_generation;
        o["refused_licenses"] = string_array(refused_licenses);
        o["teacher_documents"] = teacher_documents;
        o["daily_transfer_mb"] = daily_transfer_mb;
        return o;
    }

    json effective_policy::to_json() const
    {
        json o = json::object();
        o["local_documents"] = local_documents;
        o["master_data"] = master_data;
        // Only when set, so that the fingerprint of the policy of a subscription of an earlier release stays.
        if (generated)
            o["generated"] = true;
        if (generated_documents)
            o["generated_documents"] = true;
        if (generated_share > 0)
            o["generated_share"] = generated_share;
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
        e.generated = o.boolean("generated", false);
        e.generated_documents = o.boolean("generated_documents", false);
        e.generated_share = o.number("generated_share", 0, 0.5, 0);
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

    std::string effective_policy::corpus_fingerprint() const
    {
        json o = to_json();
        /*
            The share of the texts of the teachers in what a foundation learns changes no document of its corpus
            (D18); whether it has texts stays in, since a dataset holds the texts of a foundation or dialogues, never
            both.
        */
        // Nor do the folders of the accounts, which the next inventory follows (D20).
        for (const char* name : {"master_data", "accept_master_data", "master_data_mb", "privacy", "generated_share",
                "included_folders", "excluded_folders", "import_folder"})
            o.erase(name);
        if (generated_share > 0)
            o["generated_texts"] = true;
        return sha256_hex("albireo-training corpus\n" + o.dump());
    }

    effective_policy intersect(const local_policy& local, const master_rules& rules)
    {
        effective_policy e;
        e.master_data = rules.master_data;
        e.generated = rules.generated;
        e.generated_documents = rules.generated_documents;
        e.generated_share = rules.generated_share;
        // The documents of the computer, for the session or for the examples its teachers write on them, which its
        // policy lets them read.
        e.local_documents = !rules.master_data &&
            (!rules.generated || (rules.generated_documents && local.teacher_documents)) && local.local_documents;
        if (e.local_documents)
        {
            e.families = rules.families.empty() ? local.families : common(local.families, rules.families);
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
        // folder of an account: the computer alone, the folder taking its own pseudonymization (section 6).
        e.pseudonymize = local.pseudonymize || rules.pseudonymize;
        if (e.local_documents)
        {
            e.import_pseudonymize = local.import_pseudonymize;
            e.import_families = rules.families.empty() ? document_families() :
                common(document_families(), rules.families);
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
        return e;
    }

    effective_policy with_folders(effective_policy policy, const document_folders& folders)
    {
        policy.included_folders.clear();
        policy.excluded_folders.clear();
        policy.import_folder.clear();
        if (!policy.local_documents)
            return policy;
        policy.included_folders = folders.included_folders;
        policy.excluded_folders = folders.excluded_folders;
        policy.import_folder = folders.import_folder;
        // A policy frozen before D20 names no families for an import folder: the families of the computer hold
        // there.
        if (!folders.import_folder.empty() && policy.import_families.empty())
            policy.import_families = policy.families;
        return policy;
    }

// ----------------------------------------------------------------------------------------

    const std::vector<std::string>& managed_folder_names()
    {
        static const std::vector<std::string> v = { "USERPROFILE", "DOCUMENTS", "DESKTOP" };
        return v;
    }

    namespace
    {
#if defined(_WIN32)
        const char folder_separator = '\\';
#else
        const char folder_separator = '/';
#endif

        // The rank in managed_folder_names() of the name a folder opens with, written %NAME%, and the length of that
        // opening; -1 when it opens with none.
        int opening_name(const std::string& f, size_t& length)
        {
            const std::vector<std::string>& names = managed_folder_names();
            for (size_t k = 0; k < names.size(); ++k)
            {
                const std::string opening = "%" + names[k] + "%";
                if (f.compare(0, opening.size(), opening) == 0)
                {
                    length = opening.size();
                    return static_cast<int>(k);
                }
            }
            return -1;
        }

        std::vector<std::string> managed_folder_list(const json& a, const std::string& path)
        {
            std::vector<std::string> out;
            for (size_t i = 0; i < a.size(); ++i)
            {
                const json& e = a[i];
                if (!e.is_string() || !managed_folder_form(e.as_string()))
                    throw schema_error(path + "[" + std::to_string(i) + "]: the full path of a folder of a drive, or "
                        "one that opens with %USERPROFILE%, %DOCUMENTS% or %DESKTOP%, expected");
                out.push_back(e.as_string());
            }
            return out;
        }

        // The members of local_policy and of resource_settings a managed configuration may give: never a folder of a
        // policy of an earlier delivery, nor the switch of the activity.
        const std::set<std::string>& refused_policy_members()
        {
            static const std::set<std::string> v = { "included_folders", "excluded_folders", "import_folder" };
            return v;
        }
    }

    bool managed_folder_form(const std::string& folder)
    {
        size_t length = 0;
        if (opening_name(folder, length) < 0)
            return account_folder_form(folder);
        if (folder.size() > 1024 || !clean_text(folder, false))
            return false;
        if (folder.size() == length)
            return true;
        if (folder[length] != folder_separator)
            return false;
        const std::string rest = folder.substr(length + 1);
#if defined(_WIN32)
        return !rest.empty() && rest.find_first_of("*?\"<>|/:%") == std::string::npos &&
            rest.find("\\\\") == std::string::npos && plain_names(rest, '\\', true);
#else
        return !rest.empty() && rest.find('%') == std::string::npos && plain_names(rest, '/', false);
#endif
    }

    document_folders resolve_managed_folders(const document_folders& folders, const known_folders& known,
        std::vector<size_t>* unresolved_included, bool* unresolved_import)
    {
        if (unresolved_included)
            unresolved_included->clear();
        if (unresolved_import)
            *unresolved_import = false;
        if (!account_folder_form(known.profile))
            throw std::invalid_argument("resolve_managed_folders: the profile of the account is no full path");
        // The folder written out, empty when its known folder is unknown or the result leaves the form of an account.
        const auto resolve = [&](const std::string& f) -> std::string {
            size_t length = 0;
            const int name = opening_name(f, length);
            if (name < 0)
                return account_folder_form(f) ? f : std::string();
            const std::string& base = name == 0 ? known.profile : name == 1 ? known.documents : known.desktop;
            if (!account_folder_form(base))
                return std::string();
            std::string out = base;
            if (f.size() > length)
            {
                // A drive alone, "C:\", already ends with its separator.
                if (out.back() != folder_separator)
                    out += folder_separator;
                out += f.substr(length + 1);
            }
            return account_folder_form(out) ? out : std::string();
        };
        document_folders out;
        for (size_t k = 0; k < folders.included_folders.size(); ++k)
        {
            const std::string f = resolve(folders.included_folders[k]);
            if (f.empty())
            {
                if (unresolved_included)
                    unresolved_included->push_back(k);
                continue;
            }
            out.included_folders.push_back(f);
        }
        for (const std::string& e : folders.excluded_folders)
        {
            const std::string f = resolve(e);
            out.excluded_folders.push_back(f.empty() ? known.profile : f);
        }
        if (!folders.import_folder.empty())
        {
            out.import_folder = resolve(folders.import_folder);
            if (out.import_folder.empty() && unresolved_import)
                *unresolved_import = true;
        }
        // Included folders all left out read nothing, never the profile that an empty list names.
        if (!folders.included_folders.empty() && out.included_folders.empty())
        {
            out.included_folders.push_back(known.profile);
            out.excluded_folders.push_back(known.profile);
        }
        return out;
    }

    document_folders generalize_managed_folders(const document_folders& folders, const known_folders& known)
    {
        // The rest of path below base, with its separator, when path is base or lies within it; false otherwise.
        const auto below = [](const std::string& path, const std::string& base, std::string& rest) {
            if (base.empty() || path.size() < base.size())
                return false;
            std::string head = path.substr(0, base.size());
            std::string b = base;
#if defined(_WIN32)
            head = lower_ascii(head);
            b = lower_ascii(b);
#endif
            if (head != b)
                return false;
            rest = path.substr(base.size());
            // "C:" ends with its separator already; any other base needs one after it.
            if (!rest.empty() && b.back() != folder_separator && rest[0] != folder_separator)
                return false;
            if (!rest.empty() && rest[0] != folder_separator)
                rest = std::string(1, folder_separator) + rest;
            return true;
        };
        const auto general = [&](const std::string& f) {
            // The deepest known folder first: the documents and the desktop lie within the profile.
            const std::pair<const std::string*, const char*> order[] = { {&known.documents, "%DOCUMENTS%"},
                {&known.desktop, "%DESKTOP%"}, {&known.profile, "%USERPROFILE%"} };
            std::string rest;
            for (const auto& k : order)
                if (account_folder_form(*k.first) && below(f, *k.first, rest))
                {
                    const std::string out = k.second + rest;
                    if (managed_folder_form(out))
                        return out;
                }
            return f;
        };
        document_folders out;
        for (const std::string& f : folders.included_folders)
            out.included_folders.push_back(general(f));
        for (const std::string& f : folders.excluded_folders)
            out.excluded_folders.push_back(general(f));
        if (!folders.import_folder.empty())
            out.import_folder = general(folders.import_folder);
        return out;
    }

    managed_configuration managed_configuration::from_json(const json& value, const std::string& path)
    {
        strict_object o(value, path, 5);
        managed_configuration c;
        if (o.has("policy"))
        {
            const json& p = o.raw("policy");
            if (!p.is_object() || p.size() > 32)
                throw schema_error(path + ".policy: an object of members of the policy expected");
            for (const auto& kv : p.items())
                if (refused_policy_members().count(kv.first))
                    throw schema_error(path + ".policy." + kv.first + ": the folders are given apart (folders)");
            // Each member read with its own bounds, over a policy of defaults: a member out of the schema is refused.
            json whole = local_policy().to_json();
            for (const auto& kv : p.items())
                whole[kv.first] = kv.second;
            local_policy::from_json(whole, path + ".policy");
            c.policy = p;
        }
        if (o.has("folders"))
        {
            strict_object f = o.object("folders", 3);
            if (f.has("included_folders"))
                c.folders.included_folders = managed_folder_list(f.array("included_folders", 64),
                    path + ".folders.included_folders");
            if (f.has("excluded_folders"))
                c.folders.excluded_folders = managed_folder_list(f.array("excluded_folders", 64),
                    path + ".folders.excluded_folders");
            const std::string import = f.text("import_folder", 1024, std::string());
            if (!import.empty())
            {
                json one = json::array();
                one.push_back(import);
                c.folders.import_folder = managed_folder_list(one, path + ".folders.import_folder")[0];
            }
            f.done();
            c.folders_given = true;
        }
        if (o.has("resources"))
        {
            const json& r = o.raw("resources");
            if (!r.is_object() || r.size() > 48)
                throw schema_error(path + ".resources: an object of members of the activity expected");
            // The switch of the activity stays the computer's: a master cannot turn a computer away from its reach.
            if (r.contains("enabled"))
                throw schema_error(path + ".resources.enabled: the switch of the activity stays on the computer");
            // Each member read with its own bounds, over the activity of defaults: a member out of the schema is
            // refused.
            json whole = resource_settings().to_json();
            for (const auto& kv : r.items())
                whole[kv.first] = kv.second;
            resource_settings::from_json(whole);
            c.resources = r;
        }
        if (o.has("collection"))
            c.collection = o.boolean("collection") ? 1 : 0;
        if (o.has("available"))
            c.available = o.boolean("available") ? 1 : 0;
        o.done();
        // A configuration that a message to a member or the file of the installation of a student could not carry
        // is refused here, before any engine takes it.
        if (c.to_json().dump().size() > max_bytes)
            throw schema_error(path + ": a configuration of " + std::to_string(max_bytes) + " bytes at most expected");
        return c;
    }

    const size_t managed_configuration::max_bytes;

    json managed_configuration::to_json() const
    {
        json o = json::object();
        if (policy.is_object())
            o["policy"] = policy;
        if (folders_given)
        {
            json f = json::object();
            f["included_folders"] = string_array(folders.included_folders);
            f["excluded_folders"] = string_array(folders.excluded_folders);
            f["import_folder"] = folders.import_folder;
            o["folders"] = f;
        }
        if (resources.is_object())
            o["resources"] = resources;
        if (collection >= 0)
            o["collection"] = collection == 1;
        if (available >= 0)
            o["available"] = available == 1;
        return o;
    }

    bool managed_configuration::empty() const
    {
        return !policy.is_object() && !folders_given && !resources.is_object() && collection < 0 && available < 0;
    }

    local_policy managed_configuration::applied_to(const local_policy& p) const
    {
        if (!policy.is_object())
            return p;
        json whole = p.to_json();
        for (const auto& kv : policy.items())
            whole[kv.first] = kv.second;
        return local_policy::from_json(whole);
    }

    json managed_configuration::applied_resources(const json& now) const
    {
        json whole = now;
        if (resources.is_object())
            for (const auto& kv : resources.items())
                whole[kv.first] = kv.second;
        return whole;
    }

    std::vector<std::string> managed_configuration::deviations(const local_policy& p, bool folders_followed,
        const json& now, bool collection_now, bool available_now) const
    {
        std::vector<std::string> out;
        if (policy.is_object())
        {
            // Each member compared as the policy writes it, so that "25" and "25.0" or the order of the families do
            // not count as a difference the administrator never made.
            const json mine = p.to_json(), given = applied_to(local_policy()).to_json();
            for (const auto& kv : policy.items())
            {
                const json& a = mine[kv.first];
                const json& b = given[kv.first];
                const bool lists = a.is_array() && b.is_array();
                bool same = a == b;
                if (lists && !same)
                {
                    std::set<std::string> sa, sb;
                    for (const json& v : a.elements())
                        sa.insert(lower_ascii(v.as_string()));
                    for (const json& v : b.elements())
                        sb.insert(lower_ascii(v.as_string()));
                    same = sa == sb;
                }
                if (!same)
                    out.push_back("policy." + kv.first);
            }
        }
        if (folders_given && !folders_followed)
            out.push_back("folders");
        if (resources.is_object())
            for (const auto& kv : resources.items())
            {
                const json& a = now[kv.first];
                const json& b = kv.second;
                const bool same = (a.is_number() && b.is_number()) ? std::fabs(a.as_double() - b.as_double()) < 1e-9 :
                    a == b;
                if (!same)
                    out.push_back("resources." + kv.first);
            }
        if (collection >= 0 && collection_now != (collection == 1))
            out.push_back("collection");
        if (available >= 0 && available_now != (available == 1))
            out.push_back("available");
        return out;
    }

}
}
