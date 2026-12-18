// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "requests.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <map>
#include <set>
#include "../../core/policy.h"
#include "icon_view.h"
#include "view.h"

namespace albireo
{
namespace training
{
namespace window_model
{
    namespace
    {
        std::string trimmed(const std::string& text)
        {
            const size_t first = text.find_first_not_of(" \t");
            if (first == std::string::npos)
                return std::string();
            const size_t last = text.find_last_not_of(" \t");
            return text.substr(first, last - first + 1);
        }

        std::string lowered(std::string text)
        {
            for (char& c : text)
                if (c >= 'A' && c <= 'Z')
                    c = static_cast<char>(c - 'A' + 'a');
            return text;
        }

        long long clamped(long long v, long long low, long long high)
        {
            return std::max(low, std::min(high, v));
        }

        action_requests refused(const char* why)
        {
            action_requests r;
            r.refusal = why;
            return r;
        }

        action_requests one(const json& q)
        {
            action_requests r;
            r.requests.push_back(q);
            return r;
        }

        // A refusal that names its row, which the page shows and marks.
        action_requests refused_row(const char* why, const char* row)
        {
            action_requests r;
            r.refusal = why;
            r.row = row;
            return r;
        }

        /*
            The first of the rows named that holds something else than a whole number, as "100.0" or "1e3", which
            form::number() would read as its default; empty when each is empty or a whole number.
        */
        const char* not_whole(const form& f, std::initializer_list<const char*> rows)
        {
            for (const char* row : rows)
            {
                const std::string w = trimmed(f.field(row));
                size_t at = w.empty() || (w[0] != '+' && w[0] != '-') ? 0 : 1;
                bool digits = at < w.size();
                for (; at < w.size(); ++at)
                    digits = digits && w[at] >= '0' && w[at] <= '9';
                if (!w.empty() && !digits)
                    return row;
            }
            return nullptr;
        }
    }

    std::vector<std::string> typed_list(const std::string& text)
    {
        std::vector<std::string> items;
        size_t start = 0;
        while (start <= text.size())
        {
            const size_t end = text.find(';', start);
            const std::string item = trimmed(text.substr(start, end == std::string::npos ? std::string::npos :
                end - start));
            if (!item.empty())
                items.push_back(item);
            if (end == std::string::npos)
                break;
            start = end + 1;
        }
        return items;
    }

    std::string typed_choice(const std::string& text)
    {
        return lowered(trimmed(text));
    }

    bool typed_answer(const std::string& text, bool& value)
    {
        // The accented forms of the Italian and Spanish yes, in their small letters and their capitals (UTF-8).
        const std::string w = typed_choice(text);
        if (w == "yes" || w == "oui" || w == "ja" || w == "si" || w == "s\xC3\xAC" || w == "s\xC3\x8C" ||
                w == "s\xC3\xAD" || w == "s\xC3\x8D" || w == "true" || w == "1")
        {
            value = true;
            return true;
        }
        if (w == "no" || w == "non" || w == "nein" || w == "false" || w == "0")
        {
            value = false;
            return true;
        }
        return false;
    }

    bool typed_teachers(const std::string& text, json& teachers)
    {
        teachers = json::array();
        for (const std::string& item : typed_list(text))
        {
            json teacher = json::object();
            const size_t colon = item.rfind(':');
            const std::string model = trimmed(item.substr(0, colon));
            if (model.empty())
                return false;
            teacher["model"] = model;
            if (colon != std::string::npos)
            {
                const std::string w = item.substr(colon + 1);
                char* end = nullptr;
                const double weight = std::strtod(w.c_str(), &end);
                if (w.empty() || !end || *end != '\0' || !(weight > 0) || !std::isfinite(weight))
                    return false;
                teacher["weight"] = weight;
            }
            teachers.push_back(teacher);
        }
        return true;
    }

    bool typed_tasks(const std::string& tasks_text, const std::string& languages_text, json& tasks, bool texts)
    {
        static const char* const known[] = {"summary", "explanation", "questions", "translation", "tool_calls",
            "paraphrase", "continuation", "expansion", "instructions", "conversation"};
        static const char* const writing[] = {"translation", "paraphrase", "continuation", "expansion"};
        tasks = json::array();
        std::vector<std::string> seen;
        for (const std::string& item : typed_list(tasks_text))
        {
            const std::string task = lowered(item);
            bool listed = false;
            for (const char* k : known)
                listed = listed || task == k;
            if (texts)
            {
                listed = false;
                for (const char* k : writing)
                    listed = listed || task == k;
            }
            if (!listed || std::find(seen.begin(), seen.end(), task) != seen.end())
                return false;
            seen.push_back(task);
            tasks.push_back(task);
        }
        // A translation goes from one language of the page into another: alone, it needs two, an empty field giving
        // the two of the component.
        std::set<std::string> languages;
        for (const std::string& language : typed_list(languages_text))
            languages.insert(lowered(language));
        if (seen.size() == 1 && seen[0] == "translation" && languages.size() == 1)
            return false;
        return !seen.empty();
    }

    std::vector<pool_entry> pool_of(const json& roles)
    {
        std::vector<pool_entry> list;
        // The identities listed so far: a computer shows once, in its first state (0.2.0, a set for a large pool).
        std::set<std::string> listed;
        const auto add = [&](const json& who, const std::string& key, const std::string& state, const json& schema) {
            pool_entry e;
            e.key = key;
            e.identity = who["identity"].as_string();
            e.state = state;
            e.name = who["name"].as_string();
            e.session = schema["session"].as_string();
            e.schema = schema["schema"].as_string();
            e.version = schema["version"].as_int(1);
            if (!e.identity.empty() && !listed.insert(e.identity).second)
                return;
            if (who.contains("teacher"))
            {
                e.teaches = true;
                e.teacher = who["teacher"].as_int(-1);
                e.teacher_state = who["teacher_state"].as_string();
                e.teacher_reason = who["teacher_reason"].as_string();
                e.teacher_dialogues = who["teacher_dialogues"].as_int(0);
            }
            const std::string storage = who["storage"].as_string();
            if (storage == "low" || storage == "full")
                e.storage = storage;
            const json& managed = who["managed"];
            if (managed.is_object())
            {
                e.managed = true;
                e.managed_follow = managed["follow"].as_bool(true);
                e.managed_revision = std::max<long long>(0, managed["revision"].as_int(0));
                e.managed_deviations = static_cast<long long>(managed["deviations"].size());
                e.managed_unread = static_cast<long long>(managed["unread"].size()) +
                    (managed["import_unread"].as_bool(false) ? 1 : 0);
            }
            const json& contribution = who["contribution"];
            e.drawn = std::max<long long>(0, contribution["drawn"].as_int(0));
            if (e.drawn > 0)
                e.score = std::max(0.0, std::min(1.0, contribution["score"].as_double(1)));
            list.push_back(e);
        };
        std::set<std::string> assigned_before;
        for (const json& k : roles["students"].elements())
            if (k["assigned"].as_bool(false))
                assigned_before.insert(k["identity"].as_string());
        std::vector<const json*> schemas;
        for (const json& s : roles["schemas"].elements())
            if (s["default"].as_bool(false))
                schemas.push_back(&s);
        for (const json& s : roles["schemas"].elements())
            if (!s["default"].as_bool(false))
                schemas.push_back(&s);
        for (const json* s : schemas)
            for (const json& p : (*s)["pending"].elements())
                add(p, p["key"].as_string(), assigned_before.count(p["identity"].as_string()) ? "returning" :
                    "waiting", *s);
        for (const json* s : schemas)
            for (const json& p : (*s)["pool"].elements())
                add(p, p["key"].as_string(), p["leaving"].as_bool(false) ? "leaving" :
                    p["joining"].as_bool(false) ? "joining" : "assigned", *s);
        for (const json& k : roles["students"].elements())
            if (k["excluded"].as_bool(false))
                add(k, std::string(), "excluded", json());
        // A name several computers give, which their fingerprints tell apart.
        std::map<std::string, int> names;
        for (const pool_entry& e : list)
            if (!e.name.empty())
                ++names[e.name];
        for (pool_entry& e : list)
            e.same_name = !e.name.empty() && names[e.name] > 1;
        return list;
    }

    const json& shown_master(const json& roles, const std::string& schema)
    {
        // The entry of a new schema shows no session.
        static const json none;
        if (schema == new_schema)
            return none;
        if (!schema.empty())
            for (const json& s : roles["schemas"].elements())
                if (s["session"].as_string() == schema)
                    return s;
        // The current session of the default schema, or else the first session of a pool without one.
        if (roles.contains("master"))
            return roles["master"];
        for (const json& s : roles["schemas"].elements())
            return s;
        return roles["master"];
    }

    std::string form::field(const std::string& name) const
    {
        asked.insert(name);
        const auto at = fields.find(name);
        return at == fields.end() ? std::string() : at->second;
    }

    long long form::number(const std::string& name, long long def) const
    {
        // The spaces around the number are left out; anything else that is no whole number gives def.
        const std::string w = trimmed(field(name));
        if (w.empty())
            return def;
        char* end = nullptr;
        errno = 0;
        const long long v = std::strtoll(w.c_str(), &end, 10);
        return end && *end == '\0' && errno == 0 ? v : def;
    }

    namespace
    {
        /*
            A path as the confirmation shows it, without the marks of direction of Unicode (U+061C, U+200E, U+200F,
            U+202A to U+202E, U+2066 to U+2069), which would show its names in another order than Windows reads them.
        */
        std::string plain_direction(const std::string& path)
        {
            std::string out;
            for (size_t i = 0; i < path.size(); ++i)
            {
                const unsigned char a = static_cast<unsigned char>(path[i]);
                const unsigned char b = i + 1 < path.size() ? static_cast<unsigned char>(path[i + 1]) : 0;
                const unsigned char c = i + 2 < path.size() ? static_cast<unsigned char>(path[i + 2]) : 0;
                if (a == 0xD8 && b == 0x9C)
                {
                    ++i;
                    continue;
                }
                if (a == 0xE2 && ((b == 0x80 && (c == 0x8E || c == 0x8F || (c >= 0xAA && c <= 0xAE))) ||
                        (b == 0x81 && c >= 0xA6 && c <= 0xA9)))
                {
                    i += 2;
                    continue;
                }
                out += path[i];
            }
            return out;
        }

        // The host of an address of the relay, as its grants name it (relay_settings::relay_name()): the authority
        // up to its first "/", "?" or "#", without its port, in lower case; empty for an address out of that form.
        std::string relay_host(const std::string& url)
        {
            const size_t colon = url.find("://");
            if (colon == std::string::npos)
                return std::string();
            const size_t start = colon + 3;
            const size_t end = url.find_first_of("/?#", start);
            const std::string authority = url.substr(start, end == std::string::npos ? std::string::npos : end - start);
            if (authority.empty() || authority.find('@') != std::string::npos)
                return std::string();
            std::string host = authority[0] == '[' ? authority.substr(0, authority.find(']') + 1) :
                authority.substr(0, authority.find(':'));
            for (char& c : host)
            {
                if (c >= 'A' && c <= 'Z')
                    c = static_cast<char>(c - 'A' + 'a');
                if (static_cast<unsigned char>(c) < 33 || static_cast<unsigned char>(c) > 126)
                    return std::string();
            }
            return host;
        }
    }

    std::string sensitive_sentence(const std::string& action, const json& requests, const json& status, language l)
    {
        const json& q = requests.is_array() && requests.size() > 0 ? requests.elements()[0] : json();
        if (action == "join")
            return text("short_join", l);
        if (action == "follow")
            return say("short_follow", l, {{"{f}", plain_direction(q["fingerprint"].as_string())}});
        if (action == "lead")
            return text("short_lead", l);
        if (action == "relinquish")
            return text("short_relinquish", l);
        // An export, of the first tier since 0.14.0, said when the consent of an administrator is asked for it.
        if (action == "export")
            return q["folder"].as_string().empty() ? std::string() :
                say("short_export", l, {{"{p}", plain_direction(q["folder"].as_string())}});
        // A computer that follows its master again applies the configuration its master gives (0.14.0).
        if (action == "save_managed_follow" && q["follow"].as_bool(false))
            return text("short_managed_follow", l);
        /*
            A session that takes documents of this computer off it (0.11.0): the folder of its data, which its
            students receive, and the folder its tokenizer learns on, whose tokenizer they receive. The folder of the
            data of a session whose students write their texts serves only to train its tokenizer, which only a new
            session of Cygnus-S or Cygnus-M that takes up no export trains; for adapters, an export taken up,
            Cygnus-Test or a version, nothing reads it.
        */
        if (action == "create" || action == "new_version")
        {
            const json& m = q["master"];
            const std::string data = m["data_folder"].as_string();
            const std::string tokenizer = m["tokenizer_folder"].as_string();
            const bool writes = m["teachers"].size() > 0;
            const bool trains = action == "create" && !m.contains("base_model") &&
                m["start_from"].as_string().empty() && m["architecture"].as_string() != "cygnus-test";
            std::string said;
            if (!data.empty() && !writes)
                said = say("short_create_data", l, {{"{p}", plain_direction(data)}});
            else if (!data.empty() && trains)
                said = say("short_create_tokenizer", l, {{"{p}", plain_direction(data)}});
            if (!tokenizer.empty())
                said += (said.empty() ? "" : " ") + say("short_create_tokenizer", l,
                    {{"{p}", plain_direction(tokenizer)}});
            if (!said.empty())
                return said + " " + text("short_continue", l);
        }
        if (action == "save" && q["type"].as_string() == "relay")
        {
            // Another address of the relay; a grant entered alone over the same address asks nothing more.
            const std::string url = q["settings"]["url"].as_string();
            if (url.empty() || url == status["relay"]["url"].as_string())
                return std::string();
            // The host the service takes from the address, which its grants name; the address whole otherwise.
            const std::string host = relay_host(url);
            return say("short_relay", l, {{"{h}", plain_direction(host.empty() ? url : host)}});
        }
        if (action == "save_folders" && q["type"].as_string() == "account_folders")
        {
            const std::string folder = q["folders"]["import_folder"].as_string();
            return folder.empty() ? std::string() : say("short_import", l, {{"{p}", plain_direction(folder)}});
        }
        if (action == "save_policy" && q["type"].as_string() == "policy")
        {
            /*
                What the new policy gives of the documents beyond the one in force (policy_widenings(), 0.10.0): the
                whole policy the window stages over the one the service holds (merged_policy()), or the fields of the
                page.
            */
            static const std::map<std::string, const char*> words = {{"families", "short_more_families"},
                {"extensions", "short_more_extensions"}, {"size", "short_more_size"},
                {"documents", "short_more_documents"}, {"fictive", "short_more_fictive"},
                {"cities", "short_more_cities"}, {"dates", "short_more_dates"},
                {"protection", "short_more_protection"}, {"generation", "short_more_generation"},
                {"teachers", "short_more_teachers"}, {"licenses", "short_more_licenses"},
                {"quota", "short_more_quota"}};
            std::string listed;
            for (const std::string& w : policy_widenings(status["policy"], q.contains("policy") ? q["policy"] :
                    q["fields"]))
            {
                const auto found = words.find(w);
                if (found != words.end())
                    listed += (listed.empty() ? "" : ", ") + text(found->second, l);
            }
            return listed.empty() ? std::string() : say("short_policy", l, {{"{w}", listed}});
        }
        // A computer that takes part on its own in the sessions of its master again (0.10.0).
        if (action == "save_computer" && q["type"].as_string() == "student_computer" &&
                q["available"].as_bool(false) && !status["roles"]["role"]["computer"]["available"].as_bool(true))
            return text("short_available", l);
        return std::string();
    }

    std::string confirmation_sentence(const std::string& action, const json& requests, const json& status, language l)
    {
        const std::string sensitive = sensitive_sentence(action, requests, status, l);
        if (!sensitive.empty())
            return sensitive;
        /*
            The changes of an administrator that move no data off this computer, said by what they do to the
            infrastructure: a statement of the page followed by the question, or a question of their own. The actions
            of the master on its pool are of the first tier since 0.14.0, the page asking its question before those
            that end or remove, and the elevated program says nothing more of them to an account that is no
            administrator, as of every change of that tier: a session or a version asks the consent of an
            administrator from a window without elevation when it takes up an export, which the service reads, said
            here, or a folder of this computer, which sensitive_sentence() says.
        */
        static const std::map<std::string, const char*> said = {{"remove_grant", "confirm_remove_grant"},
            {"forget_former", "confirm_forget_former"}, {"apply_update", "short_apply_update"},
            {"save", "short_grant"}};
        if (action == "create" || action == "new_version")
        {
            const json& q = requests.is_array() && requests.size() > 0 ? requests.elements()[0] : json();
            return q["master"]["start_from"].as_string().empty() ? std::string() :
                text(action == "create" ? "short_create" : "short_new_version", l);
        }
        const auto found = said.find(action);
        if (found == said.end())
            return std::string();
        std::string key = found->second;
        return key.compare(0, 8, "confirm_") == 0 ? say("short_confirm", l, {{"{w}", text(key, l)}}) : text(key, l);
    }

    action_requests requests_of(const std::string& action, const form& f, const json& status)
    {
        /*
            A service that does not answer takes no request: a form checked against no status could refuse a choice
            the page holds or send what the pool does not hold. The action is read on an empty status to know
            whether it is one of the pages.
        */
        if (!status.is_object())
        {
            const action_requests known = requests_of(action, f, json::object());
            return known.requests.size() > 0 || !known.refusal.empty() ? refused("no_service") : known;
        }
        json q = json::object();
        if (action == "save_policy")
        {
            bool pseudonymize = false, import_pseudonymize = false, local_documents = true, teacher_generation = true,
                teacher_documents = true;
            if (!typed_answer(f.field("pseudonymize"), pseudonymize) ||
                    !typed_answer(f.field("import_pseudonymize"), import_pseudonymize) ||
                    !typed_answer(f.field("local_documents"), local_documents) ||
                    !typed_answer(f.field("teacher_generation"), teacher_generation) ||
                    !typed_answer(f.field("teacher_documents"), teacher_documents))
                return refused("yes_no");
            if (const char* row = not_whole(f, {"max_file_mb"}))
                return refused_row("whole_number", row);
            // A quota of the day that does not read as a number would remove the bound: it is asked again.
            const long long daily = f.number("daily_transfer_mb", -1);
            if (daily < 0 || daily > (1LL << 24) || (daily > 0 && daily < 64))
                return refused_row("daily_quota_form", "daily_transfer_mb");
            /*
                The fields the page shows: the window keeps every other choice of the current policy. The families of
                documents are those of the chips, a family the component does not read refused: the families of the
                core (document_families()), which test_window_bounds checks.
            */
            static const std::vector<std::string> families_read = {"word", "powerpoint", "excel", "pdf", "text",
                "markdown", "html", "data", "code"};
            json families = json::array();
            for (const std::string& family : typed_list(f.field("families")))
            {
                if (std::find(families_read.begin(), families_read.end(), family) == families_read.end())
                    return refused_row("bad_family", "families");
                bool twice = false;
                for (const json& held : families.elements())
                    twice = twice || held.as_string() == family;
                if (!twice)
                    families.push_back(family);
            }
            json p = json::object();
            p["families"] = families;
            p["max_file_mb"] = clamped(f.number("max_file_mb", 25), 1, 4096);
            p["pseudonymize"] = pseudonymize;
            p["import_pseudonymize"] = import_pseudonymize;
            p["local_documents"] = local_documents;
            p["teacher_generation"] = teacher_generation;
            json licenses = json::array();
            for (const std::string& license : typed_list(f.field("refused_licenses")))
                licenses.push_back(license);
            p["refused_licenses"] = licenses;
            p["teacher_documents"] = teacher_documents;
            // What a subscription exchanges with the relay in a day at most, in megabytes, 0 for no bound (D31).
            p["daily_transfer_mb"] = daily;
            // A level chosen anew sets its floor and its bound; the window keeps those of the policy otherwise.
            if (f.protection_level >= 0 && f.protection_level < protection_level_count)
            {
                p["noise_floor"] = protection_levels[f.protection_level].noise_floor;
                p["max_epsilon"] = protection_levels[f.protection_level].max_epsilon;
            }
            q["type"] = "policy";
            q["fields"] = p;
            q["read"] = f.policy_read;
            return one(q);
        }
        if (action == "save_folders")
        {
            // The folders of the account of the window (D20), which it saves without the rights of an administrator.
            json included = json::array(), excluded = json::array();
            for (const std::string& folder : typed_list(f.field("included_folders")))
                included.push_back(folder);
            for (const std::string& folder : typed_list(f.field("excluded_folders")))
                excluded.push_back(folder);
            json folders = json::object();
            folders["included_folders"] = included;
            folders["excluded_folders"] = excluded;
            folders["import_folder"] = trimmed(f.field("import_folder"));
            /*
                An account that reads the folders of the former policy, which stay unseen, replaces them all with its
                own: folders that name none to read would read its whole profile instead.
            */
            const json& account = status["account"];
            if (account["former"].as_bool(false) && !account["own"].as_bool(false) && included.size() == 0 &&
                    (excluded.size() > 0 || !folders["import_folder"].as_string().empty()))
                return refused_row("folders_name_read", "included_folders");
            q["type"] = "account_folders";
            q["folders"] = folders;
            action_requests a = one(q);
            a.note = "folders_saved";
            return a;
        }
        if (action == "create" || action == "new_version")
        {
            /*
                A new schema of the pool opens from the entry "new schema" with its name, the first session of the
                pool opening its default schema; the next version of the schema chosen takes the rules of the page
                and starts from the state of that schema (D23, D24).
            */
            const bool pooled = status["roles"]["schemas"].size() > 0;
            // The name of a new schema, which a new version of a schema keeps.
            const std::string schema_name = action == "create" ? trimmed(f.field("schema_name")) : std::string();
            if (action == "new_version" && (f.schema.empty() || f.schema == new_schema))
                return refused("schema_pick");
            if (action == "create" && pooled && (f.schema != new_schema || schema_name.empty()))
                return refused("schema_pick_new");
            if (const char* row = not_whole(f, {"rounds", "round_minutes", "min_students", "min_contribution",
                    "sync_fragments", "adapter_rank", "dialogues", "samples", "synthetic_share"}))
                return refused_row("whole_number", row);
            json m = json::object();
            if (action == "create" && !schema_name.empty())
                m["schema"] = schema_name;
            const std::string title = trimmed(f.field("title"));
            const std::string architecture = typed_choice(f.field("architecture"));
            const std::string objective = typed_choice(f.field("objective"));
            const std::string folder = trimmed(f.field("data_folder"));
            if (objective != "foundation" && objective != "distillation" && objective != "fine_tuning" &&
                    objective != "adapters")
                return refused("bad_choice");
            m["title"] = title.empty() ? std::string("Albireo-Training") : title;
            m["architecture"] = architecture.empty() ? std::string("cygnus-s") : architecture;
            // Adapters fine-tune the model of Albireo chosen in its list, at the rank given.
            if (objective == "adapters")
            {
                const std::string model = trimmed(f.field("base_model"));
                if (model.empty() || model == "-")
                    return refused("pick_base_model");
                json adapters = json::object();
                adapters["rank"] = clamped(f.number("adapter_rank", 16), 1, 256);
                adapters["alternate"] = typed_choice(f.field("adapter_exact")) != "no";
                m["base_model"] = model;
                m["adapters"] = adapters;
            }
            m["objective"] = objective == "adapters" ? std::string("fine_tuning") : objective;
            if (!folder.empty())
                m["data_folder"] = folder;
            /*
                The documents of this computer the tokenizer of a new session of a Cygnus learns on (0.11.0), which
                stay on it; a version keeps the tokenizer of its schema, and a model of Albireo or an export taken up
                the tokenizer of its own.
            */
            const std::string tokenizer_folder = action == "create" ? trimmed(f.field("tokenizer_folder")) :
                std::string();
            if (!tokenizer_folder.empty())
            {
                if (objective == "adapters" || !trimmed(f.field("start_from")).empty() || architecture == "cygnus-test")
                    return refused_row("tokenizer_folder_unused", "tokenizer_folder");
                m["tokenizer_folder"] = tokenizer_folder;
            }
            // A version goes on from the state of its schema: the export a new session takes up is read for it alone.
            const std::string taken_up = action == "create" ? trimmed(f.field("start_from")) : std::string();
            if (!taken_up.empty())
                m["start_from"] = taken_up;
            m["rounds"] = std::max<long long>(1, f.number("rounds", 40));
            m["round_seconds"] = std::max<long long>(60, 60 * clamped(f.number("round_minutes", 60), 1, 1LL << 20));
            m["min_students"] = std::max<long long>(1, f.number("min_students", 2));
            m["secure_aggregation"] = typed_choice(f.field("secure_aggregation")) == "yes";
            // The contribution under which a student leaves the session, given in percent (D31).
            m["min_contribution"] = static_cast<double>(clamped(f.number("min_contribution", 0), 0, 90)) / 100.0;
            // The fragments of the model the iterations synchronize in turn (0.16.0), one for the exact aggregation.
            const long long fragments = clamped(f.number("sync_fragments", 1), 1, 64);
            if (fragments > 1 && objective == "adapters" && typed_choice(f.field("adapter_exact")) != "no")
                return refused_row("fragments_with_exact", "sync_fragments");
            m["fragments"] = fragments;
            m["inner_steps"] = 20;
            /*
                A distillation whose students write their dialogues with the teachers of the page, each student
                writing as many with each teacher it receives, in the languages of the page; a fine tuning, of
                adapters or of an export, whose students write their examples so (D30); a foundation whose students
                write texts on their documents, which they learn beside them within the share of the page (D18). On
                their documents as well, the students write on passages the tasks of the page, each question taking
                the answers of the page, among which the teacher chooses as a judge, the pairs of the answer chosen
                and of one set aside kept when the page asks it.
            */
            const bool students_write = typed_choice(f.field("students_write")) == "yes";
            const bool documents = typed_choice(f.field("students_documents")) == "yes";
            const bool texts = objective == "foundation";
            // The folder of the data of a session whose students write serves only to train its tokenizer (0.11.0).
            if (students_write && !folder.empty() && !tokenizer_folder.empty())
                return refused_row("tokenizer_folder_with_data", "tokenizer_folder");
            if (documents && !students_write)
                return refused("documents_need_students");
            if (texts && students_write && !documents)
                return refused("foundation_needs_documents");
            if (students_write)
            {
                json teachers, tasks;
                const std::string rule = typed_choice(f.field("teacher_rule"));
                if (!typed_teachers(f.field("teachers"), teachers) || (rule != "draw" && rule != "assigned"))
                    return refused("bad_choice");
                if (documents && !typed_tasks(f.field("tasks"), f.field("languages"), tasks, texts))
                    return refused_row(texts ? "bad_text_tasks" : "bad_tasks", "tasks");
                if (teachers.size() == 0)
                    return refused("no_teacher");
                const long long samples = clamped(f.number("samples", 1), 1, 4);
                const bool preferences = typed_choice(f.field("preferences")) == "yes";
                if (preferences && (samples < 2 || texts))
                    return refused("preferences_need_samples");
                // The probabilities of the teachers go with the answers of dialogues, which adapters learn without
                // them (0.17.0).
                const bool probabilities = typed_choice(f.field("teacher_probabilities")) == "yes";
                if (probabilities && texts)
                    return refused_row("probabilities_need_dialogues", "teacher_probabilities");
                if (probabilities && objective == "adapters")
                    return refused_row("probabilities_without_adapters", "teacher_probabilities");
                json generation = json::object(), languages = json::array();
                generation["dialogues"] = clamped(f.number("dialogues", 500), 10, 100000);
                for (const std::string& language : typed_list(f.field("languages")))
                    languages.push_back(lowered(language));
                if (languages.size() > 0)
                    generation["languages"] = languages;
                // The answers and the passages after the window of the architecture, or after the 1024 tokens of an
                // example of adapters, a passage, its task and an answer fitting in it.
                const bool adapted = objective == "adapters";
                generation["max_answer_tokens"] = adapted ? 256 : architecture == "cygnus-m" ? 640 :
                    architecture == "cygnus-test" ? 64 : 192;
                if (documents)
                {
                    generation["documents"] = true;
                    generation["tasks"] = tasks;
                    generation["passage_chars"] = adapted ? 600 : architecture == "cygnus-m" ? 1500 :
                        architecture == "cygnus-test" ? 200 : 500;
                }
                if (samples > 1)
                    generation["samples"] = samples;
                if (preferences)
                    generation["preferences"] = true;
                if (probabilities)
                    generation["probabilities"] = true;
                // The share of the texts in what the students of a foundation learn, given in percent.
                if (texts)
                {
                    generation["texts"] = true;
                    generation["share"] = static_cast<double>(clamped(f.number("synthetic_share", 25), 5, 50)) /
                        100.0;
                }
                m["teachers"] = teachers;
                m["teacher_rule"] = rule;
                m["generation"] = generation;
            }
            q["type"] = action == "create" ? "master_create" : "master_version";
            if (action == "new_version")
            {
                q["session"] = f.schema;
                // The students of the schema read their documents anew (D15).
                if (typed_choice(f.field("reset_data")) == "yes")
                    q["reset_data"] = true;
            }
            q["master"] = m;
            return one(q);
        }
        // The actions on a schema of the pool, refused on the entry of a new schema, which holds no session yet.
        if (f.schema == new_schema && (action == "accept" || action == "assign" || action == "assign_teacher" ||
                action == "pause" || action == "resume" || action == "dissolve" || action == "purge" ||
                action == "destroy_schema" || action == "export"))
            return refused("schema_pick");
        if (action == "accept")
        {
            // The requests the schema shown keeps for a decision, 64 at a time, which one confirmation takes.
            action_requests r;
            const json& roles = status["roles"];
            if (roles.is_object())
                for (const json& p : shown_master(roles, f.schema)["pending"].elements())
                {
                    if (r.requests.size() == 64)
                    {
                        r.note = "assign_first";
                        break;
                    }
                    json a = json::object();
                    a["type"] = "master_accept";
                    a["key"] = p["key"].as_string();
                    r.requests.push_back(a);
                }
            if (r.requests.size() == 0)
                r.refusal = "no_pending";
            return r;
        }
        if (action == "assign" || action == "exclude" || action == "readmit")
        {
            /*
                The computers chosen in the list, each where the action applies to where it stands, the others left
                as they are (0.10.0): a schema chosen takes any computer of the pool that is not excluded, moved
                there at once. None that fits refuses the action.
            */
            std::vector<pool_entry> chosen = f.chosen_all;
            if (chosen.empty() && !f.chosen.state.empty())
                chosen.push_back(f.chosen);
            action_requests r;
            std::set<std::string> taken;
            for (const pool_entry& c : chosen)
            {
                const bool waiting = c.state == "waiting" || c.state == "returning";
                const bool assignable = !c.identity.empty() && c.state != "excluded";
                const bool fits = !c.state.empty() && (action == "assign" ? (f.schema.empty() ? waiting :
                    assignable) : action == "readmit" ? c.state == "excluded" :
                    (c.state != "excluded" && c.state != "leaving"));
                // A computer listed twice, or beyond the 64 one confirmation takes, is asked once.
                if (!fits || !taken.insert(c.identity + "|" + c.key).second || r.requests.size() == 64)
                    continue;
                json one_request = json::object();
                if (action == "readmit")
                {
                    one_request["type"] = "master_readmit";
                    one_request["identity"] = c.identity;
                }
                else if (action == "assign" && !f.schema.empty())
                {
                    one_request["type"] = "master_assign";
                    one_request["identity"] = c.identity;
                    one_request["session"] = f.schema;
                }
                else
                {
                    one_request["type"] = action == "assign" ? "master_accept" : "master_exclude";
                    one_request["key"] = c.key;
                }
                r.requests.push_back(one_request);
            }
            if (r.requests.size() == 0)
                return refused("pick_student");
            return r;
        }
        if (action == "assign_teacher")
        {
            // The member chosen in the list, of the schema shown, and the teacher chosen among those of that schema.
            const pool_entry& c = f.chosen;
            if (c.key.empty() || (c.state != "assigned" && c.state != "joining"))
                return refused("pick_student");
            // The ranks of the list are those of the teachers of the schema shown: a member of another schema waits
            // for its own schema to be chosen.
            if (status["roles"].is_object() &&
                    c.session != shown_master(status["roles"], f.schema)["session"].as_string())
                return refused("teacher_schema");
            if (f.teacher_rank < -1)
                return refused("pick_teacher");
            q["type"] = "master_teacher";
            q["key"] = c.key;
            q["rank"] = f.teacher_rank;
            return one(q);
        }
        if (action == "pause" || action == "resume" || action == "dissolve" || action == "purge")
        {
            q["type"] = action == "pause" ? "master_pause" : action == "resume" ? "master_resume" :
                action == "dissolve" ? "master_dissolve" : "master_purge";
            if (!f.schema.empty())
                q["session"] = f.schema;
            return one(q);
        }
        if (action == "destroy_schema")
        {
            if (f.schema.empty())
                return refused("schema_pick");
            q["type"] = "master_destroy";
            q["session"] = f.schema;
            return one(q);
        }
        if (action == "save_computer")
        {
            const std::string name = trimmed(f.field("computer_name"));
            bool clean = name.size() <= 64;
            for (const char ch : name)
                clean = clean && static_cast<unsigned char>(ch) >= 0x20 && ch != 0x7f;
            if (!clean)
                return refused("name_form");
            q["type"] = "student_computer";
            q["name"] = name;
            q["available"] = typed_choice(f.field("available")) != "no";
            return one(q);
        }
        if (action == "generate")
        {
            // The teachers as model or model:weight, separated by semicolons; the length of the answers and of the
            // passages after the window of the architecture.
            json teachers;
            if (!typed_teachers(f.field("teachers"), teachers))
                return refused("bad_choice");
            if (teachers.size() == 0)
                return refused("no_teacher");
            if (const char* row = not_whole(f, {"dialogues", "samples"}))
                return refused_row("whole_number", row);
            // The answers a judge chooses among, and the pairs of preference (D18).
            const long long samples = clamped(f.number("samples", 1), 1, 4);
            const bool preferences = typed_choice(f.field("preferences")) == "yes";
            if (preferences && samples < 2)
                return refused("preferences_need_samples");
            const std::string architecture = typed_choice(f.field("architecture"));
            json settings = json::object(), languages = json::array();
            settings["dialogues"] = clamped(f.number("dialogues", 500), 10, 100000);
            for (const std::string& language : typed_list(f.field("languages")))
                languages.push_back(lowered(language));
            if (languages.size() > 0)
                settings["languages"] = languages;
            settings["max_answer_tokens"] = architecture == "cygnus-m" ? 640 : architecture == "cygnus-test" ? 64 : 192;
            settings["passage_chars"] = architecture == "cygnus-m" ? 1500 : architecture == "cygnus-test" ? 200 : 500;
            // The tasks on the passages of the folder of the data (D30), those of the component when none is typed.
            if (!typed_list(f.field("tasks")).empty())
            {
                json tasks;
                if (!typed_tasks(f.field("tasks"), f.field("languages"), tasks))
                    return refused_row("bad_tasks", "tasks");
                settings["tasks"] = tasks;
            }
            if (samples > 1)
                settings["samples"] = samples;
            if (preferences)
                settings["preferences"] = true;
            // The probabilities of the teachers, given with the answers they write (0.17.0).
            if (typed_choice(f.field("teacher_probabilities")) == "yes")
                settings["probabilities"] = true;
            q["type"] = "distillation_start";
            q["settings"] = settings;
            q["teachers"] = teachers;
            const std::string folder = trimmed(f.field("data_folder"));
            if (!folder.empty())
                q["data_folder"] = folder;
            return one(q);
        }
        // The configuration of the students, from the parts of the settings of this computer ticked (0.14.0).
        if (action == "give_configuration")
        {
            json parts = json::array();
            for (const std::string& part : typed_list(f.field("managed_parts")))
                if (part == "policy" || part == "folders" || part == "activity" || part == "collection" ||
                        part == "available")
                    parts.push_back(part);
            if (parts.size() == 0)
                return refused("managed_parts_none");
            q["type"] = "managed_save";
            q["parts"] = parts;
            return one(q);
        }
        // The file of the installation of the students, written in the folder chosen by the window (0.14.0).
        if (action == "student_setup")
        {
            if (f.folder.empty())
                return refused("pick_folder_setup");
            q["type"] = "master_student_setup";
            return one(q);
        }
        if (action == "save_managed_follow")
        {
            q["type"] = "managed_follow";
            q["follow"] = typed_choice(f.field("managed_follow")) != "no";
            return one(q);
        }
        if (action == "export")
        {
            if (f.folder.empty())
                return refused("pick_folder");
            q["type"] = "master_export";
            q["folder"] = f.folder;
            if (!f.schema.empty())
                q["session"] = f.schema;
            return one(q);
        }
        if (action == "join")
        {
            q["type"] = "student_join";
            q["student"] = json::object();
            return one(q);
        }
        if (action == "save" || action == "remove_grant")
        {
            // The service never gives the grant back: an empty field keeps the grant in place, which the action of
            // its removal alone takes away, the address of the relay kept as the service holds it.
            json r = json::object();
            r["url"] = action == "remove_grant" ? status["relay"]["url"].as_string() :
                trimmed(f.field("relay_url"));
            if (action == "remove_grant")
                r["grant"] = std::string();
            else if (!trimmed(f.field("grant")).empty())
                r["grant"] = trimmed(f.field("grant"));
            q["type"] = "relay";
            q["settings"] = r;
            return one(q);
        }
        if (action == "enable" || action == "disable")
        {
            q["type"] = "enable";
            q["on"] = action == "enable";
            return one(q);
        }
        // The collection of the documents in the background (0.11.0): a start takes a pass at once.
        if (action == "collection_start" || action == "collection_stop")
        {
            q["type"] = "collection";
            q["run"] = action == "collection_start";
            action_requests r = one(q);
            r.note = action == "collection_start" ? "collection_started" : "collection_stopped";
            return r;
        }
        if (action == "save_resources")
        {
            // The settings the service gives are the ground of the rows: the rules no row shows, the schedule, keep
            // their values.
            if (!status["resources"].is_object())
                return refused("no_service");
            std::string row;
            const json settings = resources_of(f.fields, status["resources"], row);
            if (!row.empty() || !settings.is_object())
            {
                action_requests r = refused("resource_bounds");
                r.row = row;
                return r;
            }
            q["type"] = "resources";
            q["settings"] = settings;
            return one(q);
        }
        if (action == "apply_update" || action == "download_update")
        {
            // The version the state of the updates names: the one staged, or the one the feed announces over a
            // metered connection.
            const icon_view v = view_of_icon(status, json(), 0, false);
            const std::string version = action == "apply_update" ? v.ready : v.download;
            if (version.empty())
                return refused("no_update");
            q["type"] = action == "apply_update" ? "update_apply" : "update_download";
            q["version"] = version;
            return one(q);
        }
        if (action == "follow")
        {
            const std::string named = typed_choice(f.field("master_fingerprint"));
            if (named.size() != 64 || named.find_first_not_of("0123456789abcdef") != std::string::npos)
                return refused("fingerprint_form");
            q["type"] = "master_pin";
            q["fingerprint"] = named;
            return one(q);
        }
        // The actions that send their request alone.
        static const std::map<std::string, std::string> plain = {{"stop_generation", "distillation_stop"},
            {"clear_generation", "distillation_clear"}, {"show_key", "master_key"}, {"leave", "student_leave"},
            {"lead", "master_become"}, {"relinquish", "master_relinquish"}, {"selftest", "selftest"},
            {"purge_datasets", "student_datasets_purge"}, {"forget_former", "former_folders_clear"},
            {"check_updates", "update_check"}, {"purge_journal", "journal_purge"}};
        const auto at = plain.find(action);
        if (at == plain.end())
            return action_requests();
        q["type"] = at->second;
        return one(q);
    }
}
}
}
