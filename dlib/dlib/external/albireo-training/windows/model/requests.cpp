// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "requests.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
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
            p["max_file_mb"] = clamped(f.number("max_file_mb", 64), 1, 4096);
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
                    "adapter_rank", "dialogues", "samples", "synthetic_share"}))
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
            // The computer chosen in the list, when the action applies to where it stands: a schema chosen takes any
            // computer of the pool that is not excluded, moved there at once.
            const pool_entry& c = f.chosen;
            const bool chosen = !c.state.empty();
            const bool waiting = c.state == "waiting" || c.state == "returning";
            const bool assignable = !c.identity.empty() && c.state != "excluded";
            const bool fits = chosen && (action == "assign" ? (f.schema.empty() ? waiting : assignable) :
                action == "readmit" ? c.state == "excluded" : (c.state != "excluded" && c.state != "leaving"));
            if (!fits)
                return refused("pick_student");
            if (action == "readmit")
            {
                q["type"] = "master_readmit";
                q["identity"] = c.identity;
            }
            else if (action == "assign" && !f.schema.empty())
            {
                q["type"] = "master_assign";
                q["identity"] = c.identity;
                q["session"] = f.schema;
            }
            else
            {
                q["type"] = action == "assign" ? "master_accept" : "master_exclude";
                q["key"] = c.key;
            }
            return one(q);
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
            q["type"] = "distillation_start";
            q["settings"] = settings;
            q["teachers"] = teachers;
            const std::string folder = trimmed(f.field("data_folder"));
            if (!folder.empty())
                q["data_folder"] = folder;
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
        if (action == "resources_defaults")
        {
            /*
                The rules the service draws from this computer (host_defaults()) over the settings it holds now: the
                other rules, the schedule among them, keep their values.
            */
            const json& defaults = status["resource_defaults"];
            if (!status["resources"].is_object() || !defaults.is_object())
                return refused("no_service");
            json settings = status["resources"];
            for (const char* name : {"cpu_cap_percent", "memory_floor", "cpu_max_celsius", "gpu_cap_percent"})
                if (defaults.contains(name))
                    settings[name] = defaults[name];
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
            {"inventory", "inventory"}, {"lead", "master_become"}, {"selftest", "selftest"},
            {"purge_datasets", "student_datasets_purge"}, {"forget_former", "former_folders_clear"},
            {"check_updates", "update_check"}};
        const auto at = plain.find(action);
        if (at == plain.end())
            return action_requests();
        q["type"] = at->second;
        action_requests r = one(q);
        // The inventory asked waits for the rules of the activity, which the service follows.
        if (action == "inventory")
            r.note = "inventory_asked";
        return r;
    }

    namespace
    {
        // A value as the administrator reads it: the characters that would change how the line reads, named.
        std::string shown(const std::string& text)
        {
            std::string out;
            for (size_t k = 0; k < text.size();)
            {
                const unsigned char c = static_cast<unsigned char>(text[k]);
                size_t n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
                unsigned long cp = n == 1 ? c : n == 2 ? (c & 0x1F) : n == 3 ? (c & 0x0F) : (c & 0x07);
                bool valid = n > 0 && k + n <= text.size();
                for (size_t m = 1; valid && m < n; ++m)
                {
                    const unsigned char d = static_cast<unsigned char>(text[k + m]);
                    valid = (d & 0xC0) == 0x80;
                    cp = (cp << 6) | (d & 0x3F);
                }
                // An encoding longer than needed, a surrogate or a value beyond Unicode is no character.
                valid = valid && !(n == 2 && cp < 0x80) && !(n == 3 && cp < 0x800) && !(n == 4 && cp < 0x10000) &&
                    !(cp >= 0xD800 && cp <= 0xDFFF) && cp <= 0x10FFFF;
                if (!valid)
                {
                    out += "<?>";
                    ++k;
                    continue;
                }
                /*
                    Named: the controls, the formats (marks of direction, joiners, tags), the separators of lines, the
                    spaces other than the space, the fillers and selectors that show nothing, and "<", so that a name
                    reads as no character typed.
                */
                const bool hidden = cp < 0x20 || cp == 0x3C || (cp >= 0x7F && cp <= 0xA0) || cp == 0xAD ||
                    cp == 0x34F || cp == 0x61C || cp == 0x115F || cp == 0x1160 || cp == 0x1680 || cp == 0x180E ||
                    (cp >= 0x2000 && cp <= 0x200F) || (cp >= 0x2028 && cp <= 0x202F) ||
                    (cp >= 0x205F && cp <= 0x206F) || cp == 0x3000 || cp == 0x3164 || (cp >= 0xFE00 && cp <= 0xFE0F) ||
                    cp == 0xFEFF || cp == 0xFFA0 || (cp >= 0xFFF9 && cp <= 0xFFFB) ||
                    (cp >= 0xE0000 && cp <= 0xE007F) || (cp >= 0xE0100 && cp <= 0xE01EF);
                if (hidden)
                {
                    char name[16];
                    std::snprintf(name, sizeof(name), "<U+%04lX>", cp);
                    out += name;
                }
                else
                    out.append(text, k, n);
                k += n;
            }
            return out;
        }

        std::string shown(const json& value)
        {
            return shown(value.is_string() ? value.as_string() : value.dump());
        }

        // The values of a request by name, in its order: a scalar, or the elements of a list of values, as shown
        // and in their JSON form, by which they are compared.
        struct flat_value
        {
            std::string name;
            bool list = false;
            std::vector<std::string> values, raw;
        };

        void flatten(const json& value, const std::string& name, std::vector<flat_value>& out)
        {
            if (value.is_object() && value.size() > 0)
            {
                for (const auto& member : value.items())
                    flatten(member.second, name.empty() ? shown(member.first) : name + "." + shown(member.first),
                        out);
                return;
            }
            if (value.is_array())
            {
                bool values = true;
                for (const json& e : value.elements())
                    values = values && !e.is_object() && !e.is_array();
                if (!values)
                {
                    size_t k = 0;
                    for (const json& e : value.elements())
                        flatten(e, name + "[" + std::to_string(k++) + "]", out);
                    return;
                }
                flat_value f;
                f.name = name;
                f.list = true;
                for (const json& e : value.elements())
                {
                    f.values.push_back(shown(e));
                    f.raw.push_back(e.dump());
                }
                out.push_back(f);
                return;
            }
            flat_value f;
            f.name = name;
            f.values.push_back(value.is_object() ? std::string("{}") : shown(value));
            f.raw.push_back(value.dump());
            out.push_back(f);
        }

        void all_lines(const std::vector<flat_value>& values, language l, std::vector<std::string>& lines)
        {
            for (const flat_value& f : values)
            {
                if (f.list && f.values.empty())
                    lines.push_back(f.name + colon(l) + "[]");
                for (const std::string& v : f.values)
                    lines.push_back(f.name + colon(l) + v);
            }
        }

        // What changes from before to after, the order of a list left aside.
        void changed_lines(const std::vector<flat_value>& before, const std::vector<flat_value>& after, language l,
            std::vector<std::string>& lines)
        {
            const auto find = [](const std::vector<flat_value>& in, const std::string& name) -> const flat_value* {
                for (const flat_value& f : in)
                    if (f.name == name)
                        return &f;
                return nullptr;
            };
            for (const flat_value& a : after)
            {
                const flat_value* b = find(before, a.name);
                if (b && !a.list && !b->list)
                {
                    if (a.raw[0] != b->raw[0])
                        lines.push_back(a.name + colon(l) + b->values[0] + " -> " + a.values[0]);
                    continue;
                }
                std::multiset<std::string> was, now(a.raw.begin(), a.raw.end());
                if (b)
                    was.insert(b->raw.begin(), b->raw.end());
                for (size_t k = 0; k < a.values.size(); ++k)
                    if (!was.count(a.raw[k]))
                        lines.push_back(a.name + colon(l) + "+ " + a.values[k]);
                if (b)
                    for (size_t k = 0; k < b->values.size(); ++k)
                        if (!now.count(b->raw[k]))
                            lines.push_back(a.name + colon(l) + "- " + b->values[k]);
            }
            for (const flat_value& b : before)
                if (!find(after, b.name))
                    for (const std::string& v : b.values)
                        lines.push_back(b.name + colon(l) + "- " + v);
        }
    }

    std::vector<std::string> request_lines(const json& request, language l, const json& before)
    {
        std::vector<std::string> lines;
        for (const auto& member : request.items())
        {
            // The type names the request, and the settings it was built over ("base") match those shown, which
            // the elevated program checks before it shows the change.
            if (member.first == "type" || member.first == "base")
                continue;
            std::vector<flat_value> now;
            flatten(member.second, shown(member.first), now);
            if (before.is_object() && before.contains(member.first))
            {
                std::vector<flat_value> was;
                flatten(before[member.first], shown(member.first), was);
                std::vector<std::string> changed;
                changed_lines(was, now, l, changed);
                if (!changed.empty())
                {
                    lines.insert(lines.end(), changed.begin(), changed.end());
                    continue;
                }
            }
            all_lines(now, l, lines);
        }
        return lines;
    }

    std::string request_summary(const json& request, language l, const json& before)
    {
        std::string out;
        for (const std::string& line : request_lines(request, l, before))
            out += line + "\n";
        return out;
    }
}
}
}
