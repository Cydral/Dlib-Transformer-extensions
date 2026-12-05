// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    Checks the portable model of the windows of the component (windows/model):
        test_window_model
    The icon of the zone of notification (icon_view.h): the service away, an update under way names its version,
    its step and the share of its copy, the frames off and at rest in turn, while its installer runs or within ten
    minutes of its last change; a progress out of its form, too old or of another operation is ignored. The
    service answering, the component off, at work, leading a session or waiting shows its frames and its state, an
    update ready marks the frame at rest, an update that installs blinks, and the last check of the updates says
    its failure in its words. The texts (texts.h): every key in its five languages, the marks replaced in one pass,
    the labels and the decimals as each language writes them. The pages (layout.h): every row, card, unit and
    action named by a text. The requests (requests.h): the values typed, the policy, the sessions of the master,
    its pool and the other actions, and the reason none is sent. The sentences (sentences.h): the pages as the
    service answers, the lines of the pool and of the schemas, in English and in French.
*/

#include <cstdio>
#include <limits>
#include <set>
#include <string>
#include <vector>

#include "../windows/model/icon_view.h"
#include "../windows/model/layout.h"
#include "../windows/model/lists.h"
#include "../windows/model/requests.h"
#include "../windows/model/sentences.h"
#include "../windows/model/texts.h"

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

    // Whether the text holds the part.
    bool has(const std::string& text, const std::string& part)
    {
        return text.find(part) != std::string::npos;
    }

    void texts_of_the_windows()
    {
        const std::vector<std::string> keys = text_keys();
        std::string untranslated;
        for (const std::string& k : keys)
            for (int l = 0; l < 5; ++l)
                if (!translated(k, static_cast<language>(l)))
                    untranslated += " " + k + "/" + code_of(static_cast<language>(l));
        check(keys.size() > 300 && untranslated.empty() && !translated("no such key", language::english),
            "every text of the table has its five languages, none borrowed from English" + untranslated);
        check(text("tab_student", language::french) == "\xC3\x89l\xC3\xA8ve" &&
            text("tab_student", language::german) == "Sch\xC3\xBCler" && text("no such key", language::italian) ==
            "no such key", "a text in its language, and the key itself for a text the table does not hold");
        check(say("install_update", language::english, {{"{v}", "0.2.1 {v}"}}) ==
            "Install version 0.2.1 {v} and restart (a few minutes)", "the marks are replaced once, in one pass");
        check(label("folder", language::english) == "Folder: " && label("folder", language::french) == "Dossier : ",
            "a label ends with a colon, after a space in French");
        check(decimal(1.25, 1, language::english) == "1.2" || decimal(1.25, 1, language::english) == "1.3",
            "a decimal rounds to its digits");
        check(decimal(3.5, 2, language::french) == "3,50" && decimal(3.5, 2, language::english) == "3.50" &&
            decimal(std::numeric_limits<double>::infinity(), 2, language::english) == "-",
            "the decimals after a comma outside English, a dash for a value that is no number");
        check(language_of_code("fr-FR") == language::french && language_of_code("es") == language::spanish &&
            language_of_code("pt") == language::english && std::string(code_of(language::german)) == "de",
            "the languages by their codes, English for any other");
    }

    void lists_of_the_rows()
    {
        const json models = json::parse_or_null(R"([{"id": "m-held", "installed": true, "served": true},
            {"id": "m-far", "name": "Far", "publisher": "Org", "license": "MIT"}])");
        const choice_list picks = teacher_pick_list(models, language::english);
        check(picks.values == std::vector<std::string>({"m-held", "m-far"}) && picks.lines[0] == "m-held   (" +
            text("installed", language::english) + ", " + text("served", language::english) + ")" &&
            picks.lines[1] == "m-far   (" + text("to_download", language::english) + ")",
            "every model of Albireo may teach, held or to download, served or not");
        const choice_list bases = base_model_list(models);
        check(bases.values == std::vector<std::string>({"-", "m-held"}) && bases.index_of("m-far") == -1,
            "only a model Albireo holds is adapted, after the line for none");
        check(architecture_list(json::parse_or_null(R"(["cygnus-s", "cygnus-m"])")).lines.size() == 2 &&
            architecture_list(json()).lines.empty(), "the architectures the service holds, none without a list");
        json roles = json::parse_or_null(R"({"schemas": [{"session": "s2", "schema": "legal", "version": 2},
            {"session": "s1", "schema": "main", "default": true, "teachers": [{"model": "m-far"}, {"model": "m-x"}]}],
            "master": {"session": "s1", "teachers": [{"model": "m-far"}, {"model": "m-x"}]}})");
        const choice_list schemas = schema_list(roles, language::english);
        check(schemas.values == std::vector<std::string>({"s1", "s2", ""}) &&
            schemas.lines[2] == text("schema_new", language::english) && schemas.index_of("s2") == 1,
            "the schemas, the default first, then the entry of a new one");
        const choice_list teachers = teacher_list(roles, "", models, language::english);
        check(teachers.values == std::vector<std::string>({"-1", "0", "1"}) &&
            teachers.lines[0] == text("teacher_draw", language::english) && teachers.lines[1] == "1. Far, Org, MIT" &&
            teachers.lines[2] == "2. m-x" && teacher_list(roles, "s2", models, language::english).lines.size() == 1,
            "the teachers of the schema shown by their rank from 1 and their names, after the draw");
        int level = -2;
        const choice_list levels = protection_list(5.5, 10, language::english, level);
        check(levels.lines.size() == 4 && level == 1 && levels.values[1] == "1", "a policy of a level shows it");
        const choice_list own = protection_list(7, 0, language::french, level);
        check(own.lines.size() == 5 && level == 4 && own.values[4] == "own" &&
            own.lines[4] == say("protection_own", language::french, {{"{n}", "7,00"}, {"{e}", "-"}}),
            "a policy of no level shows its own values after the four levels");
        bool folders = true;
        const json policy = json::parse_or_null(R"({"pseudonymize": false, "refused_licenses": ["a", "b"],
            "max_file_mb": 12, "daily_transfer_mb": 128})");
        std::map<std::string, std::string> v = policy_values(policy, folders);
        check(!folders && !v.count("included_folders") && v["pseudonymize"] == "no" && v["local_documents"] == "yes" &&
            v["refused_licenses"] == "a; b" && v["max_file_mb"] == "12" && v["daily_transfer_mb"] == "128",
            "the policy fills its rows, its folders left out unless the service gives them");
        json with_folders = policy;
        with_folders["included_folders"] = json::parse_or_null(R"(["C:\\Docs"])");
        with_folders["excluded_folders"] = json::array();
        v = policy_values(with_folders, folders);
        check(folders && v["included_folders"] == "C:\\Docs" && v["excluded_folders"].empty() &&
            policy_values(json(), folders).empty() && !folders, "the folders when the service gives them, nothing "
            "without a policy");
        pool_entry e;
        e.identity = "id-1";
        e.state = "waiting";
        const choice_list pool = pool_list({e}, language::english);
        check(pool.values == std::vector<std::string>({"id-1"}) && pool.lines[0] == pool_line(e, language::english),
            "each computer of the pool stands for its identity");
    }

    void pages_of_the_windows()
    {
        const std::vector<std::string> keys = text_keys();
        const std::set<std::string> known(keys.begin(), keys.end());
        std::vector<std::string> missing;
        std::set<std::string> labels;
        size_t duplicates = 0;
        for (const row_spec& r : rows())
        {
            for (const char* k : {r.label, r.group, r.unit})
                if (*k && !known.count(k))
                    missing.push_back(k);
            // The line under each row, which the window of the icon writes.
            if (!known.count(std::string(r.label) + "_hint"))
                missing.push_back(std::string(r.label) + "_hint");
            if (!labels.insert(r.label).second)
                ++duplicates;
        }
        for (const action_spec& a : actions())
            if (!known.count(a.label))
                missing.push_back(a.label);
        for (int p = 0; p < page_count; ++p)
            for (const char* k : {page_key(static_cast<page>(p)), page_note_key(static_cast<page>(p))})
                if (!known.count(k))
                    missing.push_back(k);
        std::string named;
        for (const std::string& m : missing)
            named += " " + m;
        check(missing.empty() && duplicates == 0 && rows().size() > 30 && actions().size() > 20,
            "every row, its hint, card, unit, action and page is named by a text, each row once" + named);
        // Every action of the pages is one the requests know: none answers with neither a request nor a reason.
        form f;
        size_t silent = 0;
        for (const action_spec& a : actions())
        {
            const action_requests r = requests_of(a.label, f, json::object());
            if (r.requests.size() == 0 && r.refusal.empty())
                ++silent;
        }
        check(silent == 0 && requests_of("no such action", f, json::object()).refusal.empty() &&
            requests_of("no such action", f, json::object()).requests.size() == 0,
            "every action of the pages gives requests or a reason, an unknown action neither");
        // While the service does not answer, every action of the pages says so and sends nothing.
        size_t told = 0;
        for (const action_spec& a : actions())
        {
            const action_requests r = requests_of(a.label, f, json());
            told += r.refusal == "no_service" && r.requests.size() == 0 ? 1 : 0;
        }
        check(told == actions().size() && requests_of("no such action", f, json()).refusal.empty() &&
            requests_of("no such action", f, json()).requests.size() == 0,
            "while the service does not answer, every action of the pages says so and sends nothing");
        // Every reason and note the requests give has its text, which the windows show.
        std::string unnamed;
        for (const char* k : {"no_service", "yes_no", "daily_quota_form", "schema_pick", "schema_pick_new",
                "bad_choice", "pick_base_model", "documents_need_students", "bad_tasks", "no_teacher", "no_pending",
                "pick_student", "pick_teacher", "name_form", "fingerprint_form", "pick_folder", "assign_first"})
            if (!known.count(k))
                unnamed += std::string(" ") + k;
        check(unnamed.empty(), "every reason a request gives is named by a text" + unnamed);
        check(asks_a_choice("pick_student") && asks_a_choice("pick_folder") && !asks_a_choice("yes_no") &&
            !asks_a_choice("bad_tasks"), "a reason asks for a choice, or tells of a value out of its form");
    }

    // An element of an array read through a constant reference, as the json of the component reads them.
    const json& c(const json& j)
    {
        return j;
    }

    // The first request an action sends.
    const json& first(const action_requests& r)
    {
        return c(r.requests)[size_t(0)];
    }

    void typed_values()
    {
        bool v = false;
        check(typed_list(" a ; b;;c ") == std::vector<std::string>({"a", "b", "c"}) && typed_list("").empty() &&
            typed_list(" ; ").empty(), "a list keeps its items without their spaces, and no empty item");
        check(typed_answer(" Oui ", v) && v && typed_answer("S\xC3\x8C", v) && v && typed_answer("s\xC3\xAD", v) && v &&
            typed_answer("NEIN", v) && !v && typed_answer("0", v) && !v && !typed_answer("peut-\xC3\xAA" "tre", v) &&
            !typed_answer("", v), "yes and no read in the five languages, anything else refused");
        json teachers;
        check(typed_teachers("model-a; model-b:2.5", teachers) && teachers.size() == 2 &&
            c(teachers)[size_t(0)]["model"].as_string() == "model-a" && !c(teachers)[size_t(0)].contains("weight") &&
            c(teachers)[size_t(1)]["weight"].as_double() == 2.5 && !typed_teachers("model-a:0", teachers) &&
            !typed_teachers("model-a:x", teachers) && !typed_teachers("model-a:", teachers),
            "the teachers read with their weights, a weight that is no positive number refused");
        check(!typed_teachers(":2", teachers) && typed_teachers("m1 :2", teachers) &&
            c(teachers)[size_t(0)]["model"].as_string() == "m1", "a teacher names its model, without its spaces");
        json tasks;
        check(typed_tasks("Summary; questions", "fr;en", tasks) && tasks.size() == 2 &&
            c(tasks)[size_t(0)].as_string() == "summary" && !typed_tasks("summary; summary", "", tasks) &&
            !typed_tasks("poems", "", tasks) && !typed_tasks("", "", tasks) &&
            !typed_tasks("translation", "fr", tasks) && typed_tasks("translation", "", tasks) &&
            typed_tasks("translation", "fr; en", tasks), "the tasks are known ones, each once, a translation alone "
            "with two languages");
    }

    form policy_form()
    {
        form f;
        f.fields = {{"pseudonymize", "oui"}, {"import_pseudonymize", "yes"}, {"local_documents", "yes"},
            {"teacher_generation", "yes"}, {"teacher_documents", "no"}, {"daily_transfer_mb", "0"},
            {"max_file_mb", "99999"}, {"refused_licenses", "cc-by-nc; research only"},
            {"included_folders", "C:\\Users\\a\\Documents; D:\\Corpus"}, {"excluded_folders", ""},
            {"import_folder", " "}};
        f.policy_read = "abc";
        return f;
    }

    void policy_requests()
    {
        form f = policy_form();
        action_requests r = requests_of("save_policy", f, json::object());
        const json& p = first(r)["fields"];
        check(r.refusal.empty() && r.requests.size() == 1 && first(r)["type"].as_string() == "policy" &&
            first(r)["read"].as_string() == "abc" && p["max_file_mb"].as_int() == 4096 &&
            p["pseudonymize"].as_bool() && !p["teacher_documents"].as_bool() &&
            p["refused_licenses"].size() == 2 && !p.contains("included_folders") && !p.contains("noise_floor"),
            "a policy saved keeps its folders out unless the page read them, and bounds the size of a file");
        f.folders_known = true;
        f.protection_level = 2;
        r = requests_of("save_policy", f, json::object());
        const json& q = first(r)["fields"];
        check(q["included_folders"].size() == 2 && q["excluded_folders"].size() == 0 &&
            q["import_folder"].as_string().empty() && q["noise_floor"].as_double() == 13 &&
            q["max_epsilon"].as_double() == 4, "the folders read, and a level of protection chosen anew, go with it");
        f = policy_form();
        f.fields["pseudonymize"] = "maybe";
        check(requests_of("save_policy", f, json::object()).refusal == "yes_no", "a choice mistyped saves nothing");
        for (const char* quota : {"-1", "12", "abc", "20000000"})
        {
            f = policy_form();
            f.fields["daily_transfer_mb"] = quota;
            check(requests_of("save_policy", f, json::object()).refusal == "daily_quota_form",
                std::string("a daily quota of ") + quota + " is asked again");
        }
        f = policy_form();
        f.fields["daily_transfer_mb"] = " 64 ";
        check(first(requests_of("save_policy", f, json::object()))["fields"]["daily_transfer_mb"].as_int() == 64,
            "a daily quota of 64 MB is taken");
    }

    form master_form()
    {
        form f;
        f.fields = {{"title", " Session "}, {"architecture", "Cygnus-S"}, {"objective", "distillation"},
            {"rounds", "12"}, {"round_minutes", "30"}, {"min_students", "3"}, {"secure_aggregation", "yes"},
            {"min_contribution", "150"}, {"students_write", "yes"}, {"teachers", "m1; m2:3"},
            {"teacher_rule", "Draw"}, {"dialogues", "5"}, {"languages", "FR; en"}, {"start_from", "C:\\x.bin"}};
        return f;
    }

    void master_requests()
    {
        json status = json::object();
        form f = master_form();
        action_requests r = requests_of("create", f, status);
        const json& m = first(r)["master"];
        check(r.refusal.empty() && first(r)["type"].as_string() == "master_create" &&
            m["title"].as_string() == "Session" && m["architecture"].as_string() == "cygnus-s" &&
            m["round_seconds"].as_int() == 1800 && m["min_contribution"].as_double() == 0.9 &&
            m["secure_aggregation"].as_bool() && m["teachers"].size() == 2 &&
            m["teacher_rule"].as_string() == "draw" && m["generation"]["dialogues"].as_int() == 10 &&
            m["generation"]["languages"][size_t(0)].as_string() == "fr" &&
            m["generation"]["max_answer_tokens"].as_int() == 192 &&
            !m["generation"].contains("documents") && m["start_from"].as_string() == "C:\\x.bin",
            "a distillation whose students write their dialogues goes with its teachers, its rule and its generation");
        f.fields["round_minutes"] = "99999999999999999";
        check(first(requests_of("create", f, status))["master"]["round_seconds"].as_int() == 60 * (1LL << 20),
            "the minutes of an iteration are bounded, so that their seconds never overflow");
        f.fields["round_minutes"] = "30";
        f.fields["objective"] = "adapters";
        check(requests_of("create", f, status).refusal == "pick_base_model", "adapters need a model of Albireo");
        f.fields["base_model"] = "model-x";
        f.fields["adapter_rank"] = "999";
        f.fields["students_documents"] = "yes";
        f.fields["tasks"] = "summary";
        r = requests_of("create", f, status);
        const json& a = first(r)["master"];
        check(a["objective"].as_string() == "fine_tuning" && a["adapters"]["rank"].as_int() == 256 &&
            a["adapters"]["alternate"].as_bool() && a["generation"]["documents"].as_bool() &&
            a["generation"]["passage_chars"].as_int() == 600 && a["generation"]["max_answer_tokens"].as_int() == 256,
            "a session of adapters whose students write on their documents goes with the lengths of an example");
        f = master_form();
        f.fields["objective"] = "foundation";
        f.fields["students_documents"] = "yes";
        check(requests_of("create", f, status).refusal == "documents_need_students",
            "a foundation takes no examples on the documents of the students");
        f = master_form();
        f.fields["objective"] = "essay";
        check(requests_of("create", f, status).refusal == "bad_choice", "an unknown objective is refused");
        f = master_form();
        f.fields["teachers"] = "";
        check(requests_of("create", f, status).refusal == "no_teacher", "students that write need a teacher");
        f = master_form();
        f.fields["students_documents"] = "yes";
        f.fields["tasks"] = "translation";
        f.fields["languages"] = "fr";
        check(requests_of("create", f, status).refusal == "bad_tasks", "a translation alone needs two languages");
        // The pool: a new schema needs its name and no schema chosen; a version needs its schema.
        status["roles"] = json::object();
        status["roles"]["schemas"] = json::array();
        json schema = json::object();
        schema["session"] = "s1";
        schema["default"] = true;
        status["roles"]["schemas"].push_back(schema);
        f = master_form();
        check(requests_of("create", f, status).refusal == "schema_pick_new" &&
            requests_of("new_version", f, status).refusal == "schema_pick",
            "a pool opens a new schema by its name, and a version of the schema chosen");
        f.fields["schema_name"] = "legal";
        r = requests_of("create", f, status);
        check(first(r)["master"]["schema"].as_string() == "legal", "a new schema goes with its name");
        f.schema = "s1";
        r = requests_of("new_version", f, status);
        check(first(r)["type"].as_string() == "master_version" && first(r)["session"].as_string() == "s1" &&
            !first(r)["master"].contains("start_from") && !first(r)["master"].contains("schema"),
            "a version goes on from the state of its schema, without an export to take up");
    }

    json pool_roles()
    {
        json roles = json::object(), schemas = json::array(), students = json::array();
        json other = json::object(), main = json::object();
        other["session"] = "s2";
        other["schema"] = "legal";
        other["version"] = 3;
        other["pending"] = json::array();
        other["pool"] = json::array();
        json member = json::object();
        member["key"] = "k-member";
        member["identity"] = "id-teacher";
        member["name"] = "PC-2";
        member["teacher"] = 1;
        member["teacher_state"] = "generating";
        member["teacher_dialogues"] = 64;
        json contribution = json::object();
        contribution["drawn"] = 3;
        contribution["score"] = 1.7;
        member["contribution"] = contribution;
        other["pool"].push_back(member);
        main["session"] = "s1";
        main["schema"] = "default";
        main["default"] = true;
        main["pending"] = json::array();
        main["pool"] = json::array();
        json waiting = json::object();
        waiting["key"] = "k-wait";
        waiting["identity"] = "id-wait";
        waiting["name"] = "PC-1";
        main["pending"].push_back(waiting);
        json again = json::object();
        again["key"] = "k-member-2";
        again["identity"] = "id-member";
        again["name"] = "PC-1";
        main["pending"].push_back(again);
        json leaving = json::object();
        leaving["key"] = "k-leave";
        leaving["identity"] = "id-leave";
        leaving["leaving"] = true;
        main["pool"].push_back(leaving);
        schemas.push_back(other);
        schemas.push_back(main);
        json set_aside = json::object();
        set_aside["identity"] = "id-out";
        set_aside["excluded"] = true;
        students.push_back(set_aside);
        // A computer listed again further down, set aside under the identity of a request: listed once, first.
        json listed_again = json::object();
        listed_again["identity"] = "id-member";
        listed_again["excluded"] = true;
        students.push_back(listed_again);
        json known = json::object();
        known["identity"] = "id-wait";
        known["assigned"] = true;
        students.push_back(known);
        roles["schemas"] = schemas;
        roles["students"] = students;
        roles["master"] = main;
        return roles;
    }

    void pool_requests()
    {
        const json roles = pool_roles();
        const std::vector<pool_entry> pool = pool_of(roles);
        check(pool.size() == 5 && pool[0].identity == "id-wait" && pool[0].state == "returning" &&
            pool[1].identity == "id-member" && pool[1].state == "waiting" && pool[1].session == "s1" &&
            pool[2].state == "leaving" && pool[3].identity == "id-teacher" && pool[3].state == "assigned" &&
            pool[3].session == "s2" && pool[4].state == "excluded" && pool[4].key.empty(),
            "the pool lists the computers waiting, the members and those set aside, the default schema first, "
            "each computer once");
        check(pool[0].same_name && pool[1].same_name && !pool[2].same_name && pool[2].name.empty() &&
            !pool[3].same_name, "a name two computers give is told");
        check(pool[3].teaches && pool[3].teacher == 1 && pool[3].teacher_state == "generating" &&
            pool[3].teacher_dialogues == 64 && pool[3].drawn == 3 && pool[3].score == 1.0 && !pool[1].teaches &&
            pool[1].drawn == 0 && pool[1].score == 1.0, "a member gives its teacher, where its writing stands and its "
            "contribution, the score bounded to 1");
        const std::string teaching = pool_line(pool[3], language::english);
        check(has(teaching, say("say_pool_teacher", language::english, {{"{t}", "2"}})) &&
            has(teaching, say("pool_teacher_generating", language::english, {{"{d}", "64"}})) &&
            has(teaching, say("say_pool_contribution", language::english, {{"{s}", "100"}, {"{n}", "3"}})),
            "the line of a member names its teacher by its rank from 1, its writing and its contribution");
        json status = json::object();
        status["roles"] = roles;
        form f;
        check(requests_of("assign", f, status).refusal == "pick_student", "an assignment needs a computer chosen");
        f.chosen = pool[0];
        action_requests r = requests_of("assign", f, status);
        check(first(r)["type"].as_string() == "master_accept" && first(r)["key"].as_string() == "k-wait",
            "a computer waiting is accepted into the default schema");
        f.schema = "s2";
        r = requests_of("assign", f, status);
        check(first(r)["type"].as_string() == "master_assign" && first(r)["identity"].as_string() ==
            "id-wait" && first(r)["session"].as_string() == "s2", "a schema chosen takes the computer chosen");
        f.chosen = pool[4];
        check(requests_of("assign", f, status).refusal == "pick_student" &&
            requests_of("exclude", f, status).refusal == "pick_student" &&
            first(requests_of("readmit", f, status))["identity"].as_string() == "id-out",
            "a computer set aside is readmitted, never assigned nor excluded again");
        f.chosen = pool[2];
        check(requests_of("exclude", f, status).refusal == "pick_student", "a computer that leaves is not excluded");
        f.chosen = pool[1];
        f.chosen.state = "assigned";
        f.teacher_rank = -2;
        check(requests_of("assign_teacher", f, status).refusal == "pick_teacher", "a teacher must be chosen");
        f.teacher_rank = -1;
        r = requests_of("assign_teacher", f, status);
        check(first(r)["type"].as_string() == "master_teacher" && first(r)["rank"].as_int() == -1,
            "a member is given the draw back");
        // The requests waiting in the schema shown, 64 at a time.
        json many = roles, main_schema = c(roles["schemas"])[size_t(1)], schemas = json::array();
        for (int k = 0; k < 70; ++k)
        {
            json p = json::object();
            p["key"] = "k" + std::to_string(k);
            p["identity"] = "i" + std::to_string(k);
            main_schema["pending"].push_back(p);
        }
        schemas.push_back(c(roles["schemas"])[size_t(0)]);
        schemas.push_back(main_schema);
        many["schemas"] = schemas;
        status["roles"] = many;
        f = form();
        f.schema = "s1";
        r = requests_of("accept", f, status);
        check(r.requests.size() == 64 && r.note == "assign_first" && first(r)["key"].as_string() == "k-wait",
            "the requests waiting in the schema shown are accepted 64 at a time");
        f.schema = "no such session";
        r = requests_of("accept", f, json::object());
        check(r.requests.size() == 0 && r.refusal == "no_pending", "no request waiting is said so");
        json first = many;
        first.erase("master");
        check(shown_master(many, "s2")["session"].as_string() == "s2" &&
            shown_master(many, "")["session"].as_string() == "s1" &&
            shown_master(first, "")["session"].as_string() == "s2" && shown_master(json(), "").is_null(),
            "the page shows the schema chosen, else the current session of the default schema, else the first "
            "schema");
    }

    void other_requests()
    {
        form f;
        f.fields["computer_name"] = "Bureau 12";
        f.fields["available"] = "no";
        action_requests r = requests_of("save_computer", f, json::object());
        check(first(r)["name"].as_string() == "Bureau 12" && !first(r)["available"].as_bool(),
            "the name of the computer and its participation go together");
        f.fields["computer_name"] = std::string("a\tb");
        check(requests_of("save_computer", f, json::object()).refusal == "name_form",
            "a name with a tabulation is refused");
        f.fields["computer_name"] = std::string(65, 'x');
        check(requests_of("save_computer", f, json::object()).refusal == "name_form",
            "a name of 65 bytes is refused");
        f.fields["teachers"] = "m1";
        f.fields["architecture"] = "cygnus-m";
        f.fields["dialogues"] = "0";
        f.fields["tasks"] = "";
        r = requests_of("generate", f, json::object());
        check(first(r)["type"].as_string() == "distillation_start" &&
            first(r)["settings"]["dialogues"].as_int() == 1 &&
            first(r)["settings"]["max_answer_tokens"].as_int() == 640 &&
            !first(r)["settings"].contains("tasks"), "a generation goes with its teachers and its lengths");
        f.fields["teachers"] = "m1:inf";
        check(requests_of("generate", f, json::object()).refusal == "bad_choice", "an infinite weight is refused");
        f.fields["teachers"] = " ; ";
        check(requests_of("generate", f, json::object()).refusal == "no_teacher", "a generation needs a teacher");
        f.fields["teachers"] = "m1";
        f.fields["tasks"] = "poems";
        check(requests_of("generate", f, json::object()).refusal == "bad_tasks",
            "a task the component does not know is refused");
        f.fields["tasks"] = "";
        check(requests_of("export", f, json::object()).refusal == "pick_folder", "an export needs its folder");
        f.folder = "D:\\exports";
        f.schema = "s2";
        r = requests_of("export", f, json::object());
        check(first(r)["folder"].as_string() == "D:\\exports" && first(r)["session"].as_string() == "s2",
            "an export goes to its folder, for the schema chosen");
        f.fields["master_fingerprint"] = std::string(64, 'A');
        check(first(requests_of("follow", f, json::object()))["fingerprint"].as_string() == std::string(64, 'a') &&
            requests_of("follow", form(), json::object()).refusal == "fingerprint_form",
            "a fingerprint is 64 hexadecimal digits, in small letters");
        f.fields["relay_url"] = " https://example.org/api/ ";
        r = requests_of("save", f, json::object());
        check(first(r)["type"].as_string() == "relay" &&
            first(r)["settings"]["url"].as_string() == "https://example.org/api/", "the relay goes trimmed");
        bool plain = true;
        for (const char* a : {"stop_generation", "clear_generation", "show_key", "leave", "inventory", "lead", "join",
                 "pause", "resume", "dissolve", "purge"})
            plain = plain && requests_of(a, form(), json::object()).requests.size() == 1;
        check(plain && requests_of("nothing", form(), json::object()).requests.size() == 0 &&
            requests_of("nothing", form(), json::object()).refusal.empty(), "each other action sends its request");
    }

    json sample_status()
    {
        json s = json::parse_or_null(R"({"compute": false, "enabled": true, "reasons": ["user_active", "gpu_active"],
            "cpu_cap": 1, "readings": {"cpu_celsius": 55.5, "gpu_celsius": -1, "memory_available": 0.42,
            "other_gpu": 0.31}, "update": {"staged": "0.2.1", "automatic": true}, "workspace": "D:\\work",
            "budget": 10737418240, "reserve": -1,
            "roles": {"student": {"title": "Astro", "accepted": true, "round": 4, "corpus_documents": 12,
                "local_loss": 1.5}, "master": {"rounds": 3, "rounds_planned": 10, "members": 5, "queued": 2,
                "session": "s1", "created": true, "title": "Cygnus", "schema": "main", "version": 2,
                "pending": [{"key": "k1"}], "last_rounds": [{"validated": 2.5}, {"loss": 3}]},
                "events": ["first", "second"]},
            "distillation": {"held": 3, "generated": 7, "step": "downloading", "download_percent": 40,
                "teacher": 1, "teachers": 2}})");
        return s;
    }

    void sentences_of_the_pages()
    {
        const json s = sample_status();
        const std::string state = page_text(page::state, s, "", language::english);
        check(has(state, "Paused\n\n") && has(state, "Reasons: \n") == false && has(state, "Reasons:\n") &&
            has(state, "Processor cap: 1 %") && has(state, "CPU: 55.5 \xC2\xB0" "C   GPU: -") &&
            has(state, "Available memory: 42.0 %") && has(state, "Graphics card used by other programs: 31.0 %") &&
            has(state, "Version 0.2.1 ready, installed automatically"),
            "the state says why the computation waits, its readings and the update ready");
        const std::string etat = page_text(page::state, s, "", language::french);
        check(has(etat, "Plafond du processeur : 1 %") && has(etat, "M\xC3\xA9moire disponible : 42,0 %") &&
            has(etat, "CPU : 55,5 \xC2\xB0" "C   GPU : -") && has(etat, "Raisons :\n"),
            "French labels put a space before their colon and their decimals after a comma");
        check(page_text(page::workspace, s, "", language::english) ==
            "Folder: D:\\work\nBudget: 10.0 GiB\nFree space kept: -\n", "the workspace, its budget and its "
            "reserve, a dash for a value the service does not give");
        const std::string observed = page_text(page::observation, s, "", language::english);
        check(has(observed, "Master: iteration 3 of 10, 5 members, 2 sendings waiting\n") &&
            has(observed, "Student: iteration 4, loss 1.5000, 12 documents\n") &&
            observed.find("second") < observed.find("first"), "the observation names the loop, then the newest "
            "actions first");
        const std::string master = page_text(page::master, s, "", language::english);
        check(has(master, "main") && has(master, "Cygnus") && has(master, "2.5000") &&
            has(master, "40 %") && has(master, "1 of 2"), "the page of the master says its session, its last "
            "validated loss and the generation under way");
        const std::string student = page_text(page::student, s, "", language::english);
        check(has(student, say("say_member", language::english, {{"{t}", "Astro"}, {"{r}", "4"}, {"{d}", "12"}})) &&
            has(student, text("no_student", language::english)) == false, "the page of the student says its "
            "subscription");
        json more = s;
        more["policy"] = json::parse_or_null(R"({"max_file_mb": 64})");
        more["inventory_running"] = true;
        more["relay"] = json::parse_or_null(R"({"url": "https://relay.example/api/"})");
        more["resources"] = json::parse_or_null(R"({"idle_minutes": 5})");
        const std::string data = page_text(page::data, more, "", language::french);
        check(has(data, "max_file_mb: 64\n") && has(data, text("frozen", language::french)) &&
            has(data, "Corpus : 12 documents (inventaire en cours)"), "the page of the data gives the policy, then "
            "the corpus of the subscription and its inventory under way");
        const std::string settings = page_text(page::settings, more, "", language::english);
        check(has(settings, "Address of the relay: https://relay.example/api/\n") && has(settings, "-\n") &&
            has(settings, text("roles_off", language::english)), "the settings give the relay, a dash for no grant");
        check(page_text(page::resources, more, "", language::english) == "idle_minutes: 5\n",
            "the resources give their settings");
        check(page_text(page::student, json(), "", language::german) == text("no_service", language::german) &&
            page_text(page::state, json::object(), "", language::english) == text("no_service", language::english),
            "a service that does not answer, or answers without the state of the computation, is said so");
        pool_entry e;
        e.name = "gpu-1";
        e.identity = "0123456789abcdef0123";
        e.state = "assigned";
        e.session = "s1";
        e.schema = "main";
        e.version = 2;
        e.drawn = 3;
        e.score = 0.756;
        e.same_name = true;
        const std::string line = pool_line(e, language::english);
        check(line == "gpu-1   0123456789abcdef   " + text("state_assigned", language::english) + "   main " +
            say("schema_version", language::english, {{"{n}", "2"}}) + "   " + say("say_pool_contribution",
            language::english, {{"{s}", "76"}, {"{n}", "3"}}) + "   (" + text("same_name", language::english) + ")",
            "a computer of the pool with its state, its schema, its contribution and a name others give");
        json schema = json::object();
        schema["schema"] = "main";
        schema["version"] = 3;
        schema["default"] = true;
        schema["ended"] = true;
        schema["end_reason"] = "converged";
        check(schema_line(schema, language::english) == "main   " + say("schema_version", language::english,
            {{"{n}", "3"}}) + "   (" + text("schema_default", language::english) + ")   - " +
            text("end_converged", language::english), "a schema with its version, the default one, and why it ended");
        check(end_words("someone_else", language::english) == "someone_else" &&
            end_words("", language::english) == "-", "an end the window does not name is said as the service says it");
    }
}

int main()
{
    try
    {
        service_away();
        service_answers();
        checks_of_the_updates();
        texts_of_the_windows();
        pages_of_the_windows();
        lists_of_the_rows();
        typed_values();
        policy_requests();
        master_requests();
        pool_requests();
        other_requests();
        sentences_of_the_pages();
    }
    catch (const std::exception& e)
    {
        std::printf("FAIL unexpected failure: %s\n", e.what());
        ++failures;
    }
    std::printf(failures ? "FAILED: %d failure(s)\n" : "PASSED: %d failure(s)\n", failures);
    return failures ? 1 : 0;
}
