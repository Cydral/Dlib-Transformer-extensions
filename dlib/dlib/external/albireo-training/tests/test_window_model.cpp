// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    Checks the portable model of the window of the component (windows/model):
        test_window_model
    The icon of the zone of notification (icon_view.h): the service away, an update under way names its version,
    its step and the share of its copy, the frames off and at rest in turn, while its installer runs or within ten
    minutes of its last change; a progress out of its form, too old or of another operation is ignored. The
    service answering, the component off, at work, leading a session or waiting shows its frames and its state, an
    update ready marks the frame at rest, an update that installs blinks, and the last check of the updates says
    its failure in its words. The texts (texts.h): every key in its five languages, the marks replaced in one pass,
    the labels and the decimals as each language writes them. The layout (layout.h): every section, page, card,
    row, hint, unit, choice, action and question named by a text, each row and action in a card of its page. The
    requests (requests.h): the values typed, the policy, the sessions of the master, its pool and the other
    actions, and the reason none is sent. The view (view.h): the layout and the state as the page of the window
    receives them, in English and in French, the service answering or not, and the rules of the activity within
    their bounds. The sentences (sentences.h): a schema and the end of a session.
*/

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "../common/status_parts.h"
#include "../common/version.h"
#include "../core/policy.h"
#include "../core/staged.h"
#include "../windows/model/icon_view.h"
#include "../windows/model/layout.h"
#include "../windows/model/lists.h"
#include "../windows/model/requests.h"
#include "../windows/model/sentences.h"
#include "../windows/model/texts.h"
#include "../windows/model/view.h"

using namespace albireo;
using namespace albireo::training::window_model;
using albireo::training::policy_widenings;
using albireo::training::staged_actions;
using albireo::training::staged_values_fit;
using albireo::training::split_status;
using albireo::training::status_revisions;
using albireo::training::take_status;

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
        // An update cut before its end, which a start of the service through the installer settles (0.9.0).
        json cut = service(true, false);
        const std::string none = view_of_icon(cut, json(), now, false).update_cut;
        cut["update_interrupted"] = "0.9.0";
        const std::string named = view_of_icon(cut, json(), now, false).update_cut;
        cut["update_interrupted"] = "?";
        const std::string unnamed = view_of_icon(cut, json(), now, false).update_cut;
        cut["update_interrupted"] = "0.9.0; del";
        check(none.empty() && named == "0.9.0" && unnamed == "?" &&
              view_of_icon(cut, json(), now, false).update_cut.empty(),
            "the icon knows an update cut before its end, its version out of its form told as unknown");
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
        // The dialog that confirms a change of an administrator (0.10.0): no letter answers its buttons.
        std::string marked;
        for (const char* k : {"dialog_yes", "dialog_no"})
            for (int l = 0; l < 5; ++l)
                if (!translated(k, static_cast<language>(l)) ||
                        text(k, static_cast<language>(l)).find('&') != std::string::npos)
                    marked += std::string(" ") + k + "/" + code_of(static_cast<language>(l));
        check(marked.empty() && translated("dialog_click", language::french),
            "the buttons of the dialog that confirms a change carry no letter that answers them" + marked);
        check(text("role_student", language::french) == "\xC3\x89l\xC3\xA8ve" &&
            text("role_student", language::german) == "Sch\xC3\xBCler" && text("no such key", language::italian) ==
            "no such key", "a text in its language, and the key itself for a text the table does not hold");
        check(say("install_update", language::english, {{"{v}", "0.2.1 {v}"}}) ==
            "Install version 0.2.1 {v} and restart (a few minutes)", "the marks are replaced once, in one pass");
        check(label("fact_folder", language::english) == "Folder: " &&
            label("fact_folder", language::french) == "Dossier : ",
            "a label ends with a colon, after a space in French");
        check(decimal(1.25, 1, language::english) == "1.2" || decimal(1.25, 1, language::english) == "1.3",
            "a decimal rounds to its digits");
        check(decimal(3.5, 2, language::french) == "3,50" && decimal(3.5, 2, language::english) == "3.50" &&
            decimal(std::numeric_limits<double>::infinity(), 2, language::english) == "-",
            "the decimals after a comma outside English, a dash for a value that is no number");
        /*
            Every name the service gives a family of texts has its text: the reasons of a pause, the reductions of the
            intensity, the sensors without reading, the steps of a generation, the checks of the updates, the ends of
            a session, the families of documents, the states of the pool, the reasons of a teacher unavailable, those
            of a dialogue refused, and those that set documents aside (0.11.0).
        */
        const std::vector<std::pair<std::string, std::vector<std::string>>> families = {
            {"pause_", {"disabled", "user_active", "gpu_active", "busy_display", "agent_missing", "on_battery",
                "battery_saver", "albireo_busy", "other_programs", "memory", "gpu_heat", "cpu_heat", "rest",
                "disk_reserve", "schedule"}},
            {"aside_", {"language", "length", "letters", "repetition", "duplicate", "pseudonymization", "budget",
                "unreadable", "protected", "format", "empty", "too_large", "too_old", "sensitive", "extension",
                "encrypted", "family", "recent", "changing", "near_duplicate"}},
            {"reduced_", {"host_work", "other_programs", "cpu_warm", "gpu_warm", "memory_low"}},
            {"sensor_", {"input", "gpu_engines", "albireo", "processor_load", "memory", "gpu_temperature",
                "cpu_temperature", "disk"}},
            {"step_", {"preparing", "reading", "downloading", "loading", "generating", "done", "stopped", "failed"}},
            {"check_", {"checking", "up_to_date", "waits_for_albireo", "unreachable", "not_published", "download",
                "metered", "failed"}},
            {"end_", {"objective_reached", "excluded", "master_stopped", "student_left", "policy_changed",
                "privacy_budget", "converged", "time_limit", "moved", "inactive", "harmful_updates"}},
            {"family_", {"word", "powerpoint", "excel", "pdf", "text", "markdown", "html", "data", "code"}},
            {"state_", {"waiting", "returning", "assigned", "joining", "leaving", "excluded"}},
            {"reason_", {"albireo", "busy", "failed", "license", "policy", "space", "teacher"}},
            {"rejected_", {"truncated", "length", "encoding", "reasoning", "name", "identity", "secret", "repetition",
                "language", "tool", "copy", "duplicate", "question", "form"}}};
        std::string unnamed;
        for (const auto& f : families)
            for (const std::string& name : f.second)
                if (!translated(f.first + name, language::english))
                    unnamed += " " + f.first + name;
        check(unnamed.empty(), "every name the service gives a family of texts has its text" + unnamed);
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
        check(schemas.values == std::vector<std::string>({"s1", "s2", new_schema}) &&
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
        const json policy = json::parse_or_null(R"({"pseudonymize": false, "refused_licenses": ["a", "b"],
            "max_file_mb": 12, "daily_transfer_mb": 128, "families": ["word", "pdf"]})");
        std::map<std::string, std::string> v = policy_values(policy);
        check(!v.count("included_folders") && v["pseudonymize"] == "no" && v["local_documents"] == "yes" &&
            v["refused_licenses"] == "a; b" && v["max_file_mb"] == "12" && v["daily_transfer_mb"] == "128" &&
            v["families"] == "word;pdf" && policy_values(json()).empty(),
            "the policy fills its rows, its families as the chips write them, nothing without a policy");
        // The folders of the account of the window (D20).
        const json account = json::parse_or_null(R"({"known": true, "own": true, "folders": {"included_folders":
            ["C:\\Docs", "D:\\Notes"], "excluded_folders": [], "import_folder": "E:\\Import"}})");
        v = folder_values(account);
        check(v["included_folders"] == "C:\\Docs; D:\\Notes" && v["excluded_folders"].empty() &&
            v["import_folder"] == "E:\\Import" && folder_values(json()).empty(),
            "the folders of the account fill their rows, nothing without an account");
    }

    // A card of a page, by the page and the key of the card.
    std::pair<int, std::string> card_at(page p, const char* key)
    {
        return std::make_pair(static_cast<int>(p), std::string(key));
    }

    void layout_of_the_window()
    {
        const std::vector<std::string> keys = text_keys();
        const std::set<std::string> known(keys.begin(), keys.end());
        std::vector<std::string> missing;
        std::set<std::string> labels;
        std::set<std::pair<int, std::string>> placed;
        size_t duplicates = 0, astray = 0, empty_forms = 0, bare_pages = 0;
        for (const card_spec& c : cards())
        {
            placed.insert(card_at(c.where, c.key));
            if (!known.count(c.key))
                missing.push_back(c.key);
        }
        for (const row_spec& r : rows())
        {
            for (const char* k : {r.label, r.unit})
                if (*k && !known.count(k))
                    missing.push_back(k);
            if (!known.count(std::string(r.label) + "_hint"))
                missing.push_back(std::string(r.label) + "_hint");
            if (r.kind == row_kind::choice || r.kind == row_kind::options)
                for (const std::string& v : typed_list(r.values))
                    if (v != "-" && !known.count(std::string("choice_") + r.label + "_" + v))
                        missing.push_back(std::string("choice_") + r.label + "_" + v);
            if (!labels.insert(r.label).second)
                ++duplicates;
            // A row sits in a card of its page, the schema alone in the bar above the cards of the master.
            if (*r.card ? !placed.count(card_at(r.where, r.card)) :
                    std::string(r.label) != "schema" || !master_page(r.where))
                ++astray;
        }
        for (const card_spec& c : cards())
        {
            bool holds = false;
            for (const row_spec& r : rows())
                holds = holds || (r.where == c.where && std::string(r.card) == c.key);
            if (c.kind == card_kind::form && !holds)
                ++empty_forms;
        }
        for (const action_spec& a : actions())
        {
            for (const char* k : {a.label, a.confirm})
                if (*k && !known.count(k))
                    missing.push_back(k);
            if (*a.card && !placed.count(card_at(a.where, a.card)))
                ++astray;
        }
        for (int k = 0; k < section_count; ++k)
        {
            const std::string name = section_name(static_cast<section>(k));
            for (const std::string& key : {"section_" + name, "section_note_" + name})
                if (!known.count(key))
                    missing.push_back(key);
        }
        for (int p = 0; p < page_count; ++p)
        {
            const page pg = static_cast<page>(p);
            if (!known.count(std::string("page_") + page_name(pg)))
                missing.push_back(std::string("page_") + page_name(pg));
            bool any = false;
            for (const card_spec& c : cards())
                any = any || c.where == pg;
            bare_pages += any ? 0 : 1;
        }
        std::string named;
        for (const std::string& m : missing)
            named += " " + m;
        check(missing.empty() && duplicates == 0 && rows().size() > 60 && actions().size() > 30,
            "every section, page, card, row, hint, unit, choice, action and question is named by a text, each row "
            "once" + named);
        check(astray == 0 && empty_forms == 0 && bare_pages == 0,
            "each row and action sits in a card of its page, each form holds rows and each page cards");
        check(master_page(page::session) && master_page(page::pool) && master_page(page::distillation) &&
            !master_page(page::computer) && section_of(page::pool) == section::training &&
            section_of(page::journal) == section::monitoring && section_of(page::about) == section::settings,
            "the pages of the master are those of the sessions it leads, each page in its section");
        // Every action of the pages that asks the service is one the requests know: none answers with neither a
        // request nor a reason. The actions of the window alone (a copy, a link) send nothing.
        form f;
        size_t silent = 0, told = 0, asking = 0, local = 0;
        for (const action_spec& a : actions())
        {
            const action_requests r = requests_of(a.label, f, json::object());
            const action_requests away = requests_of(a.label, f, json());
            if (a.reach == action_reach::window)
            {
                local += r.requests.size() == 0 && r.refusal.empty() && away.refusal.empty() ? 1 : 0;
                continue;
            }
            ++asking;
            if (r.requests.size() == 0 && r.refusal.empty())
                ++silent;
            told += away.refusal == "no_service" && away.requests.size() == 0 ? 1 : 0;
        }
        check(silent == 0 && local == 8 && requests_of("no such action", f, json::object()).refusal.empty() &&
            requests_of("no such action", f, json::object()).requests.size() == 0,
            "every action of the pages gives requests or a reason, the actions of the window and an unknown action "
            "neither");
        check(told == asking && requests_of("no such action", f, json()).refusal.empty() &&
            requests_of("no such action", f, json()).requests.size() == 0,
            "while the service does not answer, every action that asks it says so and sends nothing");
        // Every reason and note the requests give has its text, which the window shows.
        std::string unnamed;
        for (const char* k : {"no_service", "yes_no", "daily_quota_form", "schema_pick", "schema_pick_new",
                "bad_choice", "pick_base_model", "documents_need_students", "bad_tasks", "no_teacher", "no_pending",
                "foundation_needs_documents", "bad_text_tasks", "preferences_need_samples",
                "probabilities_need_dialogues", "probabilities_without_adapters",
                "pick_student", "pick_teacher", "name_form", "fingerprint_form", "pick_folder", "assign_first",
                "resource_bounds", "no_update", "teacher_schema", "collection_started", "collection_stopped",
                "tokenizer_folder_unused"})
            if (!known.count(k))
                unnamed += std::string(" ") + k;
        check(unnamed.empty(), "every reason a request gives is named by a text" + unnamed);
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
        check(typed_tasks("paraphrase; Continuation; expansion; instructions; conversation", "", tasks) &&
              tasks.size() == 5 && typed_tasks("paraphrase; translation", "", tasks, true) &&
              !typed_tasks("summary", "", tasks, true) && !typed_tasks("conversation", "", tasks, true) &&
              !typed_tasks("translation", "fr", tasks, true),
            "the tasks of the synthetic data are known, and a foundation takes those that write texts alone (D18)");
    }

    // Whether the requests of an action are of the types the service stages for it, no more of them than it sends.
    bool staged_fits(const std::string& action, const action_requests& r)
    {
        const auto known = staged_actions().find(action);
        if (known == staged_actions().end() || r.requests.size() > known->second.most)
            return false;
        for (const json& q : r.requests.elements())
            if (!known->second.types.count(q["type"].as_string()))
                return false;
        return true;
    }

    form policy_form()
    {
        form f;
        f.fields = {{"pseudonymize", "oui"}, {"import_pseudonymize", "yes"}, {"local_documents", "yes"},
            {"teacher_generation", "yes"}, {"teacher_documents", "no"}, {"daily_transfer_mb", "0"},
            {"max_file_mb", "99999"}, {"refused_licenses", "cc-by-nc; research only"},
            {"included_folders", "C:\\Users\\a\\Documents; D:\\Corpus"}, {"excluded_folders", ""},
            {"import_folder", " "}, {"families", "word;pdf;pdf"}};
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
            p["refused_licenses"].size() == 2 && !p.contains("included_folders") && !p.contains("import_folder") &&
            !p.contains("noise_floor") && p["families"].size() == 2 && p["families"][size_t(1)].as_string() == "pdf",
            "a policy saved holds the families of its chips once each, never a folder, and bounds the size of a file");
        f.protection_level = 2;
        r = requests_of("save_policy", f, json::object());
        const json& q = first(r)["fields"];
        check(q["noise_floor"].as_double() == 13 && q["max_epsilon"].as_double() == 4,
            "a level of protection chosen anew goes with it");
        f = policy_form();
        f.fields["families"] = "word;archives";
        r = requests_of("save_policy", f, json::object());
        check(r.refusal == "bad_family" && r.row == "families" && r.requests.size() == 0,
            "a family the component does not read saves nothing, under a refusal of its own");
        // The folders of the account of the window (D20), apart from the policy and without its rights.
        f = policy_form();
        r = requests_of("save_folders", f, json::object());
        const json& folders = first(r)["folders"];
        check(r.refusal.empty() && first(r)["type"].as_string() == "account_folders" && r.note == "folders_saved" &&
            folders["included_folders"].size() == 2 && folders["excluded_folders"].size() == 0 &&
            folders["import_folder"].as_string().empty() && !first(r).contains("read"),
            "the folders of the account go alone, the included ones one by one");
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
        // The fragments the iterations synchronize in turn (0.16.0): whole numbers, not with the exact aggregation.
        f.fields["sync_fragments"] = "4";
        check(requests_of("create", f, status).refusal == "fragments_with_exact",
            "the exact aggregation of adapters keeps one fragment");
        f.fields["adapter_exact"] = "no";
        r = requests_of("create", f, status);
        check(r.refusal.empty() && first(r)["master"]["fragments"].as_int() == 4,
            "a session of adapters without the exact aggregation goes with its fragments");
        f.fields["sync_fragments"] = "2.5";
        check(requests_of("create", f, status).refusal == "whole_number", "the fragments are a whole number");
        f.fields.erase("sync_fragments");
        f.fields.erase("adapter_exact");
        // The adapters of a model of Albireo learn without the probabilities of the teachers (0.17.0).
        f.fields["teacher_probabilities"] = "yes";
        check(requests_of("create", f, status).refusal == "probabilities_without_adapters",
            "a session of adapters goes without the probabilities of the teachers");
        f.fields.erase("teacher_probabilities");
        check(first(requests_of("create", master_form(), status))["master"]["fragments"].as_int() == 1,
            "a session synchronizes the whole model at each iteration by default");
        {
            form p = master_form();
            p.fields["teacher_probabilities"] = "yes";
            r = requests_of("create", p, status);
            check(r.refusal.empty() && first(r)["master"]["generation"]["probabilities"].as_bool(),
                "a distillation goes with the probabilities of its teachers");
        }
        /*
            A foundation whose students write texts on their documents (D18): its tasks write texts, its share goes in
            percent, and it needs the documents; the pairs of preference need two answers and dialogues.
        */
        f = master_form();
        f.fields["objective"] = "foundation";
        check(requests_of("create", f, status).refusal == "foundation_needs_documents",
            "a foundation has its students write texts on their documents alone");
        f.fields["students_documents"] = "yes";
        f.fields["tasks"] = "summary";
        check(requests_of("create", f, status).refusal == "bad_text_tasks",
            "a foundation takes the tasks that write texts alone");
        f.fields["tasks"] = "Paraphrase; continuation; expansion; translation";
        f.fields["synthetic_share"] = "80";
        r = requests_of("create", f, status);
        const json& t = first(r)["master"];
        check(r.refusal.empty() && t["objective"].as_string() == "foundation" && t["generation"]["texts"].as_bool() &&
              t["generation"]["share"].as_double() == 0.5 && t["generation"]["tasks"].size() == 4 &&
              t["generation"]["documents"].as_bool() && !t["generation"].contains("samples"),
            "a foundation whose students write texts goes with its tasks and its share, within 5 to 50 %");
        f.fields["samples"] = "2";
        f.fields["preferences"] = "yes";
        check(requests_of("create", f, status).refusal == "preferences_need_samples",
            "the texts of a foundation keep no pair of preference");
        f.fields.erase("samples");
        f.fields.erase("preferences");
        f.fields["teacher_probabilities"] = "yes";
        check(requests_of("create", f, status).refusal == "probabilities_need_dialogues",
            "the texts of a foundation carry no probabilities of the teachers");
        f.fields.erase("teacher_probabilities");
        f = master_form();
        f.fields["students_documents"] = "yes";
        f.fields["tasks"] = "instructions; conversation; paraphrase";
        f.fields["preferences"] = "yes";
        check(requests_of("create", f, status).refusal == "preferences_need_samples",
            "the pairs of preference need two answers to each question");
        f.fields["samples"] = "9";
        r = requests_of("create", f, status);
        const json& j = first(r)["master"]["generation"];
        check(r.refusal.empty() && j["samples"].as_int() == 4 && j["preferences"].as_bool() &&
              j["tasks"].size() == 3 && !j.contains("texts"),
            "the answers judged, four at most, and the pairs of preference go with the tasks of the synthetic data");
        f.fields["samples"] = "2.5";
        check(requests_of("create", f, status).refusal == "whole_number", "the answers are a whole number");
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
        f.schema = new_schema;
        check(requests_of("pause", f, status).refusal == "schema_pick" &&
            requests_of("new_version", f, status).refusal == "schema_pick",
            "the entry of a new schema holds no session to pause or to version");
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
        // Where the configuration of the students stands on its computer, as its last report told (0.14.0).
        member["managed"] = json::parse_or_null(R"({"follow":true,"revision":12,"deviations":["policy.pseudonymize",)"
            R"("folders"],"unread":[],"import_unread":true})");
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
        // A computer whose storage is full, as its last report told (0.10.0).
        leaving["storage"] = "full";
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
        json status = json::object();
        status["compute"] = false;
        status["roles"] = roles;
        const json table = state_json(status, view_choices(), language::english)["pool"];
        const json& lines = table["lines"];
        const json& teaching = c(lines)[size_t(3)]["cells"];
        check(table["columns"].size() == 7 && lines.size() == 5 && c(lines)[size_t(0)]["identity"].as_string() ==
            "id-wait" && c(c(lines)[size_t(0)]["cells"])[size_t(0)].as_string() == "PC-1  (" +
            text("same_name", language::english) + ")" && c(teaching)[size_t(2)].as_string() ==
            text("state_assigned", language::english) && c(teaching)[size_t(4)].as_string() == "2 " +
            say("pool_teacher_generating", language::english, {{"{d}", "64"}}) &&
            c(teaching)[size_t(5)].as_string() == say("pool_contribution", language::english, {{"{s}", "100"},
            {"{n}", "3"}}) && c(lines)[size_t(4)]["tone"].as_string() == "critical",
            "the table of the pool gives each computer its name, its state, its teacher by its rank from 1, its "
            "writing and its contribution");
        check(c(teaching)[size_t(6)].as_string() == say("pool_managed_revision", language::english, {{"{r}", "12"}}) +
            ", " + say("pool_managed_deviations", language::english, {{"{n}", "2"}}) + ", " +
            say("pool_managed_unread_one", language::english, {{"{n}", "1"}}) &&
            c(c(lines)[size_t(0)]["cells"])[size_t(6)].as_string() == "-" && pool[3].managed &&
            pool[3].managed_revision == 12 && !pool[1].managed,
            "the table of the pool tells where the configuration of the students stands on each computer (0.14.0)");
        const json& short_of_room = c(lines)[size_t(2)];
        check(pool[2].storage == "full" && pool[3].storage.empty() &&
            c(short_of_room["cells"])[size_t(2)].as_string() ==
            text("state_leaving", language::english) + ", " + text("pool_storage_full", language::english) &&
            short_of_room["tone"].as_string() == "caution", "a computer whose storage is full is marked in the pool");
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
        // Several computers chosen together (0.10.0): each that the action fits, once, the others left as they are.
        form several;
        several.chosen_all = {pool[0], pool[2], pool[4], pool[3], pool[0]};
        several.chosen = pool[0];
        r = requests_of("exclude", several, status);
        check(r.requests.size() == 2 && c(r.requests)[size_t(0)]["key"].as_string() == "k-wait" &&
            c(r.requests)[size_t(1)]["type"].as_string() == "master_exclude" &&
            requests_of("readmit", several, status).requests.size() == 1 &&
            requests_of("assign", several, status).requests.size() == 1,
            "an action on several computers takes each one it fits once, and leaves the others");
        check(staged_fits("exclude", r) && confirmation_sentence("exclude", r.requests, status,
            language::english).empty(), "the exclusion of several computers is one change of the first tier, which "
            "the page asks about first (0.14.0)");
        several.chosen_all = {pool[2]};
        check(requests_of("exclude", several, status).refusal == "pick_student",
            "a choice that the action fits nowhere is refused");
        f.chosen = pool[1];
        f.chosen.state = "assigned";
        f.teacher_rank = -1;
        check(requests_of("assign_teacher", f, status).refusal == "teacher_schema",
            "a teacher of the list of another schema is refused to a member of this one");
        f.schema = "s1";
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
        check(staged_fits("accept", r), "the 64 acceptances of one action are one change the service stages");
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
            first(r)["settings"]["dialogues"].as_int() == 10 &&
            first(r)["settings"]["max_answer_tokens"].as_int() == 640 &&
            !first(r)["settings"].contains("tasks"), "a generation goes with its teachers and its lengths, its "
            "dialogues within the bounds of the hint (10 at least)");
        f.fields["teachers"] = "m1:inf";
        check(requests_of("generate", f, json::object()).refusal == "bad_choice", "an infinite weight is refused");
        f.fields["teachers"] = " ; ";
        check(requests_of("generate", f, json::object()).refusal == "no_teacher", "a generation needs a teacher");
        f.fields["teachers"] = "m1";
        f.fields["tasks"] = "poems";
        check(requests_of("generate", f, json::object()).refusal == "bad_tasks",
            "a task the component does not know is refused");
        // The generation of the master takes the answers judged and the pairs of preference (D18).
        f.fields["tasks"] = "conversation";
        f.fields["preferences"] = "yes";
        check(requests_of("generate", f, json::object()).refusal == "preferences_need_samples",
            "the pairs of preference of a generation need two answers to each question");
        f.fields["samples"] = "3";
        r = requests_of("generate", f, json::object());
        check(first(r)["settings"]["samples"].as_int() == 3 && first(r)["settings"]["preferences"].as_bool() &&
              first(r)["settings"]["tasks"].size() == 1,
            "a generation goes with its answers judged and its pairs of preference");
        f.fields["samples"] = "";
        f.fields["preferences"] = "";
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
        for (const char* a : {"stop_generation", "clear_generation", "show_key", "leave", "lead", "join",
                 "pause", "resume", "dissolve", "purge"})
            plain = plain && requests_of(a, form(), json::object()).requests.size() == 1;
        check(plain && requests_of("nothing", form(), json::object()).requests.size() == 0 &&
            requests_of("nothing", form(), json::object()).refusal.empty(), "each other action sends its request");
        // The collection of the documents is started and stopped by one request (0.11.0).
        const action_requests started = requests_of("collection_start", form(), json::object());
        const action_requests stopped = requests_of("collection_stop", form(), json::object());
        check(first(started)["type"].as_string() == "collection" && first(started)["run"].as_bool(false) &&
            started.note == "collection_started" && first(stopped)["type"].as_string() == "collection" &&
            !first(stopped)["run"].as_bool(true) && stopped.note == "collection_stopped" &&
            requests_of("inventory", form(), json::object()).requests.size() == 0,
            "the collection of the documents is started and stopped by one request, which says what follows");
    }

    // The value of the fact of a card that the label names, "?" for none.
    std::string fact_of(const json& card, const std::string& label)
    {
        for (const json& f : card["facts"].elements())
            if (f["label"].as_string() == label)
                return f["value"].as_string();
        return "?";
    }

    // Whether an array of the state holds a text.
    bool lists(const json& array, const std::string& text)
    {
        for (const json& e : array.elements())
            if (e.as_string() == text)
                return true;
        return false;
    }

    void window_requests()
    {
        const json none = json::object();
        check(first(requests_of("enable", form(), none))["type"].as_string() == "enable" &&
            first(requests_of("enable", form(), none))["on"].as_bool(false) &&
            !first(requests_of("disable", form(), none))["on"].as_bool(true) &&
            first(requests_of("selftest", form(), none))["type"].as_string() == "selftest" &&
            first(requests_of("check_updates", form(), none))["type"].as_string() == "update_check",
            "the switch of the component, its self-test and the check of the updates");
        json ready = service(true, false), metered = service(true, false);
        check(requests_of("apply_update", form(), ready).refusal == "no_update" &&
            requests_of("download_update", form(), ready).refusal == "no_update",
            "an update neither staged nor held back by a metered connection is said so");
        ready["update"]["state"] = "ready";
        ready["update"]["staged"] = "0.2.1";
        metered["update"]["state"] = "error";
        metered["update"]["code"] = "metered";
        metered["update"]["available"] = "0.2.2";
        const action_requests apply = requests_of("apply_update", form(), ready);
        const action_requests download = requests_of("download_update", form(), metered);
        check(first(apply)["type"].as_string() == "update_apply" && first(apply)["version"].as_string() == "0.2.1" &&
            first(download)["type"].as_string() == "update_download" &&
            first(download)["version"].as_string() == "0.2.2", "the update staged is installed, and the one a "
            "metered connection holds back downloaded, each by its version");
        // The relay: a grant typed is sent, an empty row keeps the one in place, which its removal alone takes away.
        form relay;
        relay.fields["relay_url"] = "https://relay.example/api/";
        relay.fields["grant"] = " ";
        const json kept = first(requests_of("save", relay, none))["settings"];
        relay.fields["grant"] = " abc.def ";
        const json sent = first(requests_of("save", relay, none))["settings"];
        json held = json::object();
        held["relay"] = json::object();
        held["relay"]["url"] = "https://held.example/api/";
        const json removed = first(requests_of("remove_grant", relay, held))["settings"];
        check(!kept.contains("grant") && sent["grant"].as_string() == "abc.def" && removed.contains("grant") &&
            removed["grant"].as_string().empty() && removed["url"].as_string() == "https://held.example/api/",
            "a grant typed goes to the service, an empty row keeps the grant in place, which its removal takes away "
            "with the address the service holds");
        // The rules of the activity go over the settings the service gives, and none without them.
        form activity;
        activity.fields["wait_idle"] = "no";
        activity.fields["idle_minutes"] = "12";
        json status = service(true, false);
        status["resources"] = json::parse_or_null(R"({"idle_minutes": 5, "wait_idle": true,
            "schedule": [{"weekdays": 31, "begin": 480, "end": 1080}]})");
        const action_requests saved = requests_of("save_resources", activity, status);
        check(first(saved)["type"].as_string() == "resources" && !first(saved)["settings"]["wait_idle"].as_bool(true) &&
            first(saved)["settings"]["idle_minutes"].as_double() == 12 &&
            first(saved)["settings"]["schedule"].size() == 1 &&
            requests_of("save_resources", activity, none).refusal == "no_service",
            "the rules of the activity go over the settings of the service, its schedule kept, and none without them");
        activity.fields["idle_minutes"] = "0";
        const action_requests none_waited = requests_of("save_resources", activity, status);
        check(none_waited.refusal.empty() && first(none_waited)["settings"]["idle_minutes"].as_double(-1) == 0,
            "an idle time of 0 minutes is taken (0.11.0)");
        activity.fields["idle_minutes"] = "-1";
        const action_requests low = requests_of("save_resources", activity, status);
        check(low.refusal == "resource_bounds" && low.row == "idle_minutes" && low.requests.size() == 0,
            "a rule out of its bounds is refused, its row named");
    }

    // The refusals said in plain words, and the sentences that the elevated program asks to confirm (0.9.0).
    void refusals_and_confirmations()
    {
        const language en = language::english, fr = language::french;
        const std::string missing = plain_refusal("relay: 403 the creation of a session needs a grant of the operator "
            "of the relay");
        const std::string infrastructure = plain_refusal("relay: 403 this relay serves the infrastructures of its "
            "masters alone");
        const std::string not_master = plain_refusal("this computer holds no identity of a master");
        check(missing == "refusal_grant_missing" && infrastructure == "refusal_infrastructure" &&
              not_master == "refusal_not_master" && plain_refusal("the disk is full").empty() &&
              translated(missing, en) && translated(missing, fr) && translated(infrastructure, fr) &&
              translated(not_master, fr),
            "a refusal of the first steps of an infrastructure is said in plain words, any other error as it comes");
        json status = json::object();
        status["policy"]["pseudonymize"] = true;
        status["policy"]["local_documents"] = true;
        status["relay"]["url"] = "https://cydral-technology.eu/api/training/v1/";
        json fictive_off = json::array(), same = json::array(), import_off = json::array();
        json relay_moved = json::array(), relay_kept = json::array(), relay_hidden = json::array();
        // The policy as the window stages it: the whole policy over the one the service holds (merged_policy()).
        json q = json::object();
        q["type"] = "policy";
        q["policy"] = status["policy"];
        q["base"] = "0123";
        q["policy"]["pseudonymize"] = false;
        fictive_off.push_back(q);
        q["policy"]["pseudonymize"] = true;
        same.push_back(q);
        status["policy"]["import_pseudonymize"] = true;
        q["policy"]["import_pseudonymize"] = false;
        import_off.push_back(q);
        json r = json::object();
        r["type"] = "relay";
        r["settings"]["url"] = "https://relay.example.org/api/training/v1/";
        relay_moved.push_back(r);
        r["settings"]["url"] = "https://cydral-technology.eu/api/training/v1/";
        relay_kept.push_back(r);
        r["settings"]["url"] = "https://evil.example?.cydral-technology.eu/api/training/v1/";
        relay_hidden.push_back(r);
        const std::string off = sensitive_sentence("save_policy", fictive_off, status, en);
        const std::string moved = sensitive_sentence("save", relay_moved, status, fr);
        const std::string hidden = sensitive_sentence("save", relay_hidden, status, en);
        check(!sensitive_sentence("join", json::array(), status, en).empty() &&
              !sensitive_sentence("relinquish", json::array(), status, en).empty() &&
              off.find(text("short_more_fictive", en)) != std::string::npos &&
              sensitive_sentence("save_policy", import_off, status, en).find(text("short_more_fictive", en)) !=
                  std::string::npos &&
              sensitive_sentence("save_policy", same, status, en).empty() &&
              moved.find("relay.example.org") != std::string::npos &&
              hidden.find("evil.example") != std::string::npos && hidden.find("cydral") == std::string::npos &&
              sensitive_sentence("save", relay_kept, status, en).empty() &&
              sensitive_sentence("enable", json::array(), status, en).empty(),
            "the elevated program asks to confirm a change that moves data or trust off the computer, as the window "
            "stages it, naming the host the service takes, and no other change");
        json export_to = json::array();
        json e = json::object();
        e["type"] = "master_export";
        e["folder"] = "C:\\Users\\a\\\xE2\x80\xAEtxt.exe\\models";
        export_to.push_back(e);
        const std::string shown = sensitive_sentence("export", export_to, status, en);
        check(shown.find("\xE2\x80\xAE") == std::string::npos && shown.find("txt.exe") != std::string::npos,
            "a path in a confirmation shows its names in the order Windows reads them");
        // The requests as the window stages them (requests_of()): a master to follow named by its whole fingerprint,
        // the lead, an import folder, and a policy that weakens the protection, raises the quota or opens the
        // documents to the teachers.
        const std::string fingerprint(64, 'a');
        form to_follow;
        to_follow.fields = {{"master_fingerprint", fingerprint}};
        const std::string follow = sensitive_sentence("follow", requests_of("follow", to_follow, status).requests,
            status, en);
        const std::string lead = sensitive_sentence("lead", requests_of("lead", form(), status).requests, status, en);
        json folders = json::array(), no_import = json::array();
        json account = json::object();
        account["type"] = "account_folders";
        account["folders"]["import_folder"] = "D:\\Import";
        folders.push_back(account);
        account["folders"]["import_folder"] = std::string();
        no_import.push_back(account);
        json held = status;
        held["policy"]["noise_floor"] = 0.5;
        held["policy"]["max_epsilon"] = 8.0;
        held["policy"]["daily_transfer_mb"] = 256;
        held["policy"]["teacher_documents"] = false;
        json weaker = json::array();
        json w = json::object();
        w["type"] = "policy";
        w["policy"] = held["policy"];
        w["policy"]["noise_floor"] = 0.25;
        w["policy"]["daily_transfer_mb"] = 0;
        w["policy"]["teacher_documents"] = true;
        weaker.push_back(w);
        const std::string loosened = sensitive_sentence("save_policy", weaker, held, en);
        check(follow.find(fingerprint) != std::string::npos && lead == text("short_lead", en) &&
              sensitive_sentence("save_folders", folders, status, en).find("D:\\Import") != std::string::npos &&
              sensitive_sentence("save_folders", no_import, status, en).empty() &&
              loosened.find(text("short_more_protection", en)) != std::string::npos &&
              loosened.find(text("short_more_quota", en)) != std::string::npos &&
              loosened.find(text("short_more_teachers", en)) != std::string::npos,
            "the confirmation names the whole fingerprint of the master to follow, the lead, a new import folder, and "
            "a policy that weakens the protection, lifts the quota or gives the documents to the teachers");
    }

    // The two tiers of the changes and what the elevated program asks to confirm (0.10.0).
    void tiers_and_confirmations()
    {
        const language en = language::english;
        json status = json::object();
        status["compute"] = false;
        status["roles"]["role"]["computer"]["available"] = false;
        // Every action of an administrator is said in plain words, none of the first tier but what gives more.
        bool said = true, quiet = true;
        for (const action_spec& a : actions())
        {
            const std::string sentence = confirmation_sentence(a.label, json::array(), status, en);
            if (a.reach == action_reach::administrator)
                said = said && !sentence.empty();
            else
                quiet = quiet && sentence.empty();
        }
        check(said && quiet, "the elevated program says every change of an administrator in plain words, and asks "
            "nothing more for a change of the first tier");
        check(confirmation_sentence("forget_former", json::array(), status, en) ==
                say("short_confirm", en, {{"{w}", text("confirm_forget_former", en)}}) &&
              confirmation_sentence("apply_update", json::array(), status, en) == text("short_apply_update", en),
            "a statement of the page takes the question of the dialog, other actions their own question");
        /*
            The actions of the master on its pool (0.14.0): of the first tier, the page asking its question before
            those that end or remove, and a session that takes up an export, which the service reads, said to the
            elevated program when the service asks for that consent.
        */
        json taking_up = json::array();
        json create = json::object();
        create["type"] = "master_create";
        create["master"]["start_from"] = "C:\\Exports\\parameters.bin";
        taking_up.push_back(create);
        bool master_local = true;
        for (const char* name : {"create", "new_version", "dissolve", "purge", "destroy_schema", "accept", "assign",
                "readmit", "exclude", "assign_teacher", "export", "give_configuration", "student_setup"})
            for (const action_spec& a : actions())
                if (std::string(a.label) == name)
                    master_local = master_local && a.reach == action_reach::local;
        bool asked_first = true;
        for (const action_spec& a : actions())
            if (std::string(a.label) == "dissolve" || std::string(a.label) == "purge" ||
                    std::string(a.label) == "destroy_schema" || std::string(a.label) == "exclude" ||
                    std::string(a.label) == "give_configuration")
                asked_first = asked_first && *a.confirm;
        check(master_local && asked_first && confirmation_sentence("create", taking_up, status, en) ==
            text("short_create", en) && confirmation_sentence("dissolve", json::array(), status, en).empty(),
            "the actions of the master on its pool need no prompt of Windows, those that end or remove asking first, "
            "a session that takes up an export said to the elevated program");
        // A computer that takes part on its own again gives more; kept out, or already in, it asks nothing.
        json computer = json::array(), out = json::array();
        json c = json::object();
        c["type"] = "student_computer";
        c["name"] = "PC";
        c["available"] = true;
        computer.push_back(c);
        c["available"] = false;
        out.push_back(c);
        json in = status;
        in["roles"]["role"]["computer"]["available"] = true;
        check(sensitive_sentence("save_computer", computer, status, en) == text("short_available", en) &&
              sensitive_sentence("save_computer", out, status, en).empty() &&
              sensitive_sentence("save_computer", computer, in, en).empty(),
            "a computer that takes part on its own again asks for the consent of an administrator");
        // What a policy gives more, member by member; a stricter policy gives nothing more.
        json before = json::parse_or_null(R"({"families": ["word", "pdf"], "excluded_extensions": ["tmp"],
            "max_file_mb": 25, "pseudonymize": true, "import_pseudonymize": true, "keep_cities": false,
            "date_shift_days": 180, "local_documents": false, "noise_floor": 5.5, "max_epsilon": 10, "delta": 1e-6,
            "teacher_generation": false, "refused_licenses": ["NC"], "teacher_documents": false,
            "daily_transfer_mb": 256})");
        const auto widened = [&](const char* member, const json& value) {
            json after = before;
            after[member] = value;
            return policy_widenings(before, after);
        };
        const auto one = [](const std::vector<std::string>& v, const char* w) { return v.size() == 1 && v[0] == w; };
        check(one(widened("families", json::parse_or_null(R"(["word", "pdf", "excel"])")), "families") &&
              one(widened("excluded_extensions", json::array()), "extensions") &&
              one(widened("max_file_mb", 64), "size") && one(widened("pseudonymize", false), "fictive") &&
              one(widened("import_pseudonymize", false), "fictive") && one(widened("keep_cities", true), "cities") &&
              one(widened("date_shift_days", 30), "dates") && one(widened("local_documents", true), "documents") &&
              one(widened("noise_floor", 1.0), "protection") && one(widened("max_epsilon", 0), "protection") &&
              one(widened("delta", 1e-5), "protection") && one(widened("teacher_generation", true), "generation") &&
              widened("refused_licenses", json::parse_or_null(R"(["nc", "GPL"])")).empty() &&
              one(widened("refused_licenses", json::array()), "licenses") &&
              one(widened("teacher_documents", true), "teachers") && one(widened("daily_transfer_mb", 0), "quota") &&
              one(widened("daily_transfer_mb", 512), "quota"),
            "each member of a policy that gives more of the documents is named, a license compared case ignored");
        json stricter = before;
        stricter["families"] = json::parse_or_null(R"(["pdf"])");
        stricter["excluded_extensions"] = json::parse_or_null(R"(["tmp", "bak"])");
        stricter["max_file_mb"] = 10;
        stricter["date_shift_days"] = 365;
        stricter["noise_floor"] = 13;
        stricter["max_epsilon"] = 4;
        stricter["daily_transfer_mb"] = 128;
        json fields = json::object();
        fields["noise_floor"] = 5.5;
        check(policy_widenings(before, stricter).empty() && policy_widenings(before, before).empty() &&
              policy_widenings(before, fields).empty() &&
              one(policy_widenings(before, json::parse_or_null(R"({"local_documents": true})")), "documents"),
            "a stricter or equal policy gives nothing more, a member missing keeping the value in force");
    }

    void layout_of_the_view()
    {
        const language en = language::english;
        const json layout = layout_json(en), french = layout_json(language::french);
        size_t listed = 0;
        for (const json& sec : layout["sections"].elements())
            listed += sec["pages"].size();
        const json& session = layout["pages"]["session"];
        const json& current = c(session["cards"])[size_t(0)];
        check(layout["sections"].size() == 5 && listed == 15 && layout["pages"].size() == 15 &&
            c(layout["sections"])[size_t(1)]["name"].as_string() == text("section_training", en) &&
            session["master"].as_bool(false) && session["section"].as_string() == "training" &&
            current["key"].as_string() == "card_current_session" && current["kind"].as_string() == "facts" &&
            current["actions"].size() == 5,
            "the layout gives the sections of the rail with their pages, each page its cards and their actions");
        // The settings save themselves (0.9.0): their actions show no button, and the bar of their pages restores the
        // default values.
        bool buttons = false;
        for (const auto& page : layout["pages"].items())
        {
            for (const json& name : page.second["bar"].elements())
                buttons = buttons || layout["actions"][name.as_string()]["automatic"].as_bool(false);
            for (const json& card : page.second["cards"].elements())
                for (const json& name : card["actions"].elements())
                    buttons = buttons || layout["actions"][name.as_string()]["automatic"].as_bool(false);
        }
        const json& documents_bar = layout["pages"]["documents"]["bar"];
        // The five pages of the settings that save themselves restore their defaults from their bar.
        bool restores = true;
        for (const char* page : {"documents", "privacy", "sharing", "activity", "connection"})
        {
            bool has = false;
            for (const json& name : layout["pages"][page]["bar"].elements())
                has = has || name.as_string() == "reset_defaults";
            restores = restores && has;
        }
        check(!buttons && restores && layout["actions"]["save_policy"]["automatic"].as_bool(false) &&
            layout["actions"]["save_folders"]["automatic"].as_bool(false) &&
            layout["actions"]["save_resources"]["automatic"].as_bool(false) &&
            layout["actions"]["save"]["automatic"].as_bool(false) &&
            layout["actions"]["save_computer"]["automatic"].as_bool(false) &&
            !layout["actions"]["create"]["automatic"].as_bool(false) && documents_bar.size() == 1 &&
            c(documents_bar)[size_t(0)].as_string() == "reset_defaults" &&
            layout["actions"]["reset_defaults"]["reach"].as_string() == "window" &&
            layout["rows"]["max_file_mb"]["initial"].as_string() == "25" &&
            layout["rows"]["cpu_cap_percent"]["initial"].as_string() == "90" &&
            layout["rows"]["gpu_cap_percent"]["initial"].as_string() == "80",
            "the settings save themselves without a button, their pages restore the defaults, those of 0.9.0");
        const json& wait = layout["rows"]["wait_idle"];
        const json& objective = layout["rows"]["objective"];
        check(wait["kind"].as_string() == "toggle" && wait["initial"].as_string() == "yes" &&
            wait["page"].as_string() == "activity" && wait["hint"].as_string() == text("wait_idle_hint", en) &&
            layout["rows"]["rounds"]["unit"].as_string() == text("unit_rounds", en) &&
            objective["choices"]["values"].size() == 4 &&
            c(objective["choices"]["lines"])[size_t(1)].as_string() == text("choice_objective_distillation", en),
            "a row gives its kind, its first value, its page, its hint, its unit and the words of its choices");
        // Each row says what guides its filling: the bounds of a number, those of a rule of the activity in the
        // unit of its row, the form of a text, the values to tick and the most items of a list.
        const json& rows_of = layout["rows"];
        check(rows_of["idle_minutes"]["guide"]["min"].as_double() == 0 &&
            rows_of["idle_minutes"]["guide"]["max"].as_double() == 240 &&
            rows_of["memory_floor"]["guide"]["min"].as_double() == 5 &&
            rows_of["memory_floor"]["guide"]["max"].as_double() == 90 &&
            rows_of["rounds"]["guide"]["max"].as_double() == 1000000 &&
            rows_of["daily_transfer_mb"]["guide"]["zero_or_min"].as_double() == 64 &&
            rows_of["master_fingerprint"]["guide"]["pattern"].as_string() == "^[0-9a-f]{64}$" &&
            rows_of["master_fingerprint"]["guide"]["lower"].as_bool(false) &&
            rows_of["master_fingerprint"]["guide"]["form"].as_string() == text("guide_fingerprint", en) &&
            rows_of["computer_name"]["guide"]["max_bytes"].as_int() == 64 &&
            rows_of["languages"]["kind"].as_string() == "options" &&
            rows_of["languages"]["choices"]["values"].size() == 5 &&
            c(rows_of["tasks"]["choices"]["lines"])[size_t(3)].as_string() == text("choice_tasks_translation", en) &&
            rows_of["teachers"]["kind"].as_string() == "teachers" &&
            rows_of["teachers"]["guide"]["max_items"].as_int() == 8 &&
            rows_of["refused_licenses"]["kind"].as_string() == "tags" &&
            rows_of["refused_licenses"]["guide"]["max_bytes"].as_int() == 64 &&
            rows_of["included_folders"]["guide"]["max_items"].as_int() == 64 &&
            !rows_of["pseudonymize"].contains("guide"),
            "a row gives what guides its filling: bounds, forms, values to tick and the most items of a list");
        // The families of documents as chips, each named by a text of its own (test_window_bounds checks them against
        // the families of the core).
        const std::vector<std::string> keys = text_keys();
        const json& families = rows_of["families"]["choices"];
        bool families_named = families["values"].size() == 9 && families["lines"].size() == 9;
        for (size_t k = 0; families_named && k < 9; ++k)
            families_named = c(families["lines"])[k].as_string() == text("family_" +
                c(families["values"])[k].as_string(), en) && std::count(keys.begin(), keys.end(), "family_" +
                c(families["values"])[k].as_string()) == 1;
        check(rows_of["families"]["kind"].as_string() == "chips" && families_named &&
            rows_of["families"]["page"].as_string() == "documents",
            "the families of documents are chips of the page of the data, each named by a text of its own");
        const json& purge = layout["actions"]["purge"];
        check(purge["style"].as_string() == "danger" && purge["reach"].as_string() == "local" &&
            purge["confirm"].as_string() == text("confirm_purge", en) &&
            layout["actions"]["follow"]["reach"].as_string() == "administrator" &&
            layout["actions"]["leave"]["confirm"].as_string() == text("confirm_leave", en) &&
            layout["actions"]["leave"]["reach"].as_string() == "local" &&
            layout["actions"]["check_updates"]["reach"].as_string() == "anyone" &&
            layout["actions"]["save_folders"]["reach"].as_string() == "anyone" &&
            layout["actions"]["save_policy"]["reach"].as_string() == "local" &&
            layout["actions"]["open_site"]["reach"].as_string() == "window" &&
            !layout["actions"]["create"].contains("confirm"),
            "an action gives its style, who may run it and the question it asks first, the folders of an account "
            "saved by anyone, an action of an administrator confirmed by the elevated program (0.10.0)");
        check(layout["texts"].size() == text_keys().size() && french["language"].as_string() == "fr" &&
            french["texts"]["role_student"].as_string() == "\xC3\x89l\xC3\xA8ve" &&
            french["pages"]["documents"]["bar"].size() == 1 &&
            layout["version"].as_string() == ALBIREO_TRAINING_VERSION &&
            layout["new_schema"].as_string() == std::string(new_schema),
            "the layout carries every text in its language, the bar of a page, the version of the component and the "
            "value of the entry of a new schema");
    }

    json sample_status()
    {
        return json::parse_or_null(R"({"compute": false, "enabled": true,
            "reasons": ["disabled", "user_active", "gpu_active", "something_new"],
            "unavailable": ["cpu_temperature", "a_new_sensor"], "resume_in": 125, "cpu_cap": 1,
            "readings": {"cpu_celsius": 85.5, "gpu_celsius": -1, "memory_available": 0.42, "other_gpu": 0.31,
                "disk_free": 53687091200},
            "resources": {"enabled": true, "wait_idle": true, "idle_minutes": 5, "memory_floor": 0.2,
                "memory_margin": 0.1, "cpu_max_celsius": 90, "cpu_warm_margin": 8, "cpu_cap_percent": 60,
                "gpu_pause_margin": 5, "gpu_resume_margin": 15, "upload_bytes_per_second": 4000000},
            "update": {"state": "ready", "staged": "0.2.1", "automatic": true}, "workspace": "D:\\work",
            "budget": 10737418240, "reserve": -1, "relay": {"url": "https://relay.example/api/"},
            "policy": {"pseudonymize": true, "max_file_mb": 64,
                "families": ["text", "pdf", "spreadsheets_of_tomorrow"]},
            "collection": {"on": true, "state": "waiting", "holds": [], "listed": 0, "examined": 0, "used": -1,
                "added": 0, "excluded": 0, "started_at": 0, "ended_at": 0, "reasons": {}},
            "roles": {"role": {"master": true, "fingerprint": "0123456789abcdef0123456789abcdef"},
                "installations": {"master": "0f0e0d0c0b0a09080706050403020100"},
                "student": {"title": "Astro", "accepted": true, "round": 4, "corpus_documents": -1,
                    "local_loss": 1.5},
                "master": {"session": "s1", "created": true, "title": "Cygnus", "schema": "main", "version": 2,
                    "objective": "distillation", "rounds": 3, "rounds_planned": 10, "members": 5, "queued": 2,
                    "pending": [{"key": "k1"}], "last_rounds": [{"validated": 2.5, "accepted": true},
                    {"loss": 3, "accepted": false}, {"validated": 2.25, "accepted": true}]},
                "events": ["2026-12-05T08:00:00Z master: first", "2026-12-05T08:01:00Z student: second", "plain"]},
            "distillation": {"held": 3, "step": "downloading", "download_percent": 40, "teacher": 1, "teachers": 2,
                "target": 10, "counts": {"kept": 4, "questions": 9, "rejected": {"length": 2, "question_secret": 1,
                "unknown_reason": 1}}}})");
    }

    void state_of_the_view()
    {
        const language en = language::english;
        const json s = sample_status();
        const json st = state_json(s, view_choices(), en);
        const json& hero = st["hero"];
        check(st["service"].as_bool(false) && st["leads"].as_bool(false) && !st.contains("administrator") &&
            hero["tone"].as_string() == "caution" && hero["title"].as_string() == text("paused", en) &&
            hero["detail"].as_string() == say("hero_resume_in", en, {{"{m}", "3"}}) && hero["reasons"].size() == 3 &&
            lists(hero["reasons"], text("pause_user_active", en)) && lists(hero["reasons"], "something_new") &&
            lists(hero["missing"], text("sensor_cpu_temperature", en)) && lists(hero["missing"], "a_new_sensor") &&
            hero["banner"]["text"].as_string() == say("banner_ready_automatic", en, {{"{v}", "0.2.1"}}),
            "the head says why the computation waits, when it may resume, the sensors it lacks and the update ready, "
            "a reason or a sensor the table does not name in the words of the service");
        const json& cards = st["cards"];
        const json& current = cards["card_current_session"];
        check(cards["card_role"]["badge"].as_string() == text("role_master", en) &&
            current["badge"].as_string() == text("badge_running", en) &&
            fact_of(current, text("fact_schema", en)) == "main, " + say("schema_version", en, {{"{n}", "2"}}) &&
            fact_of(current, text("fact_pending", en)) == "1" && fact_of(current, text("fact_last_loss", en)) ==
            "2.2500" && fact_of(current, text("fact_objective", en)) == text("choice_objective_distillation", en),
            "the card of the session shown gives where it stands, its schema, the requests waiting and its last loss");
        // A session by fragments names them (0.16.0); one that synchronizes the whole model says nothing of them.
        {
            json by_fragments = s;
            by_fragments["roles"]["master"]["fragments"] = 4;
            const json fragmented = state_json(by_fragments, view_choices(), en);
            check(fact_of(fragmented["cards"]["card_current_session"], text("fact_fragments", en)) ==
                say("fragments_words", en, {{"{n}", "4"}}) &&
                fact_of(current, text("fact_fragments", en)) == "?",
                "the card of a session by fragments names them, and that of a session without them says nothing");
        }
        check(fact_of(cards["card_subscription"], text("fact_documents", en)) == text("documents_not_counted", en) &&
            fact_of(cards["card_corpus"], text("fact_documents", en)) == text("documents_not_counted", en) &&
            fact_of(cards["card_workspace"], text("fact_budget", en)) == "10.0 " + text("unit_gib", en) &&
            fact_of(cards["card_workspace"], text("fact_reserve", en)) == "-" &&
            fact_of(cards["card_relay"], text("fact_grant", en)) == text("grant_none", en) &&
            cards["card_relay"]["note"].as_string() == text("grant_needed_note", en) &&
            fact_of(cards["card_relay"], text("fact_installation", en)) == "0f0e0d0c0b0a09080706050403020100" &&
            fact_of(cards["card_updates"], text("fact_update", en)) == say("update_ready", en, {{"{v}", "0.2.1"}}),
            "the cards give a corpus not counted yet, the workspace, the grant a master needs with the installation "
            "it names, and the update ready");
        // A student whose generation has not taken the teacher it is given yet starts with it, named by its model; a
        // student given no teacher waits for its master (0.11.0).
        json taking = sample_status();
        taking["roles"]["student"]["teacher"] = json::parse_or_null(
            R"({"model": "m-x", "state": "", "dialogues": 8, "name": "", "publisher": "", "license": ""})");
        const json starting = state_json(taking, view_choices(), en)["cards"]["card_subscription"];
        taking["roles"]["student"]["teacher"]["model"] = "";
        const json unassigned = state_json(taking, view_choices(), en)["cards"]["card_subscription"];
        check(fact_of(starting, text("fact_teacher", en)) == "m-x" &&
            fact_of(starting, text("fact_writing", en)) == text("say_teacher_starting", en) &&
            fact_of(unassigned, text("fact_writing", en)) == text("say_teacher_waiting", en),
            "a student starts with a teacher its generation has not taken yet, and waits for its master without one");
        const json& gauges = st["gauges"];
        check(gauges.size() == 4 && c(gauges)[size_t(0)]["value"].as_string() == "85.5 \xC2\xB0" "C" &&
            c(gauges)[size_t(0)]["tone"].as_string() == "caution" &&
            c(gauges)[size_t(1)]["value"].as_string() == "42 %" && c(gauges)[size_t(2)]["value"].as_string() ==
            "1 %" && c(gauges)[size_t(3)]["tone"].as_string() == "caution" &&
            c(gauges)[size_t(1)]["note"].as_string() == say("gauge_memory_note", en, {{"{m}", "20 %"},
            {"{r}", "30 %"}}),
            "the gauges give a warm processor, the memory left with the floor and the margin the protection applies, "
            "the cap and the graphics card other programs take");
        const json& events = st["events"];
        check(events.size() == 3 && c(events)[size_t(0)]["text"].as_string() == "plain" &&
            !c(events)[size_t(0)].contains("time") && c(events)[size_t(0)]["role"].as_string() == "service" &&
            c(events)[size_t(1)]["role"].as_string() == "student" &&
            c(events)[size_t(1)]["time"].as_string() == "2026-12-05T08:01:00Z" &&
            c(events)[size_t(2)]["text"].as_string() == "first",
            "the events come newest first, each with its time and the role that tells it");
        const json& graph = st["graph"];
        const json& loss = st["loss"];
        check(graph["leads"].as_bool(false) && graph["at_work"].as_int(0) == 5 && graph["waiting"].as_int(0) == 1 &&
            graph["iteration"].as_int(0) == 3 && graph["queued"].as_int(0) == 2 && !graph["running"].as_bool(true) &&
            loss["losses"].size() == 2 && loss["accepted"].size() == 3 && loss["last"].as_string() == "2.250" &&
            loss["delta"].as_string() == "\xE2\x88\x92 0.250 " + text("since_last", en) &&
            loss["better"].as_bool(false), "the drawing of the session counts the members at work and the computers "
            "waiting, the curve gives the losses validated, the iterations kept and the last change");
        const json& g = st["generation"];
        check(g["active"].as_bool(false) && g["step"].as_string() == text("step_downloading", en) &&
            g["download"].as_int(0) == 40 && g["teacher"].as_string() == say("teacher_of", en, {{"{t}", "1"},
            {"{n}", "2"}}) && std::fabs(g["part"].as_double() - 0.4) < 1e-9 && g["refused"].size() == 3 &&
            lists(g["refused"], say("refused_reason", en, {{"{r}", text("rejected_length", en)}, {"{n}", "2"}})) &&
            lists(g["refused"], say("refused_reason", en, {{"{r}", say("rejected_question", en,
            {{"{r}", text("rejected_secret", en)}})}, {"{n}", "1"}})) &&
            lists(g["refused"], say("refused_reason", en, {{"{r}", "unknown_reason"}, {"{n}", "1"}})),
            "a generation gives its step, its download, its teacher, its share and the dialogues refused with their "
            "reasons");
        // The engine of Albireo and the speed of its teacher, told while the generation runs (0.9.0).
        json running = sample_status();
        running["distillation"]["step"] = "generating";
        running["distillation"]["computing"] = json::parse_or_null(R"({"variant": "cuda", "devices": "GeForce GTX",
            "tokens_per_second": 12.5})");
        const json at_work = state_json(running, view_choices(), en);
        running["distillation"]["step"] = "done";
        const json finished = state_json(running, view_choices(), en);
        check(at_work["generation"]["computing"].as_string() == say("generation_computing", en, {{"{e}", "cuda"},
            {"{d}", "GeForce GTX"}}) + " " + say("generation_speed", en, {{"{s}", "12.5"}}) &&
            !finished["generation"].contains("computing"),
            "a generation names its engine, its devices and its speed while it runs, and none once it ended");
        const json& values = st["values"];
        check(values["wait_idle"].as_string() == "yes" && values["idle_minutes"].as_string() == "5" &&
            values["memory_floor"].as_string() == "20" && values["upload_bytes_per_second"].as_string() == "4000" &&
            values["relay_url"].as_string() == "https://relay.example/api/" &&
            values["max_file_mb"].as_string() == "64" && !values.contains("master_fingerprint") &&
            values["families"].as_string() == "text;pdf;spreadsheets_of_tomorrow" &&
            !values.contains("included_folders") && !st.contains("folders_known") && !st.contains("families"),
            "the rows take the rules of the activity in their units, the relay and the policy, its families for the "
            "chips, and no folder without the account of the window");
        // The folders of the account of the window (D20): its own, saved without the rights of an administrator.
        json mine = sample_status();
        mine["account"] = json::parse_or_null(R"({"known": true, "source": "own", "folders": {"included_folders":
            ["C:\\Docs"], "excluded_folders": ["C:\\Docs\\Private"], "import_folder": ""}})");
        const json owned = state_json(mine, view_choices(), en);
        json unknown = sample_status();
        unknown["account"] = json::parse_or_null(R"({"known": false, "source": "unknown", "folders": {}})");
        const json unread = state_json(unknown, view_choices(), en);
        check(owned["values"]["included_folders"].as_string() == "C:\\Docs" &&
            owned["values"]["excluded_folders"].as_string() == "C:\\Docs\\Private" &&
            owned["actions"]["save_folders"].as_bool(false) &&
            owned["cards"]["card_folders"]["note"].as_string() == text("folders_own", en) &&
            !unread["actions"]["save_folders"].as_bool(true) &&
            unread["cards"]["card_folders"]["note"].as_string() == text("folders_unknown", en) &&
            st["cards"]["card_folders"]["note"].as_string() == text("folders_unknown", en),
            "the folders of the account fill their rows, which an account the service could not read cannot save");
        // The parts the configuration of the students holds, ticked for the next revision (0.14.0).
        json giving = sample_status();
        giving["roles"]["managed"] = json::parse_or_null(R"({"revision": 3, "configuration": {"policy":
            {"max_file_mb": 20}, "resources": {"idle_minutes": 0}, "available": true}})");
        check(state_json(giving, view_choices(), en)["values"]["managed_parts"].as_string() ==
                "policy;activity;available" &&
            !state_json(sample_status(), view_choices(), en)["values"].contains("managed_parts"),
            "the parts of the configuration the master gives are those ticked for its next revision, the row "
            "keeping every part before the first one");
        // Folders of the former policy, which stay unseen, none, or folders out of their form, which read nothing.
        const auto note_of = [&](const char* source) {
            json status = sample_status();
            status["account"] = json::object();
            status["account"]["known"] = true;
            status["account"]["source"] = source;
            status["account"]["folders"] = json::object();
            const json shown = state_json(status, view_choices(), en);
            return shown["cards"]["card_folders"]["note"].as_string() + "|" +
                shown["cards"]["card_folders"]["note_tone"].as_string() + "|" +
                (shown["values"]["included_folders"].as_string().empty() ? "empty" : "filled");
        };
        check(note_of("former") == text("folders_former", en) + "|dim|empty" &&
            note_of("profile") == text("folders_profile", en) + "|dim|empty" &&
            note_of("invalid") == text("folders_invalid", en) + "|caution|empty",
            "the card of the folders says where they come from: the former policy, the profile, or folders out of "
            "their form, said as a caution");
        const json& a = st["actions"];
        check(!a["enable"].as_bool(true) && a["disable"].as_bool(false) && a["pause"].as_bool(false) &&
            !a["resume"].as_bool(true) && !a["purge"].as_bool(true) && a["leave"].as_bool(false) &&
            a["collection_stop"].as_bool(false) && !a["collection_start"].as_bool(true) && !a["join"].as_bool(true) &&
            a["apply_update"].as_bool(false) &&
            !a["download_update"].as_bool(true) && a["show_key"].as_bool(false) &&
            a["copy_installation"].as_bool(false), "the actions that apply to the state, the others held back");
        const json french = state_json(s, view_choices(), language::french);
        check(french["hero"]["title"].as_string() == text("paused", language::french) &&
            c(french["gauges"])[size_t(0)]["value"].as_string() == "85,5 \xC2\xB0" "C" &&
            fact_of(french["cards"]["card_workspace"], text("fact_budget", language::french)) == "10,0 " +
            text("unit_gib", language::french), "the state in French, its decimals after a comma");
        // A computation under way.
        json computing = sample_status();
        computing["compute"] = true;
        computing["reduced"] = json::parse_or_null(R"(["cpu_warm"])");
        computing["cpu_cap"] = 45;
        const json busy = state_json(computing, view_choices(), en);
        check(busy["hero"]["tone"].as_string() == "good" &&
            busy["hero"]["detail"].as_string() == say("hero_computing_detail", en, {{"{c}", "45"}}) &&
            lists(busy["hero"]["reasons"], text("reduced_cpu_warm", en)) &&
            c(busy["gauges"])[size_t(2)]["tone"].as_string() == "accent",
            "a computation under way says its cap and what lowers it");
        // The rules let the computer compute and nothing asks for it (0.10.0): a session of its master waits for its
        // students, or the computer waits for a session, joining those of its master on its own or on request.
        json idle = json::object();
        idle["compute"] = true;
        idle["enabled"] = true;
        idle["confined"] = true;
        const json unpinned = state_json(idle, view_choices(), en);
        idle["roles"]["role"]["master"] = false;
        const json unfollowed = state_json(idle, view_choices(), en);
        idle["roles"]["role"]["fingerprint"] = std::string(64, 'a');
        idle["roles"]["role"]["computer"]["joins_on_its_own"] = false;
        const json ready = state_json(idle, view_choices(), en);
        idle["roles"]["role"]["computer"]["joins_on_its_own"] = true;
        const json ready_own = state_json(idle, view_choices(), en);
        json leading = idle;
        leading["roles"]["role"]["master"] = true;
        const json lead_alone = state_json(leading, view_choices(), en);
        // A master whose sessions do not run: one paused, one being created or refused, or none left that runs.
        const auto lead_with = [&](const char* sessions) {
            json l = leading;
            l["roles"]["schemas"] = json::parse_or_null(sessions);
            return state_json(l, view_choices(), en);
        };
        const json lead_paused = lead_with(R"([{"session": "s1", "schema": "main", "title": "Summer", "created": true,
            "paused": true, "members": 2}, {"session": "s0", "schema": "main", "created": true, "ended": true}])");
        const json lead_creating = lead_with(R"([{"session": "s1", "schema": "main", "created": false}])");
        const json lead_refused = lead_with(R"([{"session": "s1", "schema": "main", "created": false,
            "create_error": "refused"}])");
        const json lead_over = lead_with(R"([{"session": "s1", "schema": "main", "created": true, "members": 2,
            "superseded": "s2"}, {"session": "s3", "schema": "other", "created": true, "members": 3,
            "destroyed": true}, {"session": "s4", "schema": "third", "created": true, "closed": true}])");
        // A refused session waiting for its purge does not hide a paused one, nor does a paused one without member
        // wait for students.
        const json lead_mixed = lead_with(R"([{"session": "s1", "schema": "main", "created": false,
            "create_error": "refused"}, {"session": "s2", "schema": "other", "title": "Winter", "created": true,
            "paused": true, "members": 0}])");
        // Roles that the service fails to start, said while it lasts.
        json failing = idle;
        failing["roles"] = json();
        failing["roles_problem"] = "the record of the roles cannot be read now";
        const json roles_failed = state_json(failing, view_choices(), en);
        // An update cut short, the switch on: the cards say that the roles stay stopped, never to turn it on.
        json cut_short = idle;
        cut_short["roles"] = json();
        cut_short["enabled"] = false;
        cut_short["switched_on"] = true;
        cut_short["update_interrupted"] = "0.10.0";
        const json held_back = state_json(cut_short, view_choices(), en);
        idle["roles"]["schemas"] = json::parse_or_null(R"([{"session": "s1", "schema": "main", "title": "Summer",
            "created": true, "ended": false, "closed": false, "members": 0}])");
        const json alone = state_json(idle, view_choices(), en);
        idle["roles"]["schemas"] = json::parse_or_null(R"([{"session": "s1", "schema": "main", "title": "Summer",
            "created": true, "ended": false, "closed": false, "members": 2}])");
        const json taught = state_json(idle, view_choices(), en);
        idle["roles"]["schemas"] = json::parse_or_null(R"([{"session": "s1", "schema": "main", "title": "Summer",
            "created": true, "ended": false, "closed": false, "paused": true, "members": 2}])");
        const json paused_session = state_json(idle, view_choices(), en);
        check(ready["hero"]["title"].as_string() == text("hero_ready", en) &&
              ready["hero"]["detail"].as_string() == text("hero_ready_detail_ask", en) &&
              ready_own["hero"]["detail"].as_string() == text("hero_ready_detail_own", en) &&
              unpinned["hero"]["title"].as_string() == text("hero_starting", en) &&
              unpinned["hero"]["detail"].as_string() == text("hero_ready_detail_starting", en) &&
              unpinned["cards"]["card_role"]["note"].as_string() == text("roles_starting_note", en) &&
              roles_failed["cards"]["card_role"]["note"].as_string() == text("roles_stopped_note", en) &&
              held_back["cards"]["card_role"]["note"].as_string() == text("roles_stopped_note", en) &&
              roles_failed["hero"]["tone"].as_string() == "critical" &&
              roles_failed["hero"]["detail"].as_string() == say("hero_roles_failed_detail", en,
                  {{"{e}", "the record of the roles cannot be read now"}}) &&
              lead_mixed["hero"]["title"].as_string() == text("hero_ready", en) &&
              lead_mixed["hero"]["detail"].as_string() == text("hero_ready_detail_paused", en) &&
              unfollowed["hero"]["detail"].as_string() == text("hero_ready_detail_follow", en) &&
              lead_alone["hero"]["detail"].as_string() == text("hero_ready_detail_master", en) &&
              lead_paused["hero"]["title"].as_string() == text("hero_ready", en) &&
              lead_paused["hero"]["detail"].as_string() == text("hero_ready_detail_paused", en) &&
              lead_creating["hero"]["detail"].as_string() == text("hero_ready_detail_creating", en) &&
              lead_refused["hero"]["detail"].as_string() == text("hero_ready_detail_refused", en) &&
              lead_over["hero"]["title"].as_string() == text("hero_ready", en) &&
              lead_over["hero"]["detail"].as_string() == text("hero_ready_detail_none", en) &&
              paused_session["hero"]["title"].as_string() == text("hero_ready", en) &&
              alone["hero"]["title"].as_string() == text("hero_waiting_students", en) &&
              alone["hero"]["detail"].as_string() == say("hero_waiting_students_detail", en, {{"{t}", "Summer"}}) &&
              taught["hero"]["title"].as_string() == text("computing", en),
            "a computer the rules let compute says whether a session of its master waits for its students or it waits "
            "for a session, and what brings one (a master creates it or resumes it, a computer pins a master, then "
            "joins), says the roles start while they are unread and fail while they cannot start, and computes once a "
            "session that runs has members, neither replaced nor destroyed");
        // A component switched on whose worker cannot be confined, then a component switched off: the switch decides
        // Enable and Disable, whatever the rules let compute.
        json unconfined = sample_status();
        unconfined["confined"] = false;
        unconfined["switched_on"] = true;
        unconfined["enabled"] = false;
        const json locked = state_json(unconfined, view_choices(), en);
        json off = sample_status();
        off["switched_on"] = false;
        const json switched_off = state_json(off, view_choices(), en);
        check(locked["hero"]["tone"].as_string() == "critical" &&
            locked["hero"]["title"].as_string() == text("hero_unconfined", en) &&
            locked["hero"]["detail"].as_string() == text("hero_unconfined_detail", en) &&
            !locked["actions"]["enable"].as_bool(true) && locked["actions"]["disable"].as_bool(false) &&
            switched_off["actions"]["enable"].as_bool(false) && !switched_off["actions"]["disable"].as_bool(true),
            "a worker that cannot be confined is said first, and the switch of the component decides Enable and "
            "Disable");
        // A pool longer than the lines the status lists: its counts complete them.
        json large = sample_status();
        large["roles"]["master"]["pool"] = json::parse_or_null(R"([{"identity": "i1", "key": "k2", "in_cohort": true},
            {"identity": "i2", "joining": true}])");
        large["roles"]["master"]["pool_count"] = 250;
        large["roles"]["master"]["pending_count"] = 30;
        const json counted = state_json(large, view_choices(), en);
        check(counted["graph"]["at_work"].as_int(0) == 249 && counted["graph"]["waiting"].as_int(0) == 31 &&
            fact_of(counted["cards"]["card_current_session"], text("fact_pending", en)) == "30" &&
            counted["actions"]["accept"].as_bool(false),
            "the counts of the pool and of the requests complete the lines the status lists");
        // The computers that wait for the decision of the master, listed beside the drawing that counts them.
        json waiting = sample_status();
        waiting["roles"]["schemas"] = json::parse_or_null(R"([{"schema": "main", "version": 2, "default": true,
            "pending": [{"key": "k7", "identity": "abcdef0123456789abcdef", "name": "Salon", "memory_mb": 16384,
            "gpu_mb": 0}], "pool": [{"identity": "i3", "key": "k3", "joining": true}]}])");
        const json listed = state_json(waiting, view_choices(), en);
        const json& w = listed["waiting"];
        check(w["lines"].size() == 2 && !w.contains("count") && w["columns"].size() == 6 &&
            c(c(w["lines"])[size_t(0)]["cells"])[size_t(0)].as_string() == "Salon" &&
            c(c(w["lines"])[size_t(0)]["cells"])[size_t(3)].as_string() == text("state_waiting", en) &&
            c(c(w["lines"])[size_t(0)]["cells"])[size_t(4)].as_string() == "16.0 " + text("unit_gib", en) &&
            c(c(w["lines"])[size_t(1)]["cells"])[size_t(3)].as_string() == text("state_joining", en) &&
            w["note"].as_string() == text("waiting_note", en) &&
            state_json(json::parse_or_null(R"({"compute": false, "roles": {"student": {"session": "s"}}})"),
                view_choices(), en)["waiting"]["empty"].as_string() == text("waiting_master_only", en) &&
            state_json(json::parse_or_null(R"({"roles": {"master": {}}})"), view_choices(), en)
                ["waiting"]["empty"].as_string() == text("hero_no_service", en) &&
            st["graph"]["waiting_label"].as_string() == text("pool_waiting_one", en) &&
            st["graph"]["work_label"].as_string() == text("pool_at_work", en),
            "the computers waiting for their master are listed with their schema and what they declared, on the "
            "computer of the master alone, and the drawing names its boxes in the singular or the plural");
        // The entry of a new schema: no session of the master shown, its teachers and its actions held back.
        view_choices fresh;
        fresh.schema = new_schema;
        const json made = state_json(s, fresh, en);
        check(made["lists"]["teacher_assigned"]["values"].size() == 1 &&
            c(made["lists"]["teacher_assigned"]["values"])[size_t(0)].as_string() == "-1" &&
            !made["actions"]["pause"].as_bool(true) && !made["actions"]["export"].as_bool(true) &&
            !made["actions"]["dissolve"].as_bool(true),
            "the entry of a new schema shows no session, the draw alone among the teachers and no action on a session");
        // The service away.
        const json away = state_json(json(), view_choices(), en);
        bool held = true;
        for (const auto& kv : away["actions"].items())
            held = held && !kv.second.as_bool(false);
        check(!away["service"].as_bool(true) && away["hero"]["tone"].as_string() == "critical" &&
            away["gauges"].size() == 0 && away["events"].size() == 0 && away["values"].size() == 0 && held &&
            away["pool"]["empty"].as_string() == text("hero_no_service", en),
            "a service that does not answer is said so, with no reading, no value and no action");
    }

    // The tone of the fact of a card that the label names, "?" for none.
    std::string tone_of(const json& card, const std::string& label)
    {
        for (const json& f : card["facts"].elements())
            if (f["label"].as_string() == label)
                return f["tone"].as_string();
        return "?";
    }

    /*
        The collection of the documents in the background (0.11.0): its state on the card of the corpus and on the card
        of the subscription, the documents a pass under way kept so far, those a whole pass set aside by their reasons,
        a session that reads no document of the computer, its two buttons in one place, the members of a session
        against those an iteration waits for, and the folder of the tokenizer of a new session of a Cygnus.
    */
    void collection_of_the_documents()
    {
        const language en = language::english;
        const std::string collecting = text("fact_inventory", en);
        const std::string documents = text("fact_documents", en);
        const auto shown = [&](const json& status) { return state_json(status, view_choices(), en); };
        json s = sample_status();
        s["collection"]["next_in"] = 541;
        json st = shown(s);
        check(fact_of(st["cards"]["card_corpus"], collecting) == say("collection_state_waiting", en, {{"{m}", "10"}}) &&
            fact_of(st["cards"]["card_subscription"], collecting) == say("collection_state_waiting", en,
            {{"{m}", "10"}}), "the collection waits for its next pass, in minutes rounded up, on both cards");
        s["collection"]["state"] = "running";
        s["collection"]["listed"] = 0;
        st = shown(s);
        check(fact_of(st["cards"]["card_corpus"], collecting) == text("collection_state_listing", en) &&
            tone_of(st["cards"]["card_corpus"], collecting) == "info" &&
            fact_of(st["cards"]["card_corpus"], documents) == text("documents_not_counted", en),
            "a pass that lists its files says so, the documents not counted yet");
        s["collection"]["listed"] = 120;
        s["collection"]["examined"] = 40;
        s["collection"]["used"] = 12;
        st = shown(s);
        check(fact_of(st["cards"]["card_corpus"], collecting) == say("collection_state_running", en,
            {{"{e}", "40"}, {"{n}", "120"}}) && fact_of(st["cards"]["card_corpus"], documents) == "12" &&
            fact_of(st["cards"]["card_subscription"], documents) == "12" &&
            st["actions"]["collection_stop"].as_bool(false) && !st["actions"]["collection_start"].as_bool(true),
            "a pass under way says how far it went, and the documents it kept so far count at once");
        s["collection"]["state"] = "paused";
        s["collection"]["holds"] = json::parse_or_null(R"(["cpu_heat", "disk_reserve"])");
        st = shown(s);
        check(fact_of(st["cards"]["card_corpus"], collecting) == say("collection_state_paused", en,
            {{"{r}", text("pause_cpu_heat", en) + ", " + text("pause_disk_reserve", en)}}) &&
            tone_of(st["cards"]["card_corpus"], collecting) == "caution" &&
            fact_of(st["cards"]["card_corpus"], documents) == "12",
            "a pause of the collection names its reasons, the documents its pass kept counting still");
        // The component turned off pauses the collection, and so does a worker the service cannot confine.
        s["collection"]["holds"] = json::parse_or_null(R"(["disabled"])");
        s["switched_on"] = false;
        st = shown(s);
        const bool off = fact_of(st["cards"]["card_corpus"], collecting) == say("collection_state_paused", en,
            {{"{r}", text("pause_disabled", en)}});
        s["switched_on"] = true;
        s["confined"] = false;
        st = shown(s);
        const bool unconfined = fact_of(st["cards"]["card_corpus"], collecting) == say("collection_state_paused", en,
            {{"{r}", text("hero_unconfined", en)}});
        s["workspace_problem"] = "the volume of the workspace is missing";
        st = shown(s);
        const bool closed = fact_of(st["cards"]["card_corpus"], collecting) == say("collection_state_paused", en,
            {{"{r}", text("hero_workspace_closed", en)}});
        // An update cut short, which the service tells with the problem of the workspace, names the update.
        s["update_interrupted"] = "0.11.1";
        s["workspace_problem"] = "the update to version 0.11.1 was cut before its end";
        st = shown(s);
        check(off && unconfined && closed && fact_of(st["cards"]["card_corpus"], collecting) ==
            say("collection_state_paused", en, {{"{r}", text("hero_update_cut", en)}}),
            "the component turned off, or held off for a worker the service cannot confine, a workspace that did not "
            "open or an update cut short, pauses the collection under that name");
        s.erase("update_interrupted");
        s.erase("workspace_problem");
        s["switched_on"] = true;
        s["confined"] = true;
        s["collection"]["state"] = "waiting";
        s["collection"]["holds"] = json::array();
        s["collection"]["no_user"] = true;
        st = shown(s);
        const bool waits = fact_of(st["cards"]["card_corpus"], collecting) == text("collection_state_no_user", en);
        // A pass taken again after a failure waits for that user as well, tried only then.
        s["collection"]["state"] = "failed";
        s["collection"]["error"] = "no console session with a profile";
        st = shown(s);
        check(waits && fact_of(st["cards"]["card_corpus"], collecting) == text("collection_state_no_user", en) &&
            fact_of(st["cards"]["card_subscription"], collecting) == text("collection_state_no_user", en),
            "a pass due waits for a user at the console, after a failure as well, which the collection says");
        s["collection"].erase("no_user");
        st = shown(s);
        check(fact_of(st["cards"]["card_corpus"], collecting) == say("collection_state_failed", en,
            {{"{e}", "no console session with a profile"}}) &&
            tone_of(st["cards"]["card_corpus"], collecting) == "critical", "a failure says its words");
        s["collection"]["state"] = "stopped";
        s["collection"]["on"] = false;
        st = shown(s);
        check(fact_of(st["cards"]["card_corpus"], collecting) == text("collection_state_stopped", en) &&
            st["actions"]["collection_start"].as_bool(false) && !st["actions"]["collection_stop"].as_bool(true),
            "a collection its administrator stopped offers its start alone");
        // The documents a whole pass set aside, the files that are no documents left out, three reasons named.
        s = sample_status();
        s["collection"]["reasons"] = json::parse_or_null(R"({"type": 500, "hidden": 3, "language": 8, "length": 4,
            "duplicate": 1, "pseudonymization": 2})");
        st = shown(s);
        check(fact_of(st["cards"]["card_corpus"], text("fact_set_aside", en)) == "15 (" + text("aside_language", en) +
            " 8, " + text("aside_length", en) + " 4, " + text("aside_pseudonymization", en) + " 2)",
            "the documents a pass set aside are counted by their reasons, the files that are no documents left out");
        // A session that reads no document of this computer, and one on the data of its master, set aside none.
        s = sample_status();
        s["roles"]["student"]["local_documents"] = false;
        s["collection"]["reasons"] = json::parse_or_null(R"({"language": 8})");
        st = shown(s);
        check(fact_of(st["cards"]["card_corpus"], documents) == text("documents_none_read", en) &&
            fact_of(st["cards"]["card_corpus"], collecting) == text("collection_state_none_needed", en) &&
            fact_of(st["cards"]["card_corpus"], text("fact_set_aside", en)) == "?",
            "a session that reads no document of this computer says so, its collection without object");
        s = sample_status();
        s["roles"]["student"]["master_data"] = true;
        s["roles"]["student"]["corpus_documents"] = 2;
        s["collection"]["used"] = 40;
        s["collection"]["reasons"] = json::parse_or_null(R"({"language": 8})");
        st = shown(s);
        check(fact_of(st["cards"]["card_corpus"], collecting) == text("collection_state_none_needed", en) &&
            fact_of(st["cards"]["card_corpus"], documents) == "2" &&
            fact_of(st["cards"]["card_corpus"], text("fact_set_aside", en)) == "?",
            "a session on the data of its master counts its share, its collection without object");
        s = sample_status();
        s["roles"].erase("student");
        s["collection"]["state"] = "idle";
        st = shown(s);
        check(fact_of(st["cards"]["card_corpus"], collecting) == text("collection_state_idle", en) &&
            st["cards"]["card_corpus"]["note"].as_string() == text("corpus_none", en) &&
            st["actions"]["collection_stop"].as_bool(false),
            "without a subscription, the collection waits for one, on and stoppable");
        // Roles the service keeps off take no pass until they run, which the card of the corpus says (0.11.0).
        json kept_off = sample_status();
        kept_off.erase("roles");
        kept_off["workspace_problem"] = "the identifier of the workspace cannot be read now";
        kept_off["collection"]["state"] = "idle";
        st = shown(kept_off);
        check(fact_of(st["cards"]["card_corpus"], collecting) == text("roles_stopped_note", en) &&
            tone_of(st["cards"]["card_corpus"], collecting) == "caution" &&
            st["cards"]["card_corpus"]["note"].as_string() == text("roles_stopped_note", en),
            "roles the service keeps off say so on the card of the corpus, rather than a subscription awaited");
        // The two actions of the collection share one place, on the page of the documents alone.
        bool paired = false, documents_page = true;
        for (const auto& pair : action_pairs())
            paired = paired || (pair.first == "collection_start" && pair.second == "collection_stop");
        for (const action_spec& a : actions())
        {
            const std::string label = a.label;
            if (label == "collection_start" || label == "collection_stop" || label == "inventory")
                documents_page = documents_page && label != "inventory" && a.where == page::documents &&
                    std::string(a.card) == "card_corpus";
        }
        std::string why;
        json run = json::object(), halt = json::object();
        run["type"] = "collection";
        run["run"] = true;
        halt["type"] = "collection";
        halt["run"] = false;
        check(paired && documents_page && staged_values_fit("collection_start", run, std::string(), why) &&
            !staged_values_fit("collection_start", halt, std::string(), why) &&
            staged_values_fit("collection_stop", halt, std::string(), why) &&
            !staged_values_fit("collection_stop", run, std::string(), why),
            "the collection starts and stops from one place of the page of the documents, each action with its value");
        // The members of a session against those an iteration waits for.
        s = sample_status();
        s["roles"]["master"]["members"] = 1;
        s["roles"]["master"]["min_students"] = 2;
        st = shown(s);
        const json& current = st["cards"]["card_current_session"];
        const bool short_of = fact_of(current, text("fact_students", en)) == say("students_of_least", en,
            {{"{n}", "1"}, {"{m}", "2"}}) && tone_of(current, text("fact_students", en)) == "caution" &&
            current["note"].as_string() == say("session_least_note", en, {{"{m}", "2"}});
        s["roles"]["master"]["members"] = 0;
        s["roles"]["master"]["min_students"] = 1;
        st = shown(s);
        const bool one = st["cards"]["card_current_session"]["note"].as_string() == text("session_least_note_one", en);
        s["roles"]["master"]["members"] = 2;
        s["roles"]["master"]["min_students"] = 2;
        st = shown(s);
        check(short_of && one && fact_of(st["cards"]["card_current_session"], text("fact_students", en)) ==
            say("students_of_least", en, {{"{n}", "2"}, {"{m}", "2"}}) &&
            !st["cards"]["card_current_session"].contains("note"),
            "the members of a session go beside those an iteration waits for, a session short of them saying so");
    }

    // The folder the tokenizer of a new session of a Cygnus learns on (0.11.0).
    void folder_of_the_tokenizer()
    {
        const language en = language::english;
        json status = json::object();
        form f = master_form();
        f.fields["objective"] = "foundation";
        f.fields["students_write"] = "no";
        f.fields["start_from"] = "";
        f.fields["tokenizer_folder"] = " C:\\Corpus ";
        action_requests r = requests_of("create", f, status);
        check(r.refusal.empty() && first(r)["master"]["tokenizer_folder"].as_string() == "C:\\Corpus" &&
            !first(r)["master"].contains("data_folder") &&
            confirmation_sentence("create", r.requests, status, en) == say("short_create_tokenizer", en,
            {{"{p}", "C:\\Corpus"}}) + " " + text("short_continue", en),
            "a foundation of a Cygnus goes with the folder of its tokenizer, which its confirmation names");
        f.fields["data_folder"] = "D:\\Data";
        r = requests_of("create", f, status);
        check(confirmation_sentence("create", r.requests, status, en) == say("short_create_data", en,
            {{"{p}", "D:\\Data"}}) + " " + say("short_create_tokenizer", en, {{"{p}", "C:\\Corpus"}}) + " " +
            text("short_continue", en), "the confirmation names the folder of the data its students receive");
        f.fields["data_folder"] = "";
        f.fields["architecture"] = "cygnus-test";
        r = requests_of("create", f, status);
        const bool bytes = r.refusal == "tokenizer_folder_unused" && r.row == "tokenizer_folder";
        f.fields["architecture"] = "cygnus-s";
        f.fields["start_from"] = "C:\\x.bin";
        r = requests_of("create", f, status);
        const bool taken_up = r.refusal == "tokenizer_folder_unused";
        f.fields["start_from"] = "";
        f.schema = "s1";
        json pooled = json::parse_or_null(R"({"roles": {"schemas": [{"session": "s1"}]}})");
        r = requests_of("new_version", f, pooled);
        check(bytes && taken_up && r.refusal.empty() && !first(r)["master"].contains("tokenizer_folder"),
            "Cygnus-Test and an export taken up train no tokenizer, and a version keeps that of its schema");
        f.schema.clear();
        f.fields["objective"] = "adapters";
        f.fields["base_model"] = "model-x";
        r = requests_of("create", f, status);
        check(r.refusal == "tokenizer_folder_unused" && r.row == "tokenizer_folder",
            "a session of adapters trains no tokenizer either");
        /*
            A session whose students write their texts: the folder of the data of its master serves only to train its
            tokenizer, which its confirmation says, a version reading it for nothing; with the folder of the tokenizer
            as well, the window refuses the session.
        */
        form w = master_form();
        w.fields["start_from"] = "";
        w.fields["data_folder"] = "D:\\Data";
        r = requests_of("create", w, status);
        const bool trains = r.refusal.empty() && confirmation_sentence("create", r.requests, status, en) ==
            say("short_create_tokenizer", en, {{"{p}", "D:\\Data"}}) + " " + text("short_continue", en);
        w.schema = "s1";
        r = requests_of("new_version", w, pooled);
        const bool unread = r.refusal.empty() && sensitive_sentence("new_version", r.requests, pooled, en).empty();
        w.schema.clear();
        // Adapters, an export taken up and Cygnus-Test train no tokenizer: nothing reads the folder of the data.
        form none = w;
        none.fields["objective"] = "adapters";
        none.fields["base_model"] = "model-x";
        // Built, and read by nothing: a form the window refused would say nothing either.
        const auto unsaid = [&](const form& g) {
            const action_requests q = requests_of("create", g, status);
            return q.refusal.empty() && q.requests.size() == 1 &&
                sensitive_sentence("create", q.requests, status, en).empty();
        };
        bool unread_elsewhere = unsaid(none);
        none = w;
        none.fields["start_from"] = "C:\\x.bin";
        unread_elsewhere = unread_elsewhere && unsaid(none);
        none = w;
        none.fields["architecture"] = "cygnus-test";
        unread_elsewhere = unread_elsewhere && unsaid(none);
        // A version whose students do not write brings the data of the folder to them.
        form given = master_form();
        given.fields["students_write"] = "no";
        given.fields["start_from"] = "";
        given.fields["data_folder"] = "D:\\Data";
        given.schema = "s1";
        r = requests_of("new_version", given, pooled);
        const bool brought = r.refusal.empty() && sensitive_sentence("new_version", r.requests, pooled, en) ==
            say("short_create_data", en, {{"{p}", "D:\\Data"}}) + " " + text("short_continue", en);
        w.fields["tokenizer_folder"] = "C:\\Corpus";
        r = requests_of("create", w, status);
        check(trains && unread && unread_elsewhere && brought && r.refusal == "tokenizer_folder_with_data" &&
            r.row == "tokenizer_folder",
            "the data of the master of a session whose students write serve only to train its tokenizer, never beside "
            "the folder of the tokenizer, and a session that trains none reads them for nothing");
    }

    void rules_of_the_activity()
    {
        const json current = json::parse_or_null(R"({"enabled": true, "idle_minutes": 5, "memory_floor": 0.2,
            "gpu_pause_margin": 5, "gpu_resume_margin": 15,
            "schedule": [{"weekdays": 31, "begin": 480, "end": 1080}]})");
        std::string row = "?";
        json r = resources_of({{"wait_idle", "no"}, {"idle_minutes", "12"}, {"memory_floor", "35"},
            {"upload_bytes_per_second", "1 500,5"}, {"cpu_cap_percent", "70"}}, current, row);
        check(row.empty() && !r["wait_idle"].as_bool(true) && r["idle_minutes"].as_double() == 12 &&
            std::fabs(r["memory_floor"].as_double() - 0.35) < 1e-12 &&
            std::fabs(r["upload_bytes_per_second"].as_double() - 1500500) < 1e-6 &&
            r["cpu_cap_percent"].is_integer() && r["cpu_cap_percent"].as_int() == 70 && r["enabled"].as_bool(false) &&
            r["schedule"].size() == 1, "the rows go into the settings in their units, a comma read as a point and "
            "spaces left out, the other settings kept");
        const std::vector<std::pair<std::string, std::string>> refused = {{"idle_minutes", "-1"},
            {"memory_floor", "95"}, {"cpu_cap_percent", "70.5"}, {"wait_idle", "perhaps"}, {"rest_minutes", "x"},
            {"upload_bytes_per_second", "5"}};
        for (const auto& bad : refused)
        {
            r = resources_of({{bad.first, bad.second}}, current, row);
            check(r.is_null() && row == bad.first, "the rule " + bad.first + " at " + bad.second + " is refused");
        }
        r = resources_of({{"gpu_pause_margin", "20"}}, current, row);
        check(r.is_null() && row == "gpu_resume_margin",
            "a margin of resumption of the card that does not exceed its margin of pause is refused");
        r = resources_of({{"memory_floor", "90"}}, current, row);
        check(row.empty() && std::fabs(r["memory_floor"].as_double() - 0.9) < 1e-12, "a rule at its bound is taken");
        // A rule between two whole numbers of its row shows as a whole number in digits, in every language, and a row
        // that still shows it keeps the rule exactly.
        json status = json::parse_or_null(R"({"compute": false, "resources": {"memory_floor": 0.255,
            "upload_bytes_per_second": 1234567, "idle_minutes": 7}})");
        const json fr = state_json(status, view_choices(), language::french)["values"];
        r = resources_of({{"memory_floor", fr["memory_floor"].as_string()},
            {"upload_bytes_per_second", fr["upload_bytes_per_second"].as_string()},
            {"idle_minutes", fr["idle_minutes"].as_string()}}, status["resources"], row);
        check(fr["memory_floor"].as_string() == "26" && fr["upload_bytes_per_second"].as_string() == "1235" &&
            fr["idle_minutes"].as_string() == "7" && row.empty() &&
            std::fabs(r["memory_floor"].as_double() - 0.255) < 1e-12 &&
            std::fabs(r["upload_bytes_per_second"].as_double() - 1234567) < 1e-6,
            "a rule shows as a whole number of its row in French too, and a row left as shown keeps it exactly");
    }

    /*
        The engine of the worker (D16): the menu Accelerator of the icon reads the choice of the settings, the engine in
        use or the one of the next start, and why the engine for AVX2 cannot run, each value within its choices; the
        workspace card names the engine and the hardware the defaults came from; the action that restores those
        defaults sends the four rules drawn from the computer over the settings of the service.
    */
    void engines_and_defaults()
    {
        const long long now = 1800000000;
        const language en = language::english, fr = language::french;
        json s = service(true, true);
        icon_view v = view_of_icon(s, json(), now, false);
        check(v.accelerator.empty() && v.engine.empty() && v.engine_problems.empty(),
            "a service that gives no engines leaves the menu Accelerator without a choice");
        s["accelerator"] = json::parse_or_null(R"({"setting": "auto", "engine": "cpu-avx2", "next": "cpu-avx2",
            "engines": [{"variant": "cpu-avx2", "usable": true}, {"variant": "cpu", "usable": true}]})");
        v = view_of_icon(s, json(), now, false);
        check(v.accelerator == "auto" && v.engine == "cpu-avx2" && v.engine_running && v.engine_problems.empty(),
            "the automatic choice and the engine in use");
        s["accelerator"]["engine"] = json();
        s["accelerator"]["next"] = "cpu";
        s["accelerator"]["setting"] = "cpu-avx2";
        s["accelerator"]["engines"] = json::parse_or_null(R"([{"variant": "cpu-avx2", "usable": false,
            "reason": "processor"}, {"variant": "cpu", "usable": true}])");
        v = view_of_icon(s, json(), now, false);
        const auto problem = [](const icon_view& w, const std::string& variant) {
            const auto p = w.engine_problems.find(variant);
            return p == w.engine_problems.end() ? std::string() : p->second;
        };
        check(v.accelerator == "cpu-avx2" && v.engine == "cpu" && !v.engine_running &&
            problem(v, "cpu-avx2") == "processor" && problem(v, "cpu").empty(),
            "an engine for AVX2 asked on a processor without AVX2: the engine of the next start and the reason");
        s["accelerator"]["engines"] = json::parse_or_null(R"([{"variant": "cpu-avx2", "usable": false,
            "reason": "processor", "set_aside": true}])");
        s["engine_retry"] = json::parse_or_null(R"({"cpu-avx2": 412})");
        v = view_of_icon(s, json(), now, false);
        check(problem(v, "cpu-avx2") == "retry" && v.retry_minutes.count("cpu-avx2") &&
            v.retry_minutes.at("cpu-avx2") == 7, "an engine set aside for a while is tried again, whatever the reason, "
            "within the minutes left, rounded up");
        s["accelerator"]["engines"] = json::parse_or_null(R"([{"variant": "cpu-avx2", "usable": false,
            "reason": "load", "set_aside": true}])");
        s["engine_retry"] = json::parse_or_null(R"({"cpu-avx2": 0})");
        v = view_of_icon(s, json(), now, false);
        check(problem(v, "cpu-avx2") == "retry" && v.retry_minutes.at("cpu-avx2") == 1,
            "an engine tried again at once is said within a minute");
        s["accelerator"]["engines"] = json::parse_or_null(R"([{"variant": "cpu-avx2", "usable": false,
            "reason": "arguments", "set_aside": true}])");
        s.erase("engine_retry");
        check(problem(view_of_icon(s, json(), now, false), "cpu-avx2") == "failed",
            "any other reason is a set-aside until a restart or a change");
        s["accelerator"]["engines"] = json::parse_or_null(R"([{"variant": "cpu-avx2", "usable": false,
            "reason": "missing"}])");
        check(problem(view_of_icon(s, json(), now, false), "cpu-avx2") == "missing",
            "an engine missing from the installation");

        // The engines of the devices (D17): one the computer lacks, one the worker could not use.
        s["accelerator"] = json::parse_or_null(R"({"setting": "cuda", "engine": "cuda", "engines": [
            {"variant": "cuda", "usable": true}, {"variant": "openvino", "usable": false, "reason": "device"},
            {"variant": "cpu-avx2", "usable": true}, {"variant": "cpu", "usable": true}]})");
        v = view_of_icon(s, json(), now, false);
        check(v.accelerator == "cuda" && v.engine == "cuda" && v.engine_running && problem(v, "openvino") == "device" &&
            v.engine_problems.size() == 1, "the engine of a graphics processor of NVIDIA in use, the computer "
            "without the hardware of OpenVINO");
        s["accelerator"]["setting"] = "openvino";
        s["accelerator"]["engine"] = json();
        s["accelerator"]["next"] = "cpu-avx2";
        s["accelerator"]["engines"] = json::parse_or_null(R"([{"variant": "openvino", "usable": false,
            "reason": "runtime", "set_aside": true}, {"variant": "cuda", "usable": false, "reason": "device",
            "set_aside": true}])");
        v = view_of_icon(s, json(), now, false);
        check(v.accelerator == "openvino" && v.engine == "cpu-avx2" && problem(v, "openvino") == "failed" &&
            problem(v, "cuda") == "failed", "a device the worker could not use, or whose runtime did not start, is a "
            "failure that waits for a restart or a change, not a computer without the device");
        check(std::string(engine_text("cuda")) == "accel_cuda" && std::string(engine_text("openvino")) ==
            "accel_openvino" && std::string(engine_text("cpu-avx2")) == "accel_cpu_avx2", "the names of the engines");
        s["accelerator"]["setting"] = "gpu";
        s["accelerator"]["next"] = "rocm";
        v = view_of_icon(s, json(), now, false);
        check(v.accelerator.empty() && v.engine.empty(), "a choice or an engine out of their lists is ignored");

        s["accelerator"] = json::parse_or_null(R"({"setting": "cpu", "engine": "cpu", "engines": []})");
        s["computer"] = json::parse_or_null(R"({"logical_processors": 8, "memory_gib": 15.6, "battery": true,
            "card_memory_gib": 7.8, "volume_gib": 930})");
        json st = state_json(s, view_choices(), fr);
        bool engine_said = false, hardware_said = false;
        for (const json& f : st["cards"]["card_workspace"]["facts"].elements())
        {
            engine_said = engine_said || (f["label"].as_string() == text("fact_engine", fr) && f["value"].as_string() ==
                say("engine_chosen", fr, {{"{e}", text("accel_cpu", fr)}}));
            hardware_said = hardware_said || (f["label"].as_string() == text("fact_hardware", fr) &&
                f["value"].as_string() == say("computer_words", fr, {{"{p}", "8"}, {"{m}", "15,6 Gio"}}) +
                say("computer_card", fr, {{"{g}", "7,8 Gio"}}) + text("computer_battery", fr));
        }
        check(engine_said && hardware_said, "the workspace card names the engine chosen and the hardware of the "
            "computer");
        st = state_json(s, view_choices(), en);
        bool summary_hardware = false;
        for (const json& f : st["cards"]["card_workspace_summary"]["facts"].elements())
            summary_hardware = summary_hardware || f["label"].as_string() == text("fact_hardware", en);
        check(!summary_hardware, "the summary of the workspace leaves the hardware out");
        // The memory of the card its extended memory manages, beside the engine cuda (0.15.0).
        s["accelerator"] = json::parse_or_null(R"({"setting": "auto", "engine": "cuda", "engines": [],
            "extended_memory": 10737418240})");
        st = state_json(s, view_choices(), fr);
        bool extended_said = false;
        for (const json& f : st["cards"]["card_workspace"]["facts"].elements())
            extended_said = extended_said || (f["label"].as_string() == text("fact_extended_memory", fr) &&
                f["value"].as_string() == say("extended_memory_words", fr, {{"{g}", "10,0 Gio"}}));
        s["accelerator"].erase("extended_memory");
        st = state_json(s, view_choices(), fr);
        bool extended_absent = true;
        for (const json& f : st["cards"]["card_workspace"]["facts"].elements())
            extended_absent = extended_absent && f["label"].as_string() != text("fact_extended_memory", fr);
        check(extended_said && extended_absent, "the workspace card tells the memory of the card that the extended "
            "memory of the engine manages, and nothing without it");

        // The engine for every processor in place of the engine for AVX2 chosen, which cannot run here.
        s["accelerator"] = json::parse_or_null(R"({"setting": "cpu-avx2", "engine": "cpu", "engines": []})");
        st = state_json(s, view_choices(), en);
        bool fallback_said = false;
        for (const json& f : st["cards"]["card_workspace"]["facts"].elements())
            fallback_said = fallback_said || f["value"].as_string() == say("engine_fallback", en,
                {{"{e}", text("accel_cpu", en)}});
        check(fallback_said, "an engine that replaces the one chosen is not named as chosen");

        // How the storage of the roles stands (0.10.0): what the workspace holds, a mark once it nears its bounds.
        bool storage_unsaid = true;
        for (const json& f : st["cards"]["card_workspace"]["facts"].elements())
            storage_unsaid = storage_unsaid && f["label"].as_string() != text("fact_storage", en);
        s["storage"] = json::parse_or_null(R"({"state": "low", "used": 3221225472})");
        st = state_json(s, view_choices(), en);
        bool storage_said = false;
        for (const json& f : st["cards"]["card_workspace"]["facts"].elements())
            storage_said = storage_said || (f["label"].as_string() == text("fact_storage", en) &&
                f["value"].as_string() == say("storage_words_low", en, {{"{u}", "3.0 " + text("unit_gib", en)}}) &&
                f["tone"].as_string() == "caution");
        s["storage"] = json::parse_or_null(R"({"state": "unknown", "used": 1})");
        st = state_json(s, view_choices(), en);
        for (const json& f : st["cards"]["card_workspace"]["facts"].elements())
            storage_unsaid = storage_unsaid && f["label"].as_string() != text("fact_storage", en);
        s.erase("storage");
        check(storage_unsaid && storage_said, "the workspace card says what the workspace holds and when it nears its "
            "bounds, a state out of its list unsaid");

        // The values "Restore the default values" puts back (0.9.0): those the service gives, in the units of the rows.
        st = state_json(s, view_choices(), en);
        check(!st["defaults"].contains("cpu_cap_percent") && !st["defaults"].contains("max_file_mb") &&
            st["defaults"]["relay_url"].as_string() == "https://cydral-technology.eu/api/training/v1/",
            "no defaults from the service, the address of the relay alone to restore");
        s["resource_defaults"] = json::parse_or_null(R"({"cpu_cap_percent": 50, "memory_floor": 0.3,
            "cpu_max_celsius": 85, "gpu_cap_percent": 50, "idle_minutes": 5, "wait_idle": true, "schedule": []})");
        s["policy_defaults"] = json::parse_or_null(R"({"families": ["word", "pdf"], "max_file_mb": 25,
            "pseudonymize": false, "import_pseudonymize": false, "local_documents": true, "noise_floor": 0,
            "max_epsilon": 0, "teacher_generation": true, "refused_licenses": [], "teacher_documents": true,
            "daily_transfer_mb": 0})");
        st = state_json(s, view_choices(), en);
        const json& d = st["defaults"];
        check(d["cpu_cap_percent"].as_string() == "50" && d["memory_floor"].as_string() == "30" &&
            d["cpu_max_celsius"].as_string() == "85" && d["idle_minutes"].as_string() == "5" &&
            d["wait_idle"].as_string() == "yes" && d["max_file_mb"].as_string() == "25" &&
            d["families"].as_string() == "word;pdf" && d["pseudonymize"].as_string() == "no" &&
            d["protection"].as_string() == "0" && d["daily_transfer_mb"].as_string() == "0",
            "the rules drawn from this computer and the policy of a new installation are the defaults, in the units of "
            "the rows");
    }

    // The computers waiting in several schemas, and those that the master accepted alone.
    void waiting_in_the_pool()
    {
        const language en = language::english;
        json status = json::parse_or_null(R"({"compute": false, "roles": {"role": {"master": true},
            "master": {"members": 1, "pool": [{"identity": "i1", "key": "k1", "in_cohort": true}]},
            "schemas": [{"schema": "main", "version": 1, "default": true, "pending": [{"key": "k7", "identity": "a7"}],
            "pool": [{"identity": "i1", "key": "k1"}, {"identity": "i3", "key": "k3", "joining": true}]},
            {"schema": "legal", "version": 2, "pending": [{"key": "k8", "identity": "a8"},
            {"key": "k9", "identity": "a9"}]}]}})");
        json st = state_json(status, view_choices(), en);
        check(st["waiting"]["lines"].size() == 4 && st["graph"]["waiting"].as_int(0) == 4 &&
            st["graph"]["at_work"].as_int(0) == 1 && st["graph"]["work_label"].as_string() == text("pool_at_work_one",
            en) && st["waiting"]["note"].as_string() == text("waiting_note", en),
            "the drawing counts the computers waiting in every schema, as the card under it lists them");
        check(st["graph"]["footer"].as_string() == say("graph_footer", en, {{"{m}", "1"}, {"{q}", "0"}, {"{r}", "0"}}),
            "the members of the session the drawing names leave the computers waiting out");
        status["roles"]["schemas"] = json::parse_or_null(R"([{"schema": "main", "version": 1, "default": true,
            "pending": [], "pool": [{"identity": "i3", "key": "k3", "joining": true}]}])");
        st = state_json(status, view_choices(), en);
        check(st["waiting"]["lines"].size() == 1 && !st["waiting"].contains("note") &&
            st["graph"]["waiting"].as_int(0) == 1 && st["graph"]["waiting_label"].as_string() ==
            text("pool_waiting_one", en),
            "a computer the master accepted waits for the iteration: no decision is asked");
        // The singular forms of the grant and of the contribution of a member.
        check(say("grant_words_one", en, {{"{n}", "a"}, {"{s}", "1"}, {"{d}", "d"}}).find("1 session,") !=
            std::string::npos && say("pool_contribution_one", en, {{"{s}", "50"}, {"{n}", "1"}}) ==
            "50 % over 1 iteration", "one session and one iteration are said in the singular");
    }

    void sentences_of_the_window()
    {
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
        check(end_words("session_closed", language::english) == text("end_session_closed", language::english),
            "a session the relay closed is said so");
        check(end_words("abandoned", language::french) == text("end_abandoned", language::french) &&
              end_words("abandoned", language::french) != "abandoned",
            "a subscription that its computer gave up, unable to train its model, is said so");
    }

    // The pairs of buttons (0.10.0): two actions of one card, which no state allows together.
    void pairs_of_buttons()
    {
        const language en = language::english;
        std::map<std::string, std::string> card_of;
        for (const action_spec& a : actions())
            card_of[a.label] = a.card;
        bool together = !action_pairs().empty();
        for (const auto& p : action_pairs())
            together = together && card_of.count(p.first) && card_of.count(p.second) &&
                !card_of[p.first].empty() && card_of[p.first] == card_of[p.second];
        check(together, "the two actions of a pair are buttons of one card");
        check(layout_json(en)["pairs"].size() == action_pairs().size(), "the layout gives the pairs to the page");
        // The service on and off, a master whose session runs, is paused or ended, the schema of its pool or the
        // entry of a new one chosen, a generation under way, a student, and a computer that follows a master.
        std::vector<std::pair<json, std::string>> states;
        json base = json::object();
        base["compute"] = false;
        base["switched_on"] = false;
        states.emplace_back(base, std::string());
        json on = base;
        on["switched_on"] = true;
        json master = on;
        master["roles"] = pool_roles();
        master["roles"]["master"]["created"] = true;
        states.emplace_back(master, std::string());
        states.emplace_back(master, std::string(new_schema));
        json paused = master;
        paused["roles"]["master"]["paused"] = true;
        states.emplace_back(paused, std::string());
        json ended = master;
        ended["roles"]["master"]["ended"] = true;
        states.emplace_back(ended, std::string());
        json generating = on;
        generating["distillation"]["step"] = "generating";
        states.emplace_back(generating, std::string());
        json student = on;
        student["roles"]["student"]["session"] = "s9";
        student["roles"]["role"]["fingerprint"] = std::string(64, 'a');
        states.emplace_back(student, std::string());
        json follower = student;
        follower["roles"].erase("student");
        states.emplace_back(follower, std::string());
        bool apart = true, shown = true;
        for (const auto& st : states)
        {
            view_choices choice;
            choice.schema = st.second;
            const json a = state_json(st.first, choice, en)["actions"];
            for (const auto& p : action_pairs())
            {
                apart = apart && !(a[p.first].as_bool(true) && a[p.second].as_bool(true));
                shown = shown && a[p.first].is_bool() && a[p.second].is_bool();
            }
        }
        const json running = state_json(master, view_choices(), en)["actions"];
        check(apart && shown && running["pause"].as_bool(false) && running["new_version"].as_bool(false) &&
              !running["create"].as_bool(true), "no state allows the two actions of a pair together, and the state "
            "says of each whether it applies");
    }

    // The page Journal (0.10.0): a page of events from the journal of the service, and its purge.
    void journal_of_the_window()
    {
        json reply = json::object();
        json events = json::array();
        json e = json::object();
        e["id"] = 41;
        e["time"] = "2026-12-09T10:00:00Z";
        e["text"] = "master: session 0123456789abcdef created";
        events.push_back(e);
        e["id"] = 40;
        e["text"] = "the list of events was emptied by PC\\admin";
        events.push_back(e);
        reply["events"] = events;
        reply["more"] = true;
        reply["total"] = 120;
        const json page = journal_page(reply);
        check(page["ok"].as_bool(false) && page["events"].size() == 2 && page["events"][0]["id"].as_int() == 41 &&
              page["events"][0]["role"].as_string() == "master" &&
              page["events"][0]["text"].as_string() == "session 0123456789abcdef created" &&
              page["events"][1]["role"].as_string() == "service" && page["more"].as_bool(false) &&
              page["total"].as_int() == 120, "a page of the journal gives each event its role, its words and its "
            "number, and tells what remains");
        json refused = json::object();
        refused["error"] = "the list of events is read by an administrator";
        refused["administrator"] = true;
        const json closed = journal_page(refused);
        check(!closed["ok"].as_bool(true) && closed["administrator"].as_bool(false) &&
              !journal_page(json())["ok"].as_bool(true), "a journal refused or a service silent gives no page");
        const action_spec* purge = nullptr;
        for (const action_spec& a : actions())
            if (std::string(a.label) == "purge_journal")
                purge = &a;
        check(purge && purge->reach == action_reach::local && *purge->confirm,
            "the purge of the journal is a change of the first tier that the page confirms");
        const action_requests r = requests_of("purge_journal", form(), json::object());
        check(r.requests.size() == 1 && r.requests[0]["type"].as_string() == "journal_purge",
            "the purge of the journal sends its request alone");
    }
}

namespace
{
    // The actions an administrator confirms, as the service stages them (core/staged.h, D20).
    void staged_requests()
    {
        std::set<std::string> labels;
        bool staged = true;
        for (const action_spec& a : actions())
        {
            labels.insert(a.label);
            /*
                An action of the first tier waits for that consent too, from an account that is no administrator or
                for a value that gives more (0.14.0): the service stages it like the others.
            */
            if (a.reach == action_reach::administrator || a.reach == action_reach::local)
                staged = staged && staged_actions().count(a.label) == 1;
        }
        bool listed = staged_actions().count("save_folders") == 1;
        for (const auto& kv : staged_actions())
            listed = listed && labels.count(kv.first) == 1;
        check(staged && listed, "every action of an administrator, of the first tier included, is one the service "
            "stages, the folders of an account among them, and the service stages no action the window lacks");
        // Every request the window builds for such an action, from the forms and the states of these tests.
        json pool = json::object();
        pool["compute"] = false;
        pool["roles"] = pool_roles();
        const std::vector<json> statuses = {json::object(), sample_status(), pool};
        std::vector<form> forms = {form(), policy_form(), master_form()};
        for (const pool_entry& e : pool_of(pool_roles()))
        {
            form f;
            f.chosen = e;
            forms.push_back(f);
            f.schema = "s2";
            f.teacher_rank = -1;
            forms.push_back(f);
        }
        std::set<std::string> built;
        bool fits = true;
        for (const auto& kv : staged_actions())
            for (const json& status : statuses)
                for (const form& f : forms)
                {
                    const action_requests r = requests_of(kv.first, f, status);
                    if (r.requests.size() == 0)
                        continue;
                    built.insert(kv.first);
                    fits = fits && staged_fits(kv.first, r);
                }
        check(fits && built.size() >= 20, "each request the window builds for an action of an administrator is of a "
            "type the service stages for that action (" + std::to_string(built.size()) + " actions built)");
        // Values that fit their action where two actions send requests of one type, those the window builds among
        // them.
        const std::string at = "https://relay.example/api/training/v1/";
        json relay = json::object();
        relay["compute"] = false;
        relay["relay"] = json::object();
        relay["relay"]["url"] = at;
        form typed;
        typed.fields = {{"relay_url", "https://other.example/api/training/v1/"}, {"grant", "abc.def"}};
        const json removal = first(requests_of("remove_grant", form(), relay));
        const json saved = first(requests_of("save", typed, relay));
        const json on = first(requests_of("enable", form(), relay)), off = first(requests_of("disable", form(), relay));
        json moved = removal, kept = removal, emptied = saved;
        moved["settings"]["url"] = "https://other.example/api/training/v1/";
        kept["settings"].erase("grant");
        emptied["settings"]["grant"] = std::string();
        std::string why;
        check(staged_values_fit("enable", on, at, why) && !staged_values_fit("enable", off, at, why) &&
            staged_values_fit("disable", off, at, why) && !staged_values_fit("disable", on, at, why) &&
            staged_values_fit("remove_grant", removal, at, why) &&
            !staged_values_fit("remove_grant", moved, at, why) &&
            !staged_values_fit("remove_grant", kept, at, why) && staged_values_fit("save", saved, at, why) &&
            !staged_values_fit("save", emptied, at, why) && staged_values_fit("save_policy", removal, at, why) &&
            staged_values_fit("give_configuration", json::parse_or_null(R"({"parts":["policy"]})"), at, why) &&
            !staged_values_fit("give_configuration", json::parse_or_null(R"({"parts":["policy","folders"]})"), at,
                why),
            "the values of a change fit its action: Enable turns on and Disable off, Remove the grant keeps the "
            "address and removes the grant, Save never removes it, and a configuration staged gives no folders");
        /*
            The folders of the former policy, which an administrator forgets once some remain, from any account: one
            with folders of its own too, the service forgetting them for every account.
        */
        json former = sample_status(), none = sample_status(), both = sample_status();
        former["account"] = json::parse_or_null(R"({"known": true, "source": "former", "former": true, "own": false})");
        none["account"] = json::parse_or_null(R"({"known": true, "source": "own", "former": false, "own": true})");
        both["account"] = json::parse_or_null(R"({"known": true, "source": "own", "former": true, "own": true})");
        check(state_json(former, view_choices(), language::english)["actions"]["forget_former"].as_bool(false) &&
            state_json(both, view_choices(), language::english)["actions"]["forget_former"].as_bool(false) &&
            !state_json(none, view_choices(), language::english)["actions"]["forget_former"].as_bool(true) &&
            first(requests_of("forget_former", form(), former))["type"].as_string() == "former_folders_clear",
            "the folders of the former policy are forgotten by an administrator while some remain");
        // An account on the folders of the former policy names the folders it reads, which replace them all.
        form only_excluded;
        only_excluded.fields = {{"included_folders", ""}, {"excluded_folders", "C:\\Users\\a\\Private"},
            {"import_folder", ""}};
        const action_requests from_former = requests_of("save_folders", only_excluded, former);
        const action_requests from_own = requests_of("save_folders", only_excluded, none);
        // Former folders out of their form leave the account without folders of its own all the same.
        json invalid = former;
        invalid["account"]["source"] = "invalid";
        const action_requests from_invalid = requests_of("save_folders", only_excluded, invalid);
        check(from_former.refusal == "folders_name_read" && from_former.row == "included_folders" &&
            from_invalid.refusal == "folders_name_read" && from_own.refusal.empty() &&
            first(from_own)["folders"]["excluded_folders"].size() == 1,
            "an account on the folders of the former policy names the folders it reads, an exclusion alone never "
            "widening what it reads to its whole profile");
    }
}

namespace
{
    /*
        The status by revision (0.10.0, common/status_parts.h): a status splits into its live and settled members; a
        short answer of the revision held updates its live members and gives the view the whole status would give,
        one of another revision or with nothing held is not taken, a whole status without revision replaces the one
        held; the revision moves with the settled part and the serials of the roles and of the models alone.
    */
    void status_by_revision()
    {
        const json full = json::parse_or_null(R"({"version": "0.10.0", "compute": true, "reasons": [],
            "readings": {"cpu_load": 0.2, "disk_free": 5e10}, "administration": {"open": false},
            "account": {"known": true}, "enabled": true, "switched_on": true, "budget": 10737418240,
            "workspace": "C:\\ProgramData\\Albireo-Training\\workspace",
            "roles": {"role": "student", "student": {"session": "s1", "title": "Session", "round": 3}},
            "revision": "00112233aabbccdd-4"})");
        json live, settled;
        split_status(full, live, settled);
        check(live.contains("compute") && live.contains("readings") && live.contains("administration") &&
            live.contains("account") && !live.contains("roles") && settled.contains("roles") &&
            settled.contains("budget") && !settled.contains("revision") && !live.contains("revision") &&
            live.size() + settled.size() + 1 == full.size(), "a status splits into its live and settled members");
        json held;
        std::string revision;
        json short_answer = json::parse_or_null(R"({"unchanged": true, "revision": "00112233aabbccdd-4",
            "version": "0.10.0", "compute": false, "reasons": ["user_active"], "readings": {"cpu_load": 0.9,
            "disk_free": 4e10}, "account": {"known": true}})");
        check(!take_status(held, revision, short_answer) && revision.empty() && held.is_null(),
            "a short answer with nothing held is not taken");
        check(take_status(held, revision, full) && revision == "00112233aabbccdd-4" && !held.contains("revision") &&
            held["roles"]["student"]["round"].as_int() == 3, "a whole status replaces the one held with its revision");
        check(take_status(held, revision, short_answer) && !held["compute"].as_bool(true) &&
            held["readings"]["cpu_load"].as_double() == 0.9 && !held.contains("administration") &&
            held["roles"]["student"]["round"].as_int() == 3 && held["budget"].as_double() == 10737418240.0,
            "a short answer of the revision held updates its live members, the settled ones kept");
        json whole = full;
        whole.erase("revision");
        whole.erase("administration");
        whole["compute"] = false;
        whole["reasons"] = short_answer["reasons"];
        whole["readings"] = short_answer["readings"];
        for (const language l : {language::english, language::french})
            check(state_json(held, view_choices(), l).dump() == state_json(whole, view_choices(), l).dump(),
                "the status updated by a short answer gives the view the whole status gives");
        json later = short_answer;
        later["moving"] = 7;
        json overlaid = held;
        std::string same = revision;
        check(take_status(overlaid, same, later) && overlaid["moving"].as_int() == 7 &&
            overlaid["roles"]["student"]["round"].as_int() == 3,
            "a member a later service moves by itself, in a short answer, moves here too");
        json other = short_answer;
        other["revision"] = "00112233aabbccdd-5";
        const json before = held;
        check(!take_status(held, revision, other) && revision.empty() && held == before,
            "a short answer of another revision is not taken, the revision held forgotten");
        json former = full;
        former.erase("revision");
        former["compute"] = true;
        check(take_status(held, revision, former) && revision.empty() && held["compute"].as_bool(false),
            "the whole status of a service of an earlier version replaces the one held, without revision");

        status_revisions kept("00112233aabbccdd");
        json pass = full;
        pass.erase("revision");
        const bool first = kept.keep(pass, 0, 0);
        const std::string r1 = kept.revision();
        pass["readings"]["cpu_load"] = 0.5;
        pass["compute"] = false;
        const bool live_moved = kept.keep(pass, 0, 0);
        pass["budget"] = 1;
        const bool settled_moved = kept.keep(pass, 0, 0);
        const bool roles_moved = kept.keep(pass, 1, 0);
        const bool models_moved = kept.keep(pass, 1, 1);
        check(first && r1 == "00112233aabbccdd-1" && !live_moved && settled_moved && roles_moved && models_moved &&
            kept.revision() == "00112233aabbccdd-4" && kept.live()["readings"]["cpu_load"].as_double() == 0.5 &&
            kept.settled()["budget"].as_int() == 1 && !kept.settled().contains("compute"),
            "the revision moves with the settled part and the serials of the roles and of the models, never with "
            "the live members");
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
        layout_of_the_window();
        lists_of_the_rows();
        typed_values();
        policy_requests();
        master_requests();
        pool_requests();
        other_requests();
        window_requests();
        layout_of_the_view();
        refusals_and_confirmations();
        tiers_and_confirmations();
        state_of_the_view();
        collection_of_the_documents();
        folder_of_the_tokenizer();
        rules_of_the_activity();
        engines_and_defaults();
        waiting_in_the_pool();
        sentences_of_the_window();
        pairs_of_buttons();
        journal_of_the_window();
        staged_requests();
        status_by_revision();
    }
    catch (const std::exception& e)
    {
        std::printf("FAIL unexpected failure: %s\n", e.what());
        ++failures;
    }
    std::printf(failures ? "FAILED: %d failure(s)\n" : "PASSED: %d failure(s)\n", failures);
    return failures ? 1 : 0;
}
