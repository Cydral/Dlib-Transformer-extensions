// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "layout.h"

#include <map>

namespace albireo
{
namespace training
{
namespace window_model
{
    section section_of(page p)
    {
        switch (p)
        {
            case page::overview: return section::overview;
            case page::session: case page::pool: case page::distillation: case page::computer:
                return section::training;
            case page::documents: case page::privacy: case page::sharing: return section::data;
            case page::monitor: case page::sensors: case page::journal: return section::monitoring;
            default: return section::settings;
        }
    }

    bool master_page(page p)
    {
        return p == page::session || p == page::pool || p == page::distillation;
    }

    const std::vector<card_spec>& cards()
    {
        static const std::vector<card_spec> list = {
            {page::overview, card_kind::hero, "card_hero", true, "pulse"},
            {page::overview, card_kind::facts, "card_role", false, "computer"},
            {page::overview, card_kind::facts, "card_session_summary", false, "rounds"},
            {page::overview, card_kind::gauges, "card_gauges", false, "gauge"},
            {page::overview, card_kind::facts, "card_workspace_summary", false, "disk"},
            {page::overview, card_kind::events, "card_events", true, "list"},
            // The pages of the master: the session the schema chosen runs, then a session to open.
            {page::session, card_kind::facts, "card_current_session", true, "rounds"},
            {page::session, card_kind::form, "card_new_session", false, "plus"},
            {page::session, card_kind::form, "card_rounds", false, "clock"},
            {page::pool, card_kind::pool, "card_pool", true, "people"},
            {page::pool, card_kind::form, "card_teacher_assignment", false, "teacher"},
            // The configuration this master gives its students, from the settings of this computer (0.14.0).
            {page::pool, card_kind::form, "card_students_configuration", false, "tune"},
            {page::distillation, card_kind::form, "card_teachers", false, "teacher"},
            {page::distillation, card_kind::form, "card_dialogues", false, "chat"},
            {page::distillation, card_kind::generation, "card_generation", true, "spark"},
            // This computer as a student, whether it leads or follows.
            {page::computer, card_kind::facts, "card_subscription", true, "link"},
            {page::computer, card_kind::form, "card_computer", false, "computer"},
            {page::computer, card_kind::facts, "card_last_session", false, "history"},
            // The folders of the account of the window (D20), and what the computer reads in them.
            {page::documents, card_kind::form, "card_folders", false, "folder"},
            {page::documents, card_kind::form, "card_corpus", false, "files"},
            // The levels of protection are said in a sentence each, which the width of the page holds; the card of the
            // personal data takes it as well, above it.
            {page::privacy, card_kind::form, "card_fictive", true, "mask"},
            {page::privacy, card_kind::form, "card_protection", true, "shield"},
            {page::sharing, card_kind::form, "card_distillation_policy", false, "teacher"},
            {page::sharing, card_kind::form, "card_exchanges", false, "transfer"},
            {page::monitor, card_kind::graph, "card_graph", false, "people"},
            {page::monitor, card_kind::loss, "card_loss", false, "chart"},
            // The computers that wait for the decision of the master, beside the members the drawing counts.
            {page::monitor, card_kind::waiting, "card_waiting", true, "hourglass"},
            {page::monitor, card_kind::generation, "card_generation", true, "spark"},
            {page::sensors, card_kind::gauges, "card_gauges", true, "gauge"},
            {page::sensors, card_kind::facts, "card_budget", false, "shield"},
            {page::sensors, card_kind::facts, "card_transfer", false, "transfer"},
            {page::journal, card_kind::events, "card_journal", true, "list"},
            {page::activity, card_kind::form, "card_start", false, "clock"},
            {page::activity, card_kind::form, "card_caps", false, "gauge"},
            {page::activity, card_kind::form, "card_heat", false, "heat"},
            {page::activity, card_kind::form, "card_cycle", false, "cycle"},
            {page::activity, card_kind::form, "card_advanced", true, "tune"},
            {page::connection, card_kind::form, "card_relay", false, "relay"},
            {page::connection, card_kind::form, "card_infrastructure", false, "key"},
            {page::workspace, card_kind::facts, "card_workspace", true, "disk"},
            {page::about, card_kind::facts, "card_about", false, "info"},
            {page::about, card_kind::facts, "card_updates", false, "download"},
        };
        return list;
    }

    const std::vector<row_spec>& rows()
    {
        static const std::vector<row_spec> list = {
            // The schema of the pool the pages of the master show and act on, or a new schema of the name given (D23):
            // the bar above the cards of these pages.
            {page::session, "schema", "", row_kind::choice, "", "", ""},
            {page::session, "schema_name", "", row_kind::text, "card_new_session"},
            {page::session, "title", "Albireo-Training", row_kind::text, "card_new_session"},
            {page::session, "architecture", "cygnus-s", row_kind::choice, "card_new_session", "", ""},
            {page::session, "objective", "foundation", row_kind::choice, "card_new_session", "",
                "foundation;distillation;fine_tuning;adapters"},
            {page::session, "start_from", "", row_kind::file, "card_new_session", "", "", true},
            // The documents of this computer the tokenizer of a Cygnus session learns on, which stay on it (0.11.0).
            {page::session, "tokenizer_folder", "", row_kind::folder, "card_new_session", "", "", true},
            // A session of adapters: the model of Albireo it adapts, among those Albireo installed, and their rank.
            {page::session, "base_model", "-", row_kind::choice, "card_new_session", "", "-"},
            {page::session, "adapter_rank", "16", row_kind::number, "card_new_session"},
            {page::session, "adapter_exact", "yes", row_kind::toggle, "card_new_session"},
            // A new version asks its students to read their documents anew (D15).
            {page::session, "reset_data", "no", row_kind::toggle, "card_new_session"},
            {page::session, "rounds", "40", row_kind::number, "card_rounds", "unit_rounds"},
            {page::session, "round_minutes", "60", row_kind::number, "card_rounds", "unit_minutes"},
            {page::session, "min_students", "2", row_kind::number, "card_rounds", "unit_students"},
            {page::session, "secure_aggregation", "no", row_kind::toggle, "card_rounds"},
            // The contribution, in percent, under which a student drawn three iterations leaves the session (D31).
            {page::session, "min_contribution", "0", row_kind::number, "card_rounds", "unit_percent"},
            // The fragments of the model the iterations synchronize in turn, one at each iteration (0.16.0).
            {page::session, "sync_fragments", "1", row_kind::number, "card_rounds"},
            // The teacher assigned to the computer chosen in the pool, which the schema shown lists (D25).
            {page::pool, "teacher_assigned", "", row_kind::choice, "card_teacher_assignment", "", ""},
            // The parts of the settings of this computer that its students apply (0.14.0).
            {page::pool, "managed_parts", "policy;folders;activity;collection;available", row_kind::options,
                "card_students_configuration", "", "policy;folders;activity;collection;available"},
            // The generative models of Albireo, which the service lists: the one chosen joins the teachers.
            {page::distillation, "teacher_pick", "", row_kind::choice, "card_teachers", "", ""},
            {page::distillation, "teachers", "", row_kind::teachers, "card_teachers"},
            {page::distillation, "teacher_rule", "draw", row_kind::choice, "card_teachers", "", "draw;assigned"},
            {page::distillation, "dialogues", "500", row_kind::number, "card_dialogues", "unit_dialogues"},
            {page::distillation, "languages", "fr;en", row_kind::options, "card_dialogues", "",
                "en;fr;de;es;it"},
            {page::distillation, "data_folder", "", row_kind::folder, "card_dialogues", "", "", true},
            // A distillation whose students write their dialogues (D25), on their documents as well (D30), and the
            // tasks on passages of a generation.
            {page::distillation, "students_write", "no", row_kind::toggle, "card_dialogues"},
            {page::distillation, "students_documents", "no", row_kind::toggle, "card_dialogues"},
            {page::distillation, "tasks", "summary;explanation;questions", row_kind::options, "card_dialogues", "",
                "summary;explanation;questions;translation;tool_calls;paraphrase;continuation;expansion;instructions;"
                "conversation"},
            /*
                The synthetic data (D18): the answers to each question among which the teacher chooses as a judge,
                whether the pairs of preference are kept, and the share of the texts in what the students of a
                foundation learn, in percent.
            */
            {page::distillation, "samples", "1", row_kind::number, "card_dialogues", "unit_answers"},
            {page::distillation, "preferences", "no", row_kind::toggle, "card_dialogues"},
            // Whether the teachers give the probabilities of their answers, which the students learn from (0.17.0).
            {page::distillation, "teacher_probabilities", "no", row_kind::toggle, "card_dialogues"},
            {page::distillation, "synthetic_share", "25", row_kind::number, "card_dialogues", "unit_percent"},
            // This computer as its master sees it, and whether it asks to join the sessions of its master on its own.
            {page::computer, "computer_name", "", row_kind::text, "card_computer"},
            {page::computer, "available", "yes", row_kind::toggle, "card_computer"},
            // Whether this computer applies the configuration its master gives the students (0.14.0).
            {page::computer, "managed_follow", "yes", row_kind::toggle, "card_computer"},
            // The folders of the account, saved without the rights of an administrator (D20).
            {page::documents, "included_folders", "", row_kind::folder, "card_folders"},
            {page::documents, "excluded_folders", "", row_kind::folder, "card_folders"},
            {page::documents, "import_folder", "", row_kind::folder, "card_folders", "", "", true},
            // The families of documents the policy reads, as chips a click selects.
            {page::documents, "families", "word;powerpoint;excel;pdf;text;markdown;html", row_kind::chips,
                "card_corpus", "", "word;powerpoint;excel;pdf;text;markdown;html;data;code"},
            {page::documents, "max_file_mb", "25", row_kind::number, "card_corpus", "unit_mb"},
            {page::privacy, "pseudonymize", "no", row_kind::toggle, "card_fictive"},
            {page::privacy, "import_pseudonymize", "no", row_kind::toggle, "card_fictive"},
            // What this computer gives of its documents, and how blurred its updates on them are, in words.
            {page::privacy, "local_documents", "yes", row_kind::toggle, "card_protection"},
            {page::privacy, "protection", "", row_kind::choice, "card_protection", "", ""},
            // Whether this computer writes the dialogues of a distillation of its master, and the licenses it refuses.
            {page::sharing, "teacher_generation", "yes", row_kind::toggle, "card_distillation_policy"},
            {page::sharing, "refused_licenses", "", row_kind::tags, "card_distillation_policy"},
            {page::sharing, "teacher_documents", "yes", row_kind::toggle, "card_distillation_policy"},
            // What a subscription of this computer exchanges with the relay in a day at most (D31), 0 for no bound.
            {page::sharing, "daily_transfer_mb", "0", row_kind::number, "card_exchanges", "unit_mb"},
            /*
                The rules of the activity of the computer (core/protection.h), each row a member of the settings of the
                resources: shares as percents, rates of the network in kilobytes a second.
            */
            {page::activity, "wait_idle", "yes", row_kind::toggle, "card_start"},
            {page::activity, "idle_minutes", "5", row_kind::number, "card_start", "unit_minutes"},
            {page::activity, "pause_on_busy_display", "yes", row_kind::toggle, "card_start"},
            {page::activity, "battery_above_80", "no", row_kind::toggle, "card_start"},
            {page::activity, "albireo_quiet_seconds", "60", row_kind::number, "card_start", "unit_seconds"},
            {page::activity, "cpu_cap_percent", "90", row_kind::number, "card_caps", "unit_percent"},
            {page::activity, "gpu_cap_percent", "80", row_kind::number, "card_caps", "unit_percent"},
            {page::activity, "memory_floor", "15", row_kind::number, "card_caps", "unit_percent"},
            {page::activity, "other_cpu_pause", "85", row_kind::number, "card_caps", "unit_percent"},
            {page::activity, "cpu_max_celsius", "92", row_kind::number, "card_heat", "unit_celsius"},
            {page::activity, "cpu_warm_margin", "8", row_kind::number, "card_heat", "unit_celsius"},
            {page::activity, "gpu_pause_margin", "5", row_kind::number, "card_heat", "unit_celsius"},
            {page::activity, "gpu_resume_margin", "15", row_kind::number, "card_heat", "unit_celsius"},
            {page::activity, "cpu_heat_pause_minutes", "10", row_kind::number, "card_heat", "unit_minutes"},
            {page::activity, "work_minutes", "55", row_kind::number, "card_cycle", "unit_minutes"},
            {page::activity, "rest_minutes", "5", row_kind::number, "card_cycle", "unit_minutes"},
            {page::activity, "upload_bytes_per_second", "4000", row_kind::number, "card_cycle", "unit_kbps"},
            {page::activity, "download_bytes_per_second", "16000", row_kind::number, "card_cycle", "unit_kbps"},
            // How often the collection looks for new documents (0.10.0), in the background, and the share of the
            // processors it takes while the computer does not compute (0.11.0).
            {page::activity, "inventory_minutes", "30", row_kind::number, "card_cycle", "unit_minutes"},
            {page::activity, "collection_cpu_percent", "25", row_kind::number, "card_cycle", "unit_percent"},
            {page::activity, "other_cpu_limit", "30", row_kind::number, "card_advanced", "unit_percent"},
            {page::activity, "other_gpu_active", "30", row_kind::number, "card_advanced", "unit_percent"},
            {page::activity, "headroom_margin", "8", row_kind::number, "card_advanced", "unit_percent"},
            {page::activity, "min_intensity", "15", row_kind::number, "card_advanced", "unit_percent"},
            {page::activity, "memory_margin", "10", row_kind::number, "card_advanced", "unit_percent"},
            {page::activity, "cpu_min_performance", "70", row_kind::number, "card_advanced", "unit_percent"},
            {page::activity, "resume_hold_seconds", "60", row_kind::number, "card_advanced", "unit_seconds"},
            {page::activity, "keep_worker_seconds", "30", row_kind::number, "card_advanced", "unit_seconds"},
            {page::connection, "relay_url", "https://cydral-technology.eu/api/training/v1/", row_kind::text,
                "card_relay"},
            {page::connection, "grant", "", row_kind::text, "card_relay"},
            // The identity of the master of the infrastructure: its fingerprint, which this computer pins.
            {page::connection, "master_fingerprint", "", row_kind::text, "card_infrastructure"},
        };
        return list;
    }

    const row_guide* guide_of(const std::string& label)
    {
        /*
            The bounds the service takes (core/wire.cpp, core/training_host.cpp, core/policy.cpp, core/grant.cpp),
            a text without a character of control, those of C1 included, and the forms of an address of the relay in
            HTTPS (in HTTP on the loopback alone), printable ASCII without spaces as core/grant.cpp reads it, of a
            grant of the operator and of the fingerprint of a master.
        */
        static const char* const plain = "^[^\\u0000-\\u001f\\u007f-\\u009f]*$";
        static const std::vector<row_guide> list = [] {
            std::vector<row_guide> g;
            const auto number = [&g](const char* label, double low, double high) {
                row_guide r;
                r.label = label;
                r.low = low;
                r.high = high;
                r.step = 1;
                g.push_back(r);
            };
            number("adapter_rank", 1, 256);
            number("rounds", 1, 1000000);
            number("round_minutes", 1, 43200);
            number("min_students", 1, 100000);
            number("min_contribution", 0, 90);
            number("sync_fragments", 1, 64);
            number("dialogues", 10, 100000);
            number("samples", 1, 4);
            number("synthetic_share", 5, 50);
            number("max_file_mb", 1, 4096);
            number("daily_transfer_mb", 0, 16777216);
            g.back().zero_or_min = 64;
            const auto text = [&g](const char* label, int bytes, const char* pattern, const char* form) {
                row_guide r;
                r.label = label;
                r.max_bytes = bytes;
                r.pattern = pattern;
                r.form = form;
                g.push_back(r);
            };
            text("schema_name", 120, plain, "guide_plain");
            text("title", 120, plain, "guide_plain");
            text("computer_name", 64, plain, "guide_plain");
            // The scheme and the name of the loopback in either case, letter by letter: a search without regard to
            // case would take letters beyond ASCII that fold into them.
            text("relay_url", 512, "^(?=[!-~]+$)([Hh][Tt][Tt][Pp][Ss]://(\\[[^\\]/?#@]*\\]|[^\\[\\]/?#@:]+)|"
                "[Hh][Tt][Tt][Pp]://(127\\.0\\.0\\.1|[Ll][Oo][Cc][Aa][Ll][Hh][Oo][Ss][Tt]|\\[::1\\]))"
                "(:[^/?#@]*)?([/?#].*)?$", "guide_url");
            g.back().required = true;
            // Two parts in base64url, as core/grant.cpp reads them: neither empty nor of a length of 4n+1, the
            // second of 128 bytes at most.
            text("grant", 4096, "^(?:[A-Za-z0-9_-]{4})*(?:[A-Za-z0-9_-]{4}|[A-Za-z0-9_-]{2,3})\\."
                "(?=[A-Za-z0-9_-]{2,171}$)(?:[A-Za-z0-9_-]{4})*(?:[A-Za-z0-9_-]{4}|[A-Za-z0-9_-]{2,3})$",
                "guide_grant");
            text("master_fingerprint", 64, "^[0-9a-f]{64}$", "guide_fingerprint");
            g.back().lower = true;
            const auto items = [&g](const char* label, int most, int least, int bytes) {
                row_guide r;
                r.label = label;
                r.max_items = most;
                r.least = least;
                r.max_bytes = bytes;
                g.push_back(r);
            };
            items("languages", 5, 1, 0);
            items("tasks", 10, 0, 0);
            items("managed_parts", 5, 1, 0);
            items("refused_licenses", 16, 0, 64);
            // The folders of an account, as the service takes them (core/policy.h, document_folders).
            items("included_folders", 64, 0, 0);
            items("excluded_folders", 64, 0, 0);
            // The teachers: eight at most, each with a weight of 1 to 100.
            items("teachers", 8, 0, 0);
            g.back().low = 1;
            g.back().high = 100;
            g.back().step = 1;
            return g;
        }();
        for (const row_guide& r : list)
            if (label == r.label)
                return &r;
        return nullptr;
    }

    const std::vector<action_spec>& actions()
    {
        using st = action_style;
        using r = action_reach;
        /*
            A plain sentence of the page asks for confirmation only before an action of the first tier that deletes
            data or ends a membership (D21, 0.10.0); an action of an administrator is confirmed in the dialog of the
            elevated program, which says what it does (confirmation_sentence()).
        */
        static const std::vector<action_spec> list = {
            {page::overview, "enable", "card_hero", st::primary, r::local},
            {page::overview, "disable", "card_hero", st::standard, r::local},
            {page::overview, "selftest", "card_hero", st::standard, r::local},
            {page::session, "pause", "card_current_session", st::standard, r::local},
            {page::session, "resume", "card_current_session", st::standard, r::local},
            /*
                The actions of the master on its pool (0.14.0): an administrator of the computer that leads the
                infrastructure makes them from its window without the prompt of Windows, a session that takes up an
                export asking for it; those that end or remove ask their question in the page first.
            */
            {page::session, "export", "card_current_session", st::standard, r::local},
            {page::session, "dissolve", "card_current_session", st::danger, r::local, "confirm_dissolve"},
            {page::session, "purge", "card_current_session", st::danger, r::local, "confirm_purge"},
            {page::session, "create", "card_new_session", st::primary, r::local},
            {page::session, "new_version", "card_new_session", st::standard, r::local},
            {page::session, "destroy_schema", "card_new_session", st::danger, r::local, "confirm_destroy_schema"},
            {page::pool, "accept", "card_pool", st::primary, r::local},
            {page::pool, "assign", "card_pool", st::standard, r::local},
            {page::pool, "readmit", "card_pool", st::standard, r::local},
            {page::pool, "exclude", "card_pool", st::danger, r::local, "confirm_exclude"},
            {page::pool, "assign_teacher", "card_teacher_assignment", st::primary, r::local},
            // The configuration of the students, and the file of their installation (0.14.0).
            {page::pool, "give_configuration", "card_students_configuration", st::primary, r::local,
                "confirm_give_configuration"},
            {page::pool, "student_setup", "card_students_configuration", st::standard, r::local},
            {page::distillation, "generate", "card_dialogues", st::primary, r::local},
            {page::distillation, "stop_generation", "card_dialogues", st::standard, r::local},
            {page::distillation, "clear_generation", "card_dialogues", st::danger, r::local,
                "confirm_clear_generation"},
            {page::computer, "join", "card_subscription", st::primary},
            {page::computer, "leave", "card_subscription", st::danger, r::local, "confirm_leave"},
            // The settings save themselves once their rows change (0.9.0): these actions show no button.
            {page::computer, "save_computer", "card_computer", st::primary, r::local, "", true},
            {page::computer, "save_managed_follow", "card_computer", st::primary, r::local, "", true},
            {page::documents, "save_folders", "card_folders", st::primary, r::anyone, "", true},
            // The folders of the policy of an earlier delivery, which an administrator forgets for every account.
            {page::documents, "forget_former", "card_folders", st::danger},
            // The collection of the documents in the background (0.11.0): one place, its two actions sharing it.
            {page::documents, "collection_start", "card_corpus", st::primary, r::local},
            {page::documents, "collection_stop", "card_corpus", st::standard, r::local},
            {page::documents, "purge_datasets", "card_corpus", st::danger, r::local, "confirm_purge_datasets"},
            // The events of the journal erased (0.10.0), the event that tells it opening the list again.
            {page::journal, "purge_journal", "card_journal", st::danger, r::local, "confirm_purge_journal"},
            {page::documents, "save_policy", "", st::primary, r::local, "", true},
            {page::privacy, "save_policy", "", st::primary, r::local, "", true},
            {page::sharing, "save_policy", "", st::primary, r::local, "", true},
            {page::activity, "save_resources", "", st::primary, r::local, "", true},
            {page::connection, "save", "card_relay", st::primary, r::administrator, "", true},
            /*
                The values of a new installation put back in the rows of the page, which then save themselves
                (0.9.0): the rules of the activity this computer draws (D16), the policy, the address of the relay.
            */
            {page::documents, "reset_defaults", "", st::standard, r::window},
            {page::privacy, "reset_defaults", "", st::standard, r::window},
            {page::sharing, "reset_defaults", "", st::standard, r::window},
            {page::activity, "reset_defaults", "", st::standard, r::window},
            {page::connection, "reset_defaults", "", st::standard, r::window},
            {page::connection, "copy_installation", "card_relay", st::standard, r::window},
            {page::connection, "remove_grant", "card_relay", st::danger},
            {page::connection, "follow", "card_infrastructure", st::primary},
            {page::connection, "show_key", "card_infrastructure", st::standard, r::local},
            {page::connection, "lead", "card_infrastructure"},
            // The computer stops leading its infrastructure, its identity kept on it for a lead taken again (0.9.0).
            {page::connection, "relinquish", "card_infrastructure"},
            {page::about, "open_site", "card_about", st::standard, r::window},
            {page::about, "open_project", "card_about", st::standard, r::window},
            {page::about, "check_updates", "card_updates", st::standard, r::anyone},
            {page::about, "apply_update", "card_updates", st::primary},
            {page::about, "download_update", "card_updates", st::standard, r::local},
        };
        return list;
    }

    const std::vector<std::pair<std::string, std::string>>& action_pairs()
    {
        static const std::vector<std::pair<std::string, std::string>> pairs = {{"enable", "disable"},
            {"pause", "resume"}, {"dissolve", "purge"}, {"create", "new_version"}, {"join", "leave"},
            {"generate", "stop_generation"}, {"lead", "relinquish"}, {"apply_update", "download_update"},
            {"collection_start", "collection_stop"}};
        return pairs;
    }

    std::vector<std::string> rows_read(const std::string& action)
    {
        static const std::map<std::string, std::vector<std::string>> read = {
            {"save_policy", {"families", "max_file_mb", "pseudonymize", "import_pseudonymize", "local_documents",
                "teacher_generation", "teacher_documents", "refused_licenses", "daily_transfer_mb", "protection"}},
            {"save_folders", {"included_folders", "excluded_folders", "import_folder"}},
            {"create", {"schema_name", "title", "architecture", "objective", "data_folder", "base_model",
                "adapter_rank", "adapter_exact", "start_from", "tokenizer_folder", "rounds", "round_minutes",
                "min_students",
                "secure_aggregation", "min_contribution", "sync_fragments", "students_write", "students_documents",
                "teacher_rule", "teachers", "tasks", "languages", "dialogues", "samples", "preferences",
                "teacher_probabilities", "synthetic_share"}},
            {"new_version", {"title", "architecture", "objective", "data_folder", "base_model", "adapter_rank",
                "adapter_exact", "reset_data", "rounds", "round_minutes", "min_students", "secure_aggregation",
                "min_contribution", "sync_fragments", "students_write", "students_documents", "teacher_rule",
                "teachers", "tasks", "languages", "dialogues", "samples", "preferences", "teacher_probabilities",
                "synthetic_share"}},
            {"generate", {"teachers", "architecture", "dialogues", "languages", "tasks", "data_folder", "samples",
                "preferences", "teacher_probabilities"}},
            {"save_computer", {"computer_name", "available"}},
            {"save_managed_follow", {"managed_follow"}},
            {"give_configuration", {"managed_parts"}},
            {"save", {"relay_url", "grant"}},
            {"follow", {"master_fingerprint"}},
            {"assign_teacher", {"teacher_assigned"}},
        };
        if (action == "save_resources")
        {
            // The rules of the activity, which its page shows alone.
            std::vector<std::string> out;
            for (const row_spec& r : rows())
                if (r.where == page::activity)
                    out.push_back(r.label);
            return out;
        }
        const auto at = read.find(action);
        return at == read.end() ? std::vector<std::string>() : at->second;
    }

    const char* section_name(section s)
    {
        static const char* const names[] = {"overview", "training", "data", "monitoring", "settings"};
        return names[static_cast<int>(s)];
    }

    const char* page_name(page p)
    {
        static const char* const names[] = {"overview", "session", "pool", "distillation", "computer", "documents",
            "privacy", "sharing", "monitor", "sensors", "journal", "activity", "connection", "workspace", "about"};
        return names[static_cast<int>(p)];
    }

    const char* section_icon(section s)
    {
        static const char* const icons[] = {"home", "school", "folder", "chart", "gear"};
        return icons[static_cast<int>(s)];
    }
}
}
}
