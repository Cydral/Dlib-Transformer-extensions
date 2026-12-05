// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "layout.h"

namespace albireo
{
namespace training
{
namespace window_model
{
    const std::vector<row_spec>& rows()
    {
        static const std::vector<row_spec> list = {
            {page::data, "included_folders", "", row_kind::folder, "group_documents"},
            {page::data, "excluded_folders", "", row_kind::folder, "group_documents"},
            {page::data, "max_file_mb", "64", row_kind::number, "group_documents", "unit_mb"},
            {page::data, "pseudonymize", "yes", row_kind::toggle, "group_fictive"},
            {page::data, "import_folder", "", row_kind::folder, "group_fictive", "", "", true},
            {page::data, "import_pseudonymize", "yes", row_kind::toggle, "group_fictive"},
            // What this computer gives of its documents, and how blurred its updates on them are, in words.
            {page::data, "local_documents", "yes", row_kind::toggle, "group_protection"},
            {page::data, "protection", "", row_kind::choice, "group_protection", "", ""},
            // Whether this computer writes the dialogues of a distillation of its master, and the licenses it refuses.
            {page::data, "teacher_generation", "yes", row_kind::toggle, "group_distillation"},
            {page::data, "refused_licenses", "", row_kind::text, "group_distillation"},
            {page::data, "teacher_documents", "yes", row_kind::toggle, "group_distillation"},
            // What a subscription of this computer exchanges with the relay in a day at most (D31), 0 for no bound.
            {page::data, "daily_transfer_mb", "0", row_kind::number, "group_exchanges", "unit_mb"},
            // The schema of the pool the page shows and acts on, or a new schema of the name given (D23).
            {page::master, "schema", "", row_kind::choice, "group_session", "", ""},
            {page::master, "schema_name", "", row_kind::text, "group_session"},
            {page::master, "title", "Albireo-Training", row_kind::text, "group_session"},
            {page::master, "architecture", "cygnus-s", row_kind::choice, "group_session", "", ""},
            {page::master, "objective", "foundation", row_kind::choice, "group_session", "",
                "foundation;distillation;fine_tuning;adapters"},
            {page::master, "start_from", "", row_kind::file, "group_session", "", "", true},
            // A session of adapters: the model of Albireo it adapts, among those Albireo installed, and their rank.
            {page::master, "base_model", "-", row_kind::choice, "group_session", "", "-"},
            {page::master, "adapter_rank", "16", row_kind::number, "group_session"},
            {page::master, "adapter_exact", "yes", row_kind::toggle, "group_session"},
            {page::master, "rounds", "40", row_kind::number, "group_rounds", "unit_rounds"},
            {page::master, "round_minutes", "60", row_kind::number, "group_rounds", "unit_minutes"},
            {page::master, "min_students", "2", row_kind::number, "group_rounds", "unit_students"},
            {page::master, "secure_aggregation", "no", row_kind::toggle, "group_rounds"},
            // The contribution, in percent, under which a student drawn three iterations leaves the session (D31).
            {page::master, "min_contribution", "0", row_kind::number, "group_rounds", "unit_percent"},
            // The computers of the infrastructure, which the service lists: those waiting, those of the session and
            // those set aside.
            {page::master, "pool_student", "", row_kind::choice, "group_pool", "", ""},
            // The generative models of Albireo, which the service lists: the one chosen joins the teachers.
            {page::master, "teacher_pick", "", row_kind::choice, "group_distillation", "", ""},
            {page::master, "teachers", "", row_kind::text, "group_distillation"},
            {page::master, "dialogues", "500", row_kind::number, "group_distillation", "unit_dialogues"},
            {page::master, "languages", "fr;en", row_kind::text, "group_distillation"},
            {page::master, "data_folder", "", row_kind::folder, "group_distillation", "", "", true},
            // A distillation whose students write their dialogues (D25): the rule of their teachers, and the teacher
            // assigned to the student chosen in the pool, which the schema shown lists.
            {page::master, "students_write", "no", row_kind::toggle, "group_distillation"},
            // They write examples on their documents as well (D30), and the tasks on passages of a generation.
            {page::master, "students_documents", "no", row_kind::toggle, "group_distillation"},
            {page::master, "tasks", "summary;explanation;questions", row_kind::text, "group_distillation"},
            {page::master, "teacher_rule", "draw", row_kind::choice, "group_distillation", "", "draw;assigned"},
            {page::master, "teacher_assigned", "", row_kind::choice, "group_distillation", "", ""},
            {page::settings, "relay_url", "https://cydral-technology.eu/api/training/v1/", row_kind::text,
                "group_relay"},
            {page::settings, "grant", "", row_kind::text, "group_relay"},
            // The identity of the master of the infrastructure: its fingerprint, which this computer pins.
            {page::settings, "master_fingerprint", "", row_kind::text, "group_identity"},
            // This computer as its master sees it, and whether it asks to join the sessions of its master on its own.
            {page::student, "computer_name", "", row_kind::text, "group_computer"},
            {page::student, "available", "yes", row_kind::toggle, "group_computer"},
        };
        return list;
    }

    const std::vector<action_spec>& actions()
    {
        static const std::vector<action_spec> list = {
            {page::data, "save_policy"},
            {page::master, "create"}, {page::master, "new_version"}, {page::master, "destroy_schema"},
            {page::master, "assign"}, {page::master, "assign_teacher"}, {page::master, "accept"},
            {page::master, "exclude"}, {page::master, "readmit"}, {page::master, "pause"}, {page::master, "resume"},
            {page::master, "show_key"}, {page::master, "dissolve"}, {page::master, "export"}, {page::master, "purge"},
            {page::master, "generate"}, {page::master, "stop_generation"}, {page::master, "clear_generation"},
            {page::student, "save_computer"}, {page::student, "join"}, {page::student, "leave"},
            {page::student, "inventory"},
            {page::settings, "save"}, {page::settings, "lead"}, {page::settings, "follow"},
        };
        return list;
    }

    const char* page_key(page p)
    {
        static const char* const keys[] = {"tab_state", "tab_workspace", "tab_resources", "tab_data", "tab_master",
            "tab_student", "tab_observation", "tab_settings"};
        return keys[static_cast<int>(p)];
    }

    const char* page_note_key(page p)
    {
        static const char* const keys[] = {"note_state", "note_workspace", "note_resources", "note_data",
            "note_master", "note_student", "note_observation", "note_settings"};
        return keys[static_cast<int>(p)];
    }
}
}
}
