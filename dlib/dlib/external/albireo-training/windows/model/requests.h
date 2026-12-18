// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_WINDOWS_MODEL_REQUESTS_H_
#define ALBIREO_TRAINING_WINDOWS_MODEL_REQUESTS_H_

#include <map>
#include <set>
#include <string>
#include <vector>
#include "../../../albireo/common/json.h"
#include "texts.h"

/*
    What the actions of the pages of the window send to the service: the rows of the window, as typed or chosen,
    become the requests the service reads, or the reason none is sent, which the window says in its language.
    Nothing here reads a control, a file or the service, so that every rule is tested on any system.
*/

namespace albireo
{
namespace training
{
namespace window_model
{
    // The items of a list typed in a field, separated by semicolons, without their spaces around; empty items left out.
    std::vector<std::string> typed_list(const std::string& text);

    // A choice typed in a field: its text without spaces around, its ASCII letters in lower case.
    std::string typed_choice(const std::string& text);

    /*!
        ensures
            - Reads yes or no in the five languages of the window, in any case: yes, oui, ja, si (also with a grave
              or an acute accent on its i), true, 1, or no, non, nein, false, 0, spaces around left out. Returns
              false for anything else, so that a choice mistyped never turns a protection off.
    !*/
    bool typed_answer(const std::string& text, bool& value);

    /*!
        ensures
            - Reads the teachers typed in their field, model or model:weight separated by semicolons, into an
              array of {"model", "weight"?}, each model without its spaces around; false when a model is empty or
              a weight is not a positive finite number.
    !*/
    bool typed_teachers(const std::string& text, json& teachers);

    /*!
        ensures
            - Reads the tasks on passages typed in their field (D30), in lower case: known ones (summary,
              explanation, questions, translation, tool_calls, and those of the synthetic data of D18, paraphrase,
              continuation, expansion, instructions, conversation), each once, one at least; with texts, for a
              foundation, those that write texts alone (translation, paraphrase, continuation, expansion); a
              translation alone needs two languages among those typed, an empty field of languages giving the two
              of the component. False otherwise.
    !*/
    bool typed_tasks(const std::string& tasks_text, const std::string& languages_text, json& tasks,
        bool texts = false);

    // The computers of the pool of the master as the page lists them.
    struct pool_entry
    {
        std::string key;              // the key of its request or of its membership, empty when it is set aside
        std::string identity;         // the durable identity of its computer
        // "waiting", "returning" (admitted before), "assigned", "joining", "leaving" or "excluded".
        std::string state;
        std::string name;             // the name its administrator gave it, empty when none
        std::string session;          // the session of the schema it is in, empty when set aside
        std::string schema;           // the name of that schema and its version
        long long version = 0;
        bool same_name = false;       // another computer of the list gives the same name
        // In a distillation whose students write their dialogues: the rank of its teacher, -1 for the draw, and
        // where its writing stands ("generating", "ready", "unavailable" with its reason, the dialogues written).
        bool teaches = false;
        long long teacher = -1;
        std::string teacher_state, teacher_reason;
        long long teacher_dialogues = 0;
        // Its contribution (D31), once an iteration drew it: the score, 0 to 1, and the iterations it stands on.
        double score = 1;
        long long drawn = 0;
        // How the storage of its computer stands, "low" or "full", as its last report told; empty otherwise (0.10.0).
        std::string storage;
        /*
            Where the configuration of the students stands on its computer as its last report told (0.14.0): whether it
            follows it, the revision applied, the count of what differs and of the folders that read nothing; managed
            false before such a report.
        */
        bool managed = false, managed_follow = true;
        long long managed_revision = 0, managed_deviations = 0, managed_unread = 0;
    };

    /*!
        ensures
            - Returns the computers of the pool in the order of the page: those that wait for their master, then
              those that take part, schema by schema, the default schema first, then those set aside; a computer
              is listed once, under its first place.
    !*/
    std::vector<pool_entry> pool_of(const json& roles);

    /*!
        ensures
            - Returns the session of the pool that a page shows: the schema chosen (its session), else the current
              session of the default schema, else the first session of a pool without one; a null value for the
              entry of a new schema (new_schema) and when the master holds none.
    !*/
    const json& shown_master(const json& roles, const std::string& schema);

    // The value of the entry of a new schema in the list of the schemas, which no session takes.
    const char* const new_schema = "-";

    /*
        What the pages hold when one of their actions is asked: the text of each field by the name of its row, the
        schema the page of the master shows, the computer and the teacher chosen in its lists, the level of
        protection chosen on the page of the data, the folder an export goes to, and what the page read of the
        policy.
    */
    struct form
    {
        std::map<std::string, std::string> fields;   // UTF-8, by the name of the row
        // The session of the schema chosen, the default one included; new_schema for the entry of a new schema, and
        // empty when nothing is chosen, which stands for the default schema.
        std::string schema;
        pool_entry chosen;                           // the computer chosen in the pool; an empty state for none
        /*
            The computers chosen together in the pool (0.10.0), 64 at most, chosen first among them: an assignment, an
            exclusion and a readmission act on each of them the action fits, a teacher on chosen alone.
        */
        std::vector<pool_entry> chosen_all;
        long long teacher_rank = -2;                 // the teacher chosen for a member, -1 for the draw, -2 none
        int protection_level = -1;                   // a level chosen anew, -1 to keep the one of the policy
        std::string folder;                          // the folder an export goes to, empty when none was chosen
        std::string policy_read;                     // the fingerprint of the policy the page read
        // The names of the fields that field() was asked for, which the tests compare with rows_read().
        mutable std::set<std::string> asked;

        // The text of a field, empty when the page holds no such field.
        std::string field(const std::string& name) const;
        // A whole number typed in a field, def when it reads as none.
        long long number(const std::string& name, long long def) const;
    };

    struct action_requests
    {
        json requests = json::array();   // what the action sends to the service
        // The key of the text that tells why nothing is sent ("no_service", "yes_no", "daily_quota_form",
        // "schema_pick", "schema_pick_new", "bad_choice", "pick_base_model", "documents_need_students", "bad_tasks",
        // "no_teacher", "no_pending", "pick_student", "pick_teacher", "name_form", "fingerprint_form",
        // "pick_folder", "resource_bounds", "no_update", "teacher_schema", "whole_number"), empty when requests holds
        // what to send.
        std::string refusal;
        std::string row;                 // the row a refusal names, whose hint gives its bounds; empty for none
        // A key of a text to tell beside what is sent ("assign_first", "collection_started", "folders_saved"), or
        // empty.
        std::string note;
    };

    /*!
        ensures
            - Returns the requests of the action of a page, its name as the window names its buttons:
              "save_policy" (the families of documents among its rows), "save_folders" (the folders of the account
              of the window, D20), "create", "new_version", "accept", "assign", "exclude", "readmit", "assign_teacher",
              "pause", "resume", "destroy_schema", "save_computer", "generate", "stop_generation",
              "clear_generation", "show_key", "dissolve", "purge", "export", "join", "leave", "collection_start" and
              "collection_stop" (0.11.0), "save" (the relay, whose grant is sent only when one is typed),
              "remove_grant", "lead", "relinquish", "follow", "enable", "disable", "selftest", "save_resources",
              "check_updates", "apply_update" and "download_update";
              status is the last answer of the service, null while the service does not answer.
            - An action that does not apply to what the page holds returns no request and the key of the reason;
              an unknown action returns neither.
            - While the service does not answer, every action of the pages returns "no_service" alone.
    !*/
    action_requests requests_of(const std::string& action, const form& f, const json& status);

    /*!
        ensures
            - Returns the sentence that the elevated program of the component asks an administrator to confirm, in the
              language l, before a change that moves data or trust off this computer (0.9.0): joining the session of
              its master, following a master, leading the infrastructure or no longer leading it, another address of
              the relay, a policy that gives more of the documents of this computer (policy_widenings(), 0.10.0),
              another import folder, an export, a computer that takes part on its own again in the sessions of its
              master (0.10.0), and a new session or a version whose students receive the documents of a folder of
              this computer, or whose tokenizer learns on one (0.11.0). Returns "" for any other change. action is
              the action of the window, requests the requests its change sends, status the state of the service
              before the change.
    !*/
    std::string sensitive_sentence(const std::string& action, const json& requests, const json& status, language l);

    /*!
        ensures
            - Returns the sentence the elevated program of the component asks an administrator to confirm before a
              change (0.10.0): sensitive_sentence() for a change that moves data or trust off this computer or lets it
              take part on its own again, and otherwise what an action of an administrator does to the
              infrastructure (dissolving, purging or creating a session, a new version, deleting a schema, accepting,
              assigning, excluding or readmitting computers, assigning a teacher, removing or entering the grant of the
              operator, forgetting the folders of the former version, installing an update). Returns "" for a change
              of the first tier, which the prompt of Windows alone confirms for an account that is no administrator.
    !*/
    std::string confirmation_sentence(const std::string& action, const json& requests, const json& status,
        language l);
}
}
}

#endif // ALBIREO_TRAINING_WINDOWS_MODEL_REQUESTS_H_
