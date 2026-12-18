// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_STAGED_H_
#define ALBIREO_TRAINING_CORE_STAGED_H_

#include <cstddef>
#include <map>
#include <set>
#include <string>
#include "../../albireo/common/json.h"
#include "../../albireo/host/crypto.h"

/*
    The changes of the window that an administrator confirms (D20): which actions they are, what requests each sends,
    and what a request of settings names as the settings it was built over. The service stages them, the elevated
    program of the component confirms them, and the portable model of the window builds their requests, which
    test_window_model checks against this table.
*/

namespace albireo
{
namespace training
{
    struct staged_action
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                An action of the window that an administrator confirms: the types of the requests the window builds
                for it (window_model::requests_of()) and how many of them it sends at most.
        !*/
        std::set<std::string> types;
        size_t most = 1;
    };

    /*!
        ensures
            - Returns the actions of the window that an administrator confirms, by their label: the service stages no
              other action, nor a request of another type or beyond the count of its action, and the elevated
              program that confirms a change declines any other. "save_folders" is staged only when an import folder
              needs that consent, the folders of an account being saved without it otherwise.
    !*/
    inline const std::map<std::string, staged_action>& staged_actions()
    {
        static const std::map<std::string, staged_action> actions = {
            {"accept", {{"master_accept"}, 64}},
            {"apply_update", {{"update_apply"}, 1}},
            {"assign", {{"master_assign", "master_accept"}, 64}},
            {"assign_teacher", {{"master_teacher"}, 1}},
            {"clear_generation", {{"distillation_clear"}, 1}},
            {"collection_start", {{"collection"}, 1}},
            {"collection_stop", {{"collection"}, 1}},
            {"create", {{"master_create"}, 1}},
            {"destroy_schema", {{"master_destroy"}, 1}},
            {"disable", {{"enable"}, 1}},
            {"dissolve", {{"master_dissolve"}, 1}},
            {"download_update", {{"update_download"}, 1}},
            {"enable", {{"enable"}, 1}},
            {"exclude", {{"master_exclude"}, 64}},
            {"export", {{"master_export"}, 1}},
            {"follow", {{"master_pin"}, 1}},
            {"forget_former", {{"former_folders_clear"}, 1}},
            {"generate", {{"distillation_start"}, 1}},
            {"give_configuration", {{"managed_save"}, 1}},
            {"join", {{"student_join"}, 1}},
            {"lead", {{"master_become"}, 1}},
            {"leave", {{"student_leave"}, 1}},
            {"new_version", {{"master_version"}, 1}},
            {"pause", {{"master_pause"}, 1}},
            {"purge", {{"master_purge"}, 1}},
            {"purge_datasets", {{"student_datasets_purge"}, 1}},
            {"purge_journal", {{"journal_purge"}, 1}},
            {"readmit", {{"master_readmit"}, 64}},
            {"relinquish", {{"master_relinquish"}, 1}},
            {"remove_grant", {{"relay"}, 1}},
            {"resume", {{"master_resume"}, 1}},
            {"save", {{"relay"}, 1}},
            {"save_computer", {{"student_computer"}, 1}},
            {"save_folders", {{"account_folders"}, 1}},
            {"save_managed_follow", {{"managed_follow"}, 1}},
            {"save_policy", {{"policy"}, 1}},
            {"save_resources", {{"resources"}, 1}},
            {"selftest", {{"selftest"}, 1}},
            {"show_key", {{"master_key"}, 1}},
            {"stop_generation", {{"distillation_stop"}, 1}},
            {"student_setup", {{"master_student_setup"}, 1}},
        };
        return actions;
    }

    /*!
        ensures
            - Returns whether the values of request fit its action, beyond its type, for the actions that share a type
              of request: "enable" turns the component on and "disable" turns it off, "collection_start" starts the
              collection of the documents and "collection_stop" stops it (0.11.0), "remove_grant" removes the grant
              of the relay at the address the service holds (relay_url) and changes nothing else, "save" never
              removes the grant, and "give_configuration" gives no folders (0.14.0), which would be those of the
              administrator who confirms it. why says what does not fit.
    !*/
    inline bool staged_values_fit(const std::string& action, const json& request, const std::string& relay_url,
        std::string& why)
    {
        why.clear();
        if (action == "enable" || action == "disable")
        {
            if (!request["on"].is_bool() || request["on"].as_bool() != (action == "enable"))
                why = "request.on: " + std::string(action == "enable" ? "true" : "false") + " expected for " + action;
        }
        else if (action == "collection_start" || action == "collection_stop")
        {
            if (!request["run"].is_bool() || request["run"].as_bool() != (action == "collection_start"))
                why = "request.run: " + std::string(action == "collection_start" ? "true" : "false") +
                    " expected for " + action;
        }
        else if (action == "remove_grant")
        {
            const json& r = request["settings"];
            if (!r.is_object() || r.items().size() != 2 || !r["grant"].is_string() || !r["grant"].as_string().empty() ||
                    !r["url"].is_string() || r["url"].as_string() != relay_url)
                why = "request.settings: the address the service holds and an empty grant expected for remove_grant";
        }
        else if (action == "save")
        {
            const json& r = request["settings"];
            if (r.is_object() && r.contains("grant") && r["grant"].is_string() && r["grant"].as_string().empty())
                why = "request.settings.grant: a grant removed by remove_grant alone";
        }
        else if (action == "give_configuration")
        {
            /*
                The folders a configuration gives are those of the account that sends it (0.14.0): sent by the
                elevated program, they would be those of the administrator who confirms it.
            */
            for (const json& part : request["parts"].elements())
                if (part.is_string() && part.as_string() == "folders")
                    why = "request.parts: the folders are given from the window of an administrator, whose own "
                        "they are";
        }
        return why.empty();
    }

    /*!
        ensures
            - Returns what a request of the policy or of the resources names as the settings it was built over
              ("base"): the SHA-256 of those settings as the status gives them, without their member "enabled", which
              the status takes from the switch of the component. The service refuses the request when its settings
              changed since, which an administrator confirming it late would otherwise undo unseen.
    !*/
    inline std::string settings_base(json settings)
    {
        if (settings.is_object())
            settings.erase("enabled");
        return sha256_hex(settings.dump());
    }
}
}

#endif // ALBIREO_TRAINING_CORE_STAGED_H_
