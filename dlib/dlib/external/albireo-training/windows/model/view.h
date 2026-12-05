// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_WINDOWS_MODEL_VIEW_H_
#define ALBIREO_TRAINING_WINDOWS_MODEL_VIEW_H_

#include <map>
#include <string>
#include "../../../albireo/common/json.h"
#include "layout.h"
#include "texts.h"

/*
    What the window of the component shows, as the JSON its page script renders: the layout in a language, which the
    window sends once with every text the script names, and the state of the service, which it sends again whenever
    it changes. Every sentence of the state is written here in the language of the window, so that the script holds
    no text and the tests read what the window shows on any system; nothing here reads a control, a file or the
    service.
*/

namespace albireo
{
namespace training
{
namespace window_model
{
    // What the window chose that changes its state: the schema the pages of the master show and act on (its session;
    // empty for the entry of a new schema or before any choice), and whether the window runs with the rights of an
    // administrator.
    struct view_choices
    {
        std::string schema;
        bool administrator = false;
    };

    /*!
        ensures
            - Returns the layout of the window in the language l: "sections" (each with its name, its note, its icon
              and the names of its pages), "pages" (each with its tab, its section, whether it belongs to the master,
              its cards with their kind, heading, icon, rows and actions, and the actions of its bar), "rows" (label,
              hint, kind, unit, initial value, the lines of a fixed list, single folder), "actions" (label, style,
              who may run it, the question it asks first), "texts" (every text of the table in l), "language",
              "new_schema" (the value of the entry of a new schema in the list of the schemas), and the version and
              addresses of the component.
    !*/
    json layout_json(language l);

    /*!
        ensures
            - Returns the state of the window from status, the last answer of the service (null while it does not
              answer), in the language l: "service" (whether it answered with the state of the computation), "leads",
              "administrator", "hero", "cards" (the facts of each card by its key), "gauges", "events", "pool",
              "graph", "loss", "generation", "families", "values" (what the service gives each row), "lists" (the
              lines of the lists the service fills, with the value of each), "actions" (the actions that apply to the
              state, the others shown disabled or hidden), "folders_known" (whether the page of the data read the
              folders of the policy, which a saving sends back), and "protection_read" (the level the policy holds).
              The window adds "policy_read", the fingerprint of the policy the page read.
    !*/
    json state_json(const json& status, const view_choices& choices, language l);

    /*!
        ensures
            - Returns the settings of the resources a saving sends (request "resources"): the rows of the page of the
              activity in fields, over the settings the status gives in current, each row in the unit it shows
              (percents, kilobytes a second) and the settings in theirs.
            - A row out of the bounds the service holds, or a margin of resumption of the card that does not exceed
              its margin of pause, returns null and sets row to its label; row is empty otherwise.
    !*/
    json resources_of(const std::map<std::string, std::string>& fields, const json& current, std::string& row);
}
}
}

#endif // ALBIREO_TRAINING_WINDOWS_MODEL_VIEW_H_
