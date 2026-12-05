// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_WINDOWS_MODEL_LISTS_H_
#define ALBIREO_TRAINING_WINDOWS_MODEL_LISTS_H_

#include <map>
#include <string>
#include <vector>
#include "../../../albireo/common/json.h"
#include "requests.h"
#include "texts.h"

/*
    What the rows of the pages hold from the status of the service: the lines of the lists the service fills (the
    architectures, the schemas of the pool, the computers of the pool, the teachers of a schema, the models of
    Albireo, the levels of protection) with the value each line stands for, and the values of the rows of the
    policy. The window of the icon and the window of Windows fill their rows from them; nothing here reads a
    control, a file or the service.
*/

namespace albireo
{
namespace training
{
namespace window_model
{
    // A list row as a window fills it: the lines it shows and, for each, the value it stands for.
    struct choice_list
    {
        std::vector<std::string> lines;
        std::vector<std::string> values;

        // The line that stands for value, -1 when none does.
        int index_of(const std::string& value) const;
    };

    // The architectures the service holds (roles.architectures), each a line of its own name; empty when the
    // service gives none, which leaves the list as it was.
    choice_list architecture_list(const json& architectures);

    // The schemas of the pool, the default one first (schema_line()), each standing for its session, then the
    // entry of a new schema, which stands for an empty value.
    choice_list schema_list(const json& roles, language l);

    // The computers of the pool in their order (pool_of(), pool_line()), each standing for its identity.
    choice_list pool_list(const std::vector<pool_entry>& pool, language l);

    // The teachers of the schema shown, for the assignment of a member: the draw first, standing for "-1", then each
    // teacher by its rank from 1 and its name in the catalog of Albireo, standing for its rank from 0.
    choice_list teacher_list(const json& roles, const std::string& schema, const json& albireo_models, language l);

    // The generative models of Albireo (albireo_models of the status), each standing for its identifier, with
    // whether Albireo holds it or downloads it and whether it serves it; the teachers of a distillation come from
    // there. Empty when the status gives no list.
    choice_list teacher_pick_list(const json& albireo_models, language l);

    // The models that Albireo holds, which a session of adapters fine-tunes, after the line "-" for none.
    choice_list base_model_list(const json& albireo_models);

    /*!
        ensures
            - Returns the levels of protection of the documents in words (core/policy.h), each standing for its
              rank, and, when the floor of noise and the bound of the budget of the policy are those of no level,
              a last line of these own values, standing for "own".
            - level receives the line of the policy: its level, or the line of its own values.
    !*/
    choice_list protection_list(double noise_floor, double max_epsilon, language l, int& level);

    /*!
        ensures
            - Returns the values of the rows of the page of the data from the policy of the computer: its lists
              joined by "; ", its switches as "yes" or "no", its numbers in digits; empty when the status gives no
              policy.
            - The folders are given only when the policy holds them, which the service gives to the accounts of
              administrators alone; folders_known says so.
    !*/
    std::map<std::string, std::string> policy_values(const json& policy, bool& folders_known);
}
}
}

#endif // ALBIREO_TRAINING_WINDOWS_MODEL_LISTS_H_
