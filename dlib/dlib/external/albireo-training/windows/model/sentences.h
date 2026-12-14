// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_WINDOWS_MODEL_SENTENCES_H_
#define ALBIREO_TRAINING_WINDOWS_MODEL_SENTENCES_H_

#include <string>
#include "../../../albireo/common/json.h"
#include "texts.h"

/*
    The words the window gives the values of the service, in the language of the window: why a session ended, a
    teacher as the catalog of Albireo names it, a schema, and why the service refused an action. A text is UTF-8;
    nothing here reads a control, a file or the service, so that every sentence is tested on any system.
*/

namespace albireo
{
namespace training
{
namespace window_model
{
    // Why a session or a subscription ended, in words where the window has them, as the service says it otherwise.
    std::string end_words(const std::string& reason, language l);

    // The name a teacher has in the catalog of the Albireo of this computer (albireo_models of the status), with its
    // publisher and its license, or its identifier when the catalog does not list it.
    std::string teacher_words(const std::string& model, const json& albireo_models);

    // A schema of the pool of the master as its list names it: its name, its version, whether it is the default one,
    // and why its current session ended.
    std::string schema_line(const json& schema, language l);

    /*!
        ensures
            - Returns the key of the text that says in plain words why the service, or the relay through it, refused an
              action, from the words of its error (0.9.0): the refusals of the first steps of an infrastructure (the
              grant of the operator, the infrastructure the relay serves, the master and its sessions, the component
              off, a work under way, a relay that does not answer). Returns "" for any other error, which the window
              says as a failure, the error as its detail.
    !*/
    std::string plain_refusal(const std::string& error);
}
}
}

#endif // ALBIREO_TRAINING_WINDOWS_MODEL_SENTENCES_H_
