// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_WINDOWS_MODEL_SENTENCES_H_
#define ALBIREO_TRAINING_WINDOWS_MODEL_SENTENCES_H_

#include <string>
#include "../../../albireo/common/json.h"
#include "texts.h"

/*
    The words the window gives the values of the service, in the language of the window: why a session ended, a
    teacher as the catalog of Albireo names it, and a schema. A text is UTF-8; nothing here reads a control, a file
    or the service, so that every sentence is tested on any system.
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
}
}
}

#endif // ALBIREO_TRAINING_WINDOWS_MODEL_SENTENCES_H_
