// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_WINDOWS_MODEL_SENTENCES_H_
#define ALBIREO_TRAINING_WINDOWS_MODEL_SENTENCES_H_

#include <string>
#include "../../../albireo/common/json.h"
#include "layout.h"
#include "requests.h"
#include "texts.h"

/*
    What the pages of the window say of the state of the service, in sentences of their language, which the
    window of Windows and the window of the icon show alike. A text is UTF-8, its lines ended by "\n"; nothing
    here reads a control, a file or the service, so that every sentence is tested on any system.
*/

namespace albireo
{
namespace training
{
namespace window_model
{
    // A reading with one decimal and its unit, the separator of the decimals the one of the language; "-" below 0.
    std::string reading(double v, const char* unit, language l);

    // Why a session or a subscription ended, in words where the window has them, as the service says it otherwise.
    std::string end_words(const std::string& reason, language l);

    // The name a teacher has in the catalog of the Albireo of this computer (albireo_models of the status), with its
    // publisher and its license, or its identifier when the catalog does not list it.
    std::string teacher_words(const std::string& model, const json& albireo_models);

    // The tasks of a generation (D30) as the language names them, separated by commas.
    std::string task_words(const json& tasks, language l);

    // The dialogues of the distillation of this computer and the generation under way or ended, empty without one.
    std::string distillation_text(const json& distillation, language l);

    // A schema of the pool of the master as its list names it: its name, its version, whether it is the default one,
    // and why its current session ended.
    std::string schema_line(const json& schema, language l);

    // A computer of the pool of the master as its list names it: its name, the start of its identity, where it
    // stands, its schema, its teacher and where its writing stands, its contribution, and a name another computer
    // gives too.
    std::string pool_line(const pool_entry& e, language l);

    /*!
        ensures
            - Returns the text of the page p from the status of the service in the language l, or the text
              "no_service" while the service does not answer (a null status) or answers without the state of the
              computation, as it does while it starts.
            - schema is the session of the schema chosen on the page of the master, the default one included, empty
              for the entry "new schema" or when nothing is chosen (shown_master() then shows the default one).
    !*/
    std::string page_text(page p, const json& status, const std::string& schema, language l);
}
}
}

#endif // ALBIREO_TRAINING_WINDOWS_MODEL_SENTENCES_H_
