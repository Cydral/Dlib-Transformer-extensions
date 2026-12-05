// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_WINDOWS_MODEL_LAYOUT_H_
#define ALBIREO_TRAINING_WINDOWS_MODEL_LAYOUT_H_

#include <vector>

/*
    The pages of the window of the component, their rows and their actions, which the window of the icon and the
    window of Windows lay out alike: each row belongs to one page and to one card of that page, named by the key of
    its heading, and the requests read its value under its name (windows/model/requests.h).
*/

namespace albireo
{
namespace training
{
namespace window_model
{
    // The pages, in the order of the rail of the window.
    enum class page { state, workspace, resources, data, master, student, observation, settings };
    const int page_count = 8;

    // What a row holds: a text, a whole number, a choice in a list, folders or one folder, a file, or a switch whose
    // value is "yes" or "no".
    enum class row_kind { text, number, choice, folder, file, toggle };

    struct row_spec
    {
        page where;
        const char* label;              // its name: the key of its text, and of its value in a form
        const char* initial;            // its value before the service fills it
        row_kind kind = row_kind::text;
        const char* group = "";         // the key of the heading of the card it sits in
        const char* unit = "";          // the key of what a number counts, written after it; empty for none
        const char* values = "";        // the values of a list, separated by semicolons; empty for a list the service
                                        // fills
        bool single = false;            // a folder row that names one folder, not a list of them
    };

    struct action_spec
    {
        page where;
        const char* label;              // the action as requests_of() names it, and the key of the text of its button
    };

    // The rows of every page, in their order on their page.
    const std::vector<row_spec>& rows();

    // The actions of every page, in the order of their buttons.
    const std::vector<action_spec>& actions();

    // The key of the name of a page in the rail ("tab_state", ...), and of the sentence under its title.
    const char* page_key(page p);
    const char* page_note_key(page p);
}
}
}

#endif // ALBIREO_TRAINING_WINDOWS_MODEL_LAYOUT_H_
