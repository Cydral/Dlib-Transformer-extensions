// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

/*
    The layer of interface that Albireo, Pseudalis and this component share reads the language of the
    window to write numbers and sizes as that language does. Albireo gives it its table of texts; this
    component has its own, in windows/texts.inc, so it gives the layer the code of the language alone.
*/

#include <mutex>
#include <string>

namespace albireo
{
    namespace
    {
        std::mutex language_m;
        std::string language_code = "en";
    }

    void set_ui_language(const std::string& code)
    {
        std::lock_guard<std::mutex> lock(language_m);
        language_code = code;
    }

    std::string current_language()
    {
        std::lock_guard<std::mutex> lock(language_m);
        return language_code;
    }
}
