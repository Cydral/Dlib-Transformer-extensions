// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_WINDOWS_MODEL_TEXTS_H_
#define ALBIREO_TRAINING_WINDOWS_MODEL_TEXTS_H_

#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

/*
    The texts of the windows of the component in their five languages (windows/texts.inc), which the window of
    Windows and the window of the icon share: English, French, German, Italian and Spanish, in UTF-8. A text names
    its values by marks ({v}, {t}, ...), which say() replaces in one pass.
*/

namespace albireo
{
namespace training
{
namespace window_model
{
    enum class language { english = 0, french = 1, german = 2, italian = 3, spanish = 4 };

    // The language of a code ("en", "fr", "de", "it", "es", a region after it ignored), English for any other.
    language language_of_code(const std::string& code);

    // The code of a language: "en", "fr", "de", "it" or "es".
    const char* code_of(language l);

    // The text of key in the language l, its English text when the language has none, and key itself when the
    // table holds no such text.
    std::string text(const std::string& key, language l);

    // Whether the table holds a text of key in the language l itself, without falling back on English.
    bool translated(const std::string& key, language l);

    /*!
        ensures
            - Returns the text of key in l with each mark replaced by its value, in one pass: a value that holds a
              mark stays as it is.
    !*/
    std::string say(const std::string& key, language l,
        std::initializer_list<std::pair<const char*, std::string>> values);

    // The colon that ends a label: ": ", or " : " in French, whose typography puts a space before a colon.
    const char* colon(language l);

    // The text of key as the label of a value, followed by colon(l).
    std::string label(const std::string& key, language l);

    // The keys of the table, for the tests that check that every text has its five languages.
    std::vector<std::string> text_keys();

    // A number with the decimals given, its separator the one of the language: a point in English, a comma otherwise.
    std::string decimal(double v, int decimals, language l);
}
}
}

#endif // ALBIREO_TRAINING_WINDOWS_MODEL_TEXTS_H_
