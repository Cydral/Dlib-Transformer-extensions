// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef DLIB_PRIVACY_UNICODE_TEXT_H_
#define DLIB_PRIVACY_UNICODE_TEXT_H_

/*
    The code point helpers and the encodings of text files that the detection and the
    pseudonymization read with, which dlib/unicode/unicode_text.h gives every program: their
    names in privacy_impl stay for the code written with them.
*/

#include "../unicode/unicode_text.h"

namespace dlib
{
    namespace privacy_impl
    {
        using unicode_text::utf8_next;
        using unicode_text::utf8_append;
        using unicode_text::utf8_valid;
        using unicode_text::is_invisible_mark;
        using unicode_text::utf8_text;
        using unicode_text::is_ascii_digit;
        using unicode_text::is_space;
        using unicode_text::is_line_break;
        using unicode_text::is_apostrophe;
        using unicode_text::is_hyphen;
        using unicode_text::is_letter;
        using unicode_text::is_word_char;
        using unicode_text::to_lower;
        using unicode_text::to_upper;
        using unicode_text::is_upper;
        using unicode_text::is_lower;
        using unicode_text::strip_accent;
        using unicode_text::lowercase;
        using unicode_text::uppercase;
        using unicode_text::titlecase;
        using unicode_text::fold_key;
        using unicode_text::text_encoding;
        using unicode_text::cp1252_to_unicode;
        using unicode_text::unicode_to_cp1252;
        using unicode_text::utf16_without_bom;
        using unicode_text::decode_text;
        using unicode_text::encode_text;
        using unicode_text::text_encoding_name;
        using unicode_text::cp1252_writes;
    }
}

#endif // DLIB_PRIVACY_UNICODE_TEXT_H_
