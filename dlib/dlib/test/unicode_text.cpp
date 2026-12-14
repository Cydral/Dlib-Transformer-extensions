// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#include <dlib/unicode/unicode_text.h>
#include <string>

#include "tester.h"

namespace
{
    using namespace test;
    using namespace dlib;
    using namespace dlib::unicode_text;

    logger dlog("test.unicode_text");

    void test_code_points()
    {
        // "Été à Łódź €" in UTF-8, written with escapes.
        const std::string s = "\xC3\x89t\xC3\xA9 \xC3\xA0 \xC5\x81\xC3\xB3\x64\xC5\xBA \xE2\x82\xAC";
        std::size_t i = 0;
        DLIB_TEST(utf8_next(s, i) == 0xC9 && i == 2);
        DLIB_TEST(utf8_valid(s));
        std::string back;
        for (std::size_t k = 0; k < s.size();) utf8_append(back, utf8_next(s, k));
        DLIB_TEST(back == s);
        // A stray continuation byte, a truncated sequence and an overlong form give U+FFFD and advance by one byte.
        const std::string bad = "\x80" "a\xE2\x82" "\xC0\xAF";
        i = 0;
        DLIB_TEST(utf8_next(bad, i) == 0xFFFD && i == 1);
        DLIB_TEST(utf8_next(bad, i) == 'a');
        DLIB_TEST(utf8_next(bad, i) == 0xFFFD && i == 3);
        DLIB_TEST(!utf8_valid(bad) && utf8_valid("\xEF\xBF\xBD"));
        // The offsets of a text read for detection point into the original bytes.
        const utf8_text t("a\xC2\xA0" "b\xC2\xAD" "c", true);
        DLIB_TEST(t.size() == 4 && t.at(1) == ' ' && t.at(3) == 'c' && t.offsets[3] == 6 && t.offsets[4] == 7);
        DLIB_TEST(t.at(9) == 0 && t.before(0) == 0 && t.before(1) == 'a');
    }

    void test_letters_and_case()
    {
        DLIB_TEST(is_letter(0xE9) && is_letter(0x3B1) && is_letter(0x436) && is_letter(0x4E2D) && !is_letter(0xD7));
        DLIB_TEST(is_word_char('7') && !is_word_char('-') && is_space(0x202F) && is_line_break(0x2028));
        DLIB_TEST(is_apostrophe(0x2019) && is_hyphen(0x2011) && is_invisible_mark(0xAD));
        DLIB_TEST(to_lower(0xC9) == 0xE9 && to_upper(0x3C9) == 0x3A9 && to_lower(0x416) == 0x436);
        DLIB_TEST(to_upper(0xFF) == 0x178 && to_lower(0x130) == 'i' && is_lower(0xDF) && !is_upper(0xDF));
        DLIB_TEST(strip_accent(0xE7) == 'c' && strip_accent(0x15B) == 's' && strip_accent(0xD7) == 0xD7);
        DLIB_TEST(lowercase("\xC3\x89T\xC3\x89") == "\xC3\xA9t\xC3\xA9" && uppercase("\xC5\x82\xC3\xB3") ==
                  "\xC5\x81\xC3\x93");
        DLIB_TEST(titlecase("\xC3\xA9LODIE") == "\xC3\x89lodie");
        // The key of a lexicon: lower case, accents and ligatures folded, apostrophes unified, spaces reduced.
        DLIB_TEST(fold_key("  \xC5\x92uvre  d\xE2\x80\x99\xC3\x89l\xC3\xA9onore\xC2\xAD ") == "oeuvre d'eleonore");
    }

    void test_encodings()
    {
        const std::string text = "Caf\xC3\xA9 \xE2\x82\xAC 12 \xF0\x9F\x98\x80";
        text_encoding enc;
        // UTF-8, with and without its byte order mark.
        DLIB_TEST(decode_text(text, enc) == text && enc == text_encoding::utf8);
        DLIB_TEST(decode_text("\xEF\xBB\xBF" + text, enc) == text && enc == text_encoding::utf8_bom);
        DLIB_TEST(encode_text(text, text_encoding::utf8_bom) == "\xEF\xBB\xBF" + text);
        // UTF-16 in both orders, with or without byte order mark, a character beyond the BMP in a surrogate pair.
        for (text_encoding e : { text_encoding::utf16le, text_encoding::utf16be, text_encoding::utf16le_plain,
                                 text_encoding::utf16be_plain })
        {
            const std::string longer = text + " et la suite du texte";
            DLIB_TEST(decode_text(encode_text(longer, e), enc) == longer && enc == e);
        }
        DLIB_TEST(utf16_without_bom(std::string("a\0b\0c\0d\0", 8)) == 1 &&
                  utf16_without_bom(std::string("\0a\0b\0c\0d", 8)) == 2 && utf16_without_bom("abcdefgh") == 0);
        // Windows-1252: what is not UTF-8, every byte decoded; a character it cannot write becomes '?'.
        DLIB_TEST(decode_text("Caf\xE9 \x80 \x9C", enc) == "Caf\xC3\xA9 \xE2\x82\xAC \xC5\x93" &&
                  enc == text_encoding::cp1252);
        DLIB_TEST(encode_text("Caf\xC3\xA9 \xE2\x82\xAC", text_encoding::cp1252) == "Caf\xE9 \x80");
        DLIB_TEST(cp1252_writes("Caf\xC3\xA9 \xE2\x82\xAC") && !cp1252_writes("\xC5\x81\xC3\xB3\x64\xC5\xBA"));
        DLIB_TEST(encode_text("\xC5\x81" "a", text_encoding::cp1252) == "?a");
        DLIB_TEST(cp1252_to_unicode(0x80) == 0x20AC && cp1252_to_unicode(0x81) == 0x81 &&
                  unicode_to_cp1252(0x20AC) == 0x80 && unicode_to_cp1252(0x141) == -1);
        DLIB_TEST(std::string(text_encoding_name(text_encoding::utf16be_plain)) == "utf-16be-nobom" &&
                  std::string(text_encoding_name(text_encoding::cp1252)) == "windows-1252");
        // A final odd byte of UTF-16 becomes U+FFFD.
        DLIB_TEST(decode_text(std::string("\xFF\xFE" "a\0b", 5), enc) == "a\xEF\xBF\xBD" &&
                  enc == text_encoding::utf16le);
    }

    class test_unicode_text : public tester
    {
    public:
        test_unicode_text() : tester("test_unicode_text", "Runs tests on dlib/unicode/unicode_text.h.") {}

        void perform_test()
        {
            test_code_points();
            test_letters_and_case();
            test_encodings();
        }
    } a;
}
