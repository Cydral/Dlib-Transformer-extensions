// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#undef DLIB_UNICODE_TEXT_ABSTRACT_H_
#ifdef DLIB_UNICODE_TEXT_ABSTRACT_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace dlib
{
    namespace unicode_text
    {
        /*!
            WHAT THIS NAMESPACE PROVIDES
                The reading of UTF-8 text by code points, with the letters, the case and the
                word boundaries of the European scripts, and the encodings of text files: what
                the detection of personal data (dlib/privacy), the preparation of corpora
                (dlib/data_io) and the programs built on them share.

                Letters are those of Latin, Greek, Cyrillic, Armenian, Hebrew, Arabic, Devanagari,
                Thai, Hangul, Kana and the CJK ideographs. Case mapping is simple, one code point
                for one, and covers ASCII, Latin-1, Latin Extended-A and Additional, Greek and
                Cyrillic; the letters of the other scripts have no case.

            THREAD SAFETY
                Every function may be called from several threads at once.
        !*/

    // ------------------------------------------------------------------------------------
    // Code points of UTF-8 text

        char32_t utf8_next(
            const std::string& s,
            std::size_t& i
        );
        /*!
            requires
                - i < s.size()
            ensures
                - Decodes the code point that starts at byte i of s and moves i past it.
                - A malformed sequence (a stray continuation byte, a truncated or overlong
                  sequence, a surrogate, a value beyond U+10FFFF) gives U+FFFD and moves i by
                  one byte, so that decoding always advances.
        !*/

        void utf8_append(
            std::string& out,
            char32_t cp
        );
        /*!
            requires
                - cp <= 0x10FFFF
            ensures
                - Appends the UTF-8 encoding of cp to out.
        !*/

        bool utf8_valid(
            const std::string& s
        );
        /*!
            ensures
                - Returns true if s is well formed UTF-8 (U+FFFD written as such included).
        !*/

        bool is_invisible_mark(
            char32_t c
        );
        /*!
            ensures
                - Returns true for the zero width space and joiners, the word joiner, the byte
                  order mark and the soft hyphen.
        !*/

        struct utf8_text
        {
            /*!
                WHAT THIS OBJECT REPRESENTS
                    The code points of a UTF-8 string with the byte offset of each, and one
                    final offset equal to the length of the string in bytes: a reader works on
                    code points and reports byte spans of the original string through offsets.
            !*/
            std::vector<char32_t> cps;
            std::vector<std::size_t> offsets;

            explicit utf8_text(
                const std::string& s,
                bool for_detection = false
            );
            /*!
                ensures
                    - #cps holds the code points of s, #offsets the byte offset of each and
                      s.size() last.
                    - With for_detection, the typographic spaces (no-break, narrow no-break,
                      thin, figure...) read as ' ', the Unicode hyphens U+2010 to U+2012 as '-',
                      and the invisible marks are skipped, the offsets still pointing into s.
            !*/

            std::size_t size() const;
            /*!
                ensures
                    - Returns cps.size().
            !*/

            char32_t at(std::size_t i) const;
            /*!
                ensures
                    - Returns cps[i], or 0 when i >= size().
            !*/

            char32_t before(std::size_t i) const;
            /*!
                ensures
                    - Returns cps[i - 1], or 0 when i == 0 or i > size().
            !*/
        };

    // ------------------------------------------------------------------------------------
    // Classes of code points

        bool is_ascii_digit(char32_t c);   // '0' to '9'
        bool is_space(char32_t c);         // the Unicode white space, line breaks included
        bool is_line_break(char32_t c);    // \n, \r, \f, \v, U+2028 and U+2029
        bool is_apostrophe(char32_t c);    // ', U+2019 and U+02BC
        bool is_hyphen(char32_t c);        // -, U+2010 and U+2011
        bool is_letter(char32_t c);        // a letter of the scripts above, combining accents included
        bool is_word_char(char32_t c);     // is_letter(c) or is_ascii_digit(c)

    // ------------------------------------------------------------------------------------
    // Case and accents

        char32_t to_lower(char32_t c);
        char32_t to_upper(char32_t c);
        /*!
            ensures
                - Return the lower or the upper case of c, or c itself when it has none.
        !*/

        bool is_upper(char32_t c);
        /*!
            ensures
                - Returns to_lower(c) != c.
        !*/

        bool is_lower(char32_t c);
        /*!
            ensures
                - Returns true when to_upper(c) != c, and for the lower case letters without
                  upper case of a single code point (ß, ĸ, ŉ, ſ, final sigma).
        !*/

        char32_t strip_accent(char32_t c);
        /*!
            ensures
                - Returns the letter of Latin-1 or Latin Extended-A without its diacritic ('é'
                  gives 'e', 'Æ' gives 'A'), or c itself for any other code point, × and ÷
                  included.
        !*/

        std::string lowercase(const std::string& s);
        std::string uppercase(const std::string& s);
        /*!
            ensures
                - Return s with to_lower() or to_upper() applied to each code point.
        !*/

        std::string titlecase(const std::string& s);
        /*!
            ensures
                - Returns s with its first letter in upper case and every other code point in
                  lower case.
        !*/

        std::string fold_key(const std::string& s);
        /*!
            ensures
                - Returns the key of s for the lookup of a lexicon: lower case, the accents of
                  Latin letters removed, œ and æ written oe and ae, the typographic apostrophes
                  and hyphens written ' and -, the invisible marks dropped, and the runs of
                  spaces reduced to one, none at the ends.
        !*/

    // ------------------------------------------------------------------------------------
    // Encodings of text files

        enum class text_encoding
        {
            utf8,           // UTF-8 without byte order mark
            utf8_bom,       // UTF-8 with its byte order mark
            utf16le,        // UTF-16, little endian, with its byte order mark
            utf16be,        // UTF-16, big endian, with its byte order mark
            utf16le_plain,  // UTF-16, little endian, without byte order mark
            utf16be_plain,  // UTF-16, big endian, without byte order mark
            cp1252          // Windows-1252
        };

        std::uint32_t cp1252_to_unicode(unsigned char c);
        /*!
            ensures
                - Returns the code point of the byte c of Windows-1252; the five bytes that
                  Windows-1252 leaves undefined (0x81, 0x8D, 0x8F, 0x90, 0x9D) give the C1
                  control of the same value.
        !*/

        int unicode_to_cp1252(std::uint32_t cp);
        /*!
            ensures
                - Returns the byte of Windows-1252 that writes cp, or -1 when it writes none.
        !*/

        int utf16_without_bom(const std::string& bytes);
        /*!
            ensures
                - Returns 1 when the first 4096 bytes of bytes read as UTF-16 little endian
                  without byte order mark, 2 as UTF-16 big endian, 0 otherwise: one byte of each
                  pair mostly zero and the other almost never, over 8 bytes at least.
        !*/

        std::string decode_text(
            const std::string& bytes,
            text_encoding& encoding
        );
        /*!
            ensures
                - Returns the text of the file bytes in UTF-8, and its encoding in #encoding, so
                  that encode_text() writes it back the same way.
                - A byte order mark decides UTF-8 or UTF-16; without one, UTF-16 is recognized
                  by its zero bytes (utf16_without_bom()), valid UTF-8 is taken as UTF-8, and
                  anything else as Windows-1252, which decodes every byte.
                - An unpaired surrogate or a final odd byte of UTF-16 becomes U+FFFD.
        !*/

        std::string encode_text(
            const std::string& utf8,
            text_encoding encoding
        );
        /*!
            requires
                - utf8 is UTF-8.
            ensures
                - Returns utf8 written in encoding, with the byte order mark that the encoding
                  names; a character that Windows-1252 cannot write becomes '?'
                  (cp1252_writes() tells it beforehand).
        !*/

        const char* text_encoding_name(text_encoding encoding);
        /*!
            ensures
                - Returns "utf-8", "utf-8-bom", "utf-16le", "utf-16be", "utf-16le-nobom",
                  "utf-16be-nobom" or "windows-1252".
        !*/

        bool cp1252_writes(const std::string& utf8);
        /*!
            ensures
                - Returns true if Windows-1252 writes every character of the UTF-8 text utf8.
        !*/

    // ------------------------------------------------------------------------------------

    }
}

#endif // DLIB_UNICODE_TEXT_ABSTRACT_H_
