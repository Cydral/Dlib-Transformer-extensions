// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_SCHEMA_H_
#define ALBIREO_TRAINING_CORE_SCHEMA_H_

#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../albireo/common/json.h"

/*
    The reading of a document that comes from outside the computer, a message of a master or of
    the relay, against a closed schema. Every member must be expected and of its type, every
    number within its bounds, every string within its length and, where the schema gives a list,
    one of its values. A member the schema does not know refuses the whole document: a message
    can carry nothing the program would not read, and so nothing it could act on unawares.
*/

namespace albireo
{
namespace training
{

    // A document that a schema refuses, with the path of the value at fault ("rules.languages[2]").
    class schema_error : public std::runtime_error
    {
    public:
        explicit schema_error(const std::string& what) : std::runtime_error(what) {}
    };

    /*!
        ensures
            - Parses text as strict JSON within the limits given, and requires the text to be the
              compact form json::dump() writes of what it holds: no space, no repeated member, no
              other writing of a number. Two programs therefore sign and compare the same bytes.
            - Throws schema_error otherwise.
    !*/
    json parse_canonical(const std::string& text, size_t max_bytes, size_t max_depth = 8,
        size_t max_values = 4096);

    class strict_object
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                A JSON object read member by member. Each accessor reads one member and checks
                it; done() then refuses the object when it holds a member no accessor read.
        !*/
    public:
        // Throws schema_error when value is no object or holds more than max_members members.
        strict_object(const json& value, const std::string& path, size_t max_members = 64);
        // The object keeps the address of value, which a temporary would leave behind.
        strict_object(json&& value, const std::string& path, size_t max_members = 64) = delete;

        bool has(const char* name) const;

        // A string of at most max_bytes bytes of valid UTF-8 without control characters.
        std::string text(const char* name, size_t max_bytes);
        std::string text(const char* name, size_t max_bytes, const std::string& fallback);

        // A string made of the characters of a set only (letters, digits and "-_.:" by default).
        std::string token(const char* name, size_t max_bytes, const char* extra = "-_.:");

        // A string of an even number of lower case hexadecimal digits, of exactly bytes bytes.
        std::string hex(const char* name, size_t bytes);

        // One of the values of allowed.
        std::string choice(const char* name, const std::vector<std::string>& allowed);
        std::string choice(const char* name, const std::vector<std::string>& allowed, const std::string& fallback);

        // Values of allowed, each once, at most allowed.size() of them.
        std::vector<std::string> choices(const char* name, const std::vector<std::string>& allowed);

        // An integer written without fraction, within [lo, hi].
        long long integer(const char* name, long long lo, long long hi);
        long long integer(const char* name, long long lo, long long hi, long long fallback);

        // A finite number within [lo, hi].
        double number(const char* name, double lo, double hi);
        double number(const char* name, double lo, double hi, double fallback);

        bool boolean(const char* name);
        bool boolean(const char* name, bool fallback);

        // A member that is itself an object, read the same way.
        strict_object object(const char* name, size_t max_members = 64);

        // A member that is an array of at most max_count elements.
        const json& array(const char* name, size_t max_count);

        // A member of any type, which the caller checks itself.
        const json& raw(const char* name);

        // Throws schema_error when the object holds a member no accessor read.
        void done() const;

        const std::string& path() const { return path_; }

    private:
        const json& member(const char* name);
        [[noreturn]] void fail(const char* name, const std::string& why) const;

        const json* value_;
        std::string path_;
        std::set<std::string> read_;
    };

    // Whether text is valid UTF-8 holding no control character other than the tab and line ends.
    bool clean_text(const std::string& text, bool allow_line_ends);

    /*
        Whether text is UTF-8 holding no NUL character, its other control characters kept: the rule of the text of a
        document, which a binary stream fails (0.19.0). The collector sets aside a text that fails it, and a student
        refuses a share of its master that holds one.
    */
    bool utf8_text(const std::string& text);

    // The text form of bytes: each NUL character and each byte outside UTF-8 written as U+FFFD, the rest as it is.
    std::string text_form(const std::string& bytes);

    // The tokenizer of a session carries at most this many bytes, as dlib::serialize() writes a dlib::bpe_tokenizer:
    // far more than the merges of the largest vocabulary of the architectures take, and few enough that a forged one
    // costs little to refuse. The schema of a message, the worker and the session of a round read this one bound.
    const long long max_session_tokenizer_bytes = 8LL << 20;

}
}

#endif // ALBIREO_TRAINING_CORE_SCHEMA_H_
