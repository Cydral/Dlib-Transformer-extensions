// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_DIALOGUE_H_
#define ALBIREO_TRAINING_DIALOGUE_H_

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "schema.h"

/*
    The dialogues of a corpus: the questions and answers a session learns in the template of the
    Cygnus models of the library, <question><text>...</text><answer><text>...</text>, each turn
    behind its role and its text between the marks of a text. A dialogue travels as a document of
    the corpus: each turn behind the record separator (0x1E), its role apart from its text by the
    unit separator (0x1F). The worker turns these marks into the special tokens of the tokenizer of
    the session, and keeps their bytes for a tokenizer of bytes.

    An answer a teacher wrote may carry the probabilities the teacher gives it (0.17.0): a part of
    role "scores" right after it, the bytes each token of the teacher writes and the log of its
    probability, in base64 (encode_teacher_scores()). The worker aligns them with the tokens of the
    session for a distillation on probabilities; the tokenizer of the session never reads them.
*/

namespace albireo
{
namespace training
{
    struct dialogue_turn
    {
        std::string role;   // "question" or "answer"
        std::string text;   // UTF-8, without the two separators
        // Of an answer: the probabilities its teacher gives it (encode_teacher_scores()), empty for none (0.17.0).
        std::string scores;
    };

    const char dialogue_record = '\x1e';
    const char dialogue_unit = '\x1f';

    // Whether a text may be the text of a turn: not empty, without the two separators, and text (utf8_text(), 0.19.0).
    inline bool dialogue_text(const std::string& text)
    {
        return !text.empty() && text.find(dialogue_record) == std::string::npos &&
               text.find(dialogue_unit) == std::string::npos && utf8_text(text);
    }

    namespace dialogue_detail
    {
        inline const char* base64_alphabet()
        {
            return "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        }

        // The value of a character of base64, -1 for any other.
        inline int base64_value(char c)
        {
            if (c >= 'A' && c <= 'Z') return c - 'A';
            if (c >= 'a' && c <= 'z') return c - 'a' + 26;
            if (c >= '0' && c <= '9') return c - '0' + 52;
            if (c == '+') return 62;
            if (c == '/') return 63;
            return -1;
        }

        /*
            Overwrites a copy of the text of a dialogue before it goes, through a pointer the compiler keeps, as
            wipe_text() of keys.h does without the header of its cryptography.
        */
        inline void wipe(std::string& s)
        {
            if (!s.empty())
            {
                volatile char* p = &s[0];
                for (size_t i = 0; i < s.size(); ++i)
                    p[i] = 0;
            }
            s.clear();
        }

        inline void wipe(std::vector<dialogue_turn>& turns)
        {
            for (dialogue_turn& t : turns)
                wipe(t.text);
            turns.clear();
        }
    }

    /*
        The probabilities a teacher gives a text (0.17.0): for each of its tokens, the bytes of the text it writes,
        from 1 to 65535, then the natural log of its probability after the tokens before it, 6 bytes a token in little
        endian, in base64 with its padding. Empty when the lists differ in size, hold no token or a value out of those
        bounds, or more tokens than max_scored_tokens.
    */
    const size_t max_scored_tokens = 1u << 20;

    inline std::string encode_teacher_scores(const std::vector<int>& bytes, const std::vector<float>& log_probs)
    {
        if (bytes.empty() || bytes.size() != log_probs.size() || bytes.size() > max_scored_tokens)
            return std::string();
        std::string raw;
        raw.reserve(bytes.size() * 6);
        for (size_t k = 0; k < bytes.size(); ++k)
        {
            const float lp = log_probs[k];
            if (bytes[k] < 1 || bytes[k] > 65535 || !(lp <= 0.0f && lp > -1e30f))
                return std::string();
            raw += static_cast<char>(bytes[k] & 0xff);
            raw += static_cast<char>((bytes[k] >> 8) & 0xff);
            uint32_t bits = 0;
            std::memcpy(&bits, &lp, 4);
            for (int b = 0; b < 4; ++b)
                raw += static_cast<char>((bits >> (8 * b)) & 0xff);
        }
        const char* a = dialogue_detail::base64_alphabet();
        std::string out;
        out.reserve((raw.size() + 2) / 3 * 4);
        for (size_t i = 0; i < raw.size(); i += 3)
        {
            const uint32_t n = (static_cast<uint32_t>(static_cast<unsigned char>(raw[i])) << 16) |
                (i + 1 < raw.size() ? static_cast<uint32_t>(static_cast<unsigned char>(raw[i + 1])) << 8 : 0u) |
                (i + 2 < raw.size() ? static_cast<uint32_t>(static_cast<unsigned char>(raw[i + 2])) : 0u);
            out += a[(n >> 18) & 63];
            out += a[(n >> 12) & 63];
            out += i + 1 < raw.size() ? a[(n >> 6) & 63] : '=';
            out += i + 2 < raw.size() ? a[n & 63] : '=';
        }
        return out;
    }

    /*
        Reads what encode_teacher_scores() wrote; false for anything else, base64 out of its alphabet or its padding,
        a size that is no whole number of tokens, a token of no byte or a log probability that is not finite or
        above 0, and more than max_scored_tokens tokens. The scores come from the documents of a session, which a
        computer reads from its own store or from the data of its master: every value is checked.
    */
    inline bool decode_teacher_scores(const std::string& text, std::vector<int>& bytes, std::vector<float>& log_probs)
    {
        bytes.clear();
        log_probs.clear();
        if (text.empty() || text.size() % 4 != 0 || text.size() / 4 * 3 > max_scored_tokens * 6 + 2)
            return false;
        std::string raw;
        raw.reserve(text.size() / 4 * 3);
        for (size_t i = 0; i < text.size(); i += 4)
        {
            const bool last = i + 4 == text.size();
            const int pad = (text[i + 3] == '=' ? 1 : 0) + (text[i + 2] == '=' ? 1 : 0);
            if ((pad > 0 && !last) || (pad == 1 && text[i + 2] == '='))
                return false;
            int v[4];
            for (int k = 0; k < 4; ++k)
            {
                v[k] = k >= 4 - pad ? 0 : dialogue_detail::base64_value(text[i + static_cast<size_t>(k)]);
                if (v[k] < 0)
                    return false;
            }
            const uint32_t n = (static_cast<uint32_t>(v[0]) << 18) | (static_cast<uint32_t>(v[1]) << 12) |
                (static_cast<uint32_t>(v[2]) << 6) | static_cast<uint32_t>(v[3]);
            raw += static_cast<char>((n >> 16) & 0xff);
            if (pad < 2)
                raw += static_cast<char>((n >> 8) & 0xff);
            if (pad < 1)
                raw += static_cast<char>(n & 0xff);
        }
        if (raw.empty() || raw.size() % 6 != 0 || raw.size() / 6 > max_scored_tokens)
            return false;
        const size_t count = raw.size() / 6;
        bytes.reserve(count);
        log_probs.reserve(count);
        for (size_t k = 0; k < count; ++k)
        {
            const unsigned char* p = reinterpret_cast<const unsigned char*>(raw.data()) + 6 * k;
            const int b = static_cast<int>(p[0]) | (static_cast<int>(p[1]) << 8);
            uint32_t bits = 0;
            for (int j = 0; j < 4; ++j)
                bits |= static_cast<uint32_t>(p[2 + j]) << (8 * j);
            float lp = 0;
            std::memcpy(&lp, &bits, 4);
            if (b < 1 || !(lp <= 0.0f && lp > -1e30f))
            {
                bytes.clear();
                log_probs.clear();
                return false;
            }
            bytes.push_back(b);
            log_probs.push_back(lp);
        }
        return true;
    }

    // Whether a text may be the scores of an answer: base64 without the two separators.
    inline bool dialogue_scores(const std::string& text)
    {
        if (text.empty() || text.size() % 4 != 0)
            return false;
        for (char c : text)
            if (c != '=' && dialogue_detail::base64_value(c) < 0)
                return false;
        return true;
    }

    /*
        The document of a dialogue; empty when a turn is out of form or the roles do not alternate from a question. The
        scores of an answer follow it in a part of their own; a question carries none.
    */
    inline std::string encode_dialogue(const std::vector<dialogue_turn>& turns)
    {
        // Reserved whole, so that no copy of the dialogue is left behind as it grows.
        size_t size = 0;
        for (const dialogue_turn& t : turns)
            size += t.text.size() + 10 + (t.scores.empty() ? 0 : t.scores.size() + 8);
        std::string out;
        out.reserve(size);
        // A turn out of form leaves nothing behind: what the document held so far is wiped.
        const auto out_of_form = [&out] {
            dialogue_detail::wipe(out);
            return std::string();
        };
        for (size_t i = 0; i < turns.size(); ++i)
        {
            const char* role = i % 2 == 0 ? "question" : "answer";
            if (turns[i].role != role || !dialogue_text(turns[i].text))
                return out_of_form();
            out += dialogue_record;
            out += role;
            out += dialogue_unit;
            out += turns[i].text;
            if (!turns[i].scores.empty())
            {
                if (i % 2 == 0 || !dialogue_scores(turns[i].scores))
                    return out_of_form();
                out += dialogue_record;
                out += "scores";
                out += dialogue_unit;
                out += turns[i].scores;
            }
        }
        return out;
    }

    /*
        The turns of a dialogue document; false for a document that is no dialogue or is out of form, which is then
        read as a plain text, the turns then left empty. A part of scores goes with the answer before it. The texts
        are read in place: the turns hold the only copies, which a document out of form leaves wiped.
    */
    inline bool decode_dialogue(const std::string& document, std::vector<dialogue_turn>& turns)
    {
        dialogue_detail::wipe(turns);
        if (document.empty() || document[0] != dialogue_record)
            return false;
        const auto out_of_form = [&turns] {
            dialogue_detail::wipe(turns);
            return false;
        };
        const auto named = [&document](size_t at, size_t size, const char* role) {
            return size == std::strlen(role) && document.compare(at, size, role) == 0;
        };
        size_t at = 1;
        while (at <= document.size())
        {
            const size_t end = std::min(document.find(dialogue_record, at), document.size());
            const size_t unit = document.find(dialogue_unit, at);
            if (unit == std::string::npos || unit >= end)
                return out_of_form();
            if (named(at, unit - at, "scores"))
            {
                if (turns.empty() || turns.back().role != "answer" || !turns.back().scores.empty())
                    return out_of_form();
                turns.back().scores.assign(document, unit + 1, end - unit - 1);
                if (!dialogue_scores(turns.back().scores))
                    return out_of_form();
                at = end + 1;
                continue;
            }
            const char* expected = turns.size() % 2 == 0 ? "question" : "answer";
            if (!named(at, unit - at, expected))
                return out_of_form();
            turns.emplace_back();
            turns.back().role = expected;
            turns.back().text.assign(document, unit + 1, end - unit - 1);
            if (!dialogue_text(turns.back().text))
                return out_of_form();
            at = end + 1;
        }
        return !turns.empty();
    }

    /*
        Whether a document holds a part of scores, the mark of the role "scores" being found in it: what a member of an
        earlier release would read as plain text (0.17.0).
    */
    inline bool carries_scores(const std::string& document)
    {
        static const std::string mark = std::string(1, dialogue_record) + "scores" + dialogue_unit;
        return !document.empty() && document[0] == dialogue_record && document.find(mark) != std::string::npos;
    }

    // The document of a dialogue without the scores of its answers, the same document when it carries none (0.17.0).
    inline std::string without_scores(const std::string& document)
    {
        std::vector<dialogue_turn> turns;
        if (!carries_scores(document) || !decode_dialogue(document, turns))
            return document;
        for (dialogue_turn& t : turns)
            t.scores.clear();
        std::string out = encode_dialogue(turns);
        dialogue_detail::wipe(turns);
        return out;
    }

    /*
        A pair of preference (D18): a question, the answer a judge chose and one it set aside, each behind its role,
        "question", "chosen" or "rejected", in the marks of a dialogue. Kept apart from the dialogues a session
        learns, in a store of its own: decode_dialogue() refuses it. Empty when a text is out of form.
    */
    inline std::string encode_preference(const std::string& question, const std::string& chosen,
        const std::string& rejected)
    {
        if (!dialogue_text(question) || !dialogue_text(chosen) || !dialogue_text(rejected))
            return std::string();
        // Written in place, its length known first, so that no copy of a text is left behind in freed memory.
        std::string out;
        out.reserve(question.size() + chosen.size() + rejected.size() + 32);
        const std::string* texts[3] = {&question, &chosen, &rejected};
        const char* const roles[3] = {"question", "chosen", "rejected"};
        for (int k = 0; k < 3; ++k)
        {
            out += dialogue_record;
            out += roles[k];
            out += dialogue_unit;
            out += *texts[k];
        }
        return out;
    }

    // The three texts of a pair of preference; false for a document out of that form.
    inline bool decode_preference(const std::string& document, std::string& question, std::string& chosen,
        std::string& rejected)
    {
        const char* const roles[3] = {"question", "chosen", "rejected"};
        std::string* texts[3] = {&question, &chosen, &rejected};
        size_t at = 0;
        for (int k = 0; k < 3; ++k)
        {
            if (at >= document.size() || document[at] != dialogue_record)
                return false;
            const size_t end = std::min(document.find(dialogue_record, at + 1), document.size());
            const std::string part = document.substr(at + 1, end - at - 1);
            const size_t unit = part.find(dialogue_unit);
            if (unit == std::string::npos || part.substr(0, unit) != roles[k] || !dialogue_text(part.substr(unit + 1)))
                return false;
            *texts[k] = part.substr(unit + 1);
            at = end;
        }
        return at == document.size();
    }

    // The text of a document without the marks of a dialogue, one turn per line: what a tokenizer learns from.
    inline std::string plain_text(const std::string& document)
    {
        std::vector<dialogue_turn> turns;
        if (!decode_dialogue(document, turns))
            return document;
        std::string out;
        for (const dialogue_turn& t : turns)
        {
            out += t.text;
            out += '\n';
        }
        return out;
    }
}
}

#endif // ALBIREO_TRAINING_DIALOGUE_H_
