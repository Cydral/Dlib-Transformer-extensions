// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_DIALOGUE_H_
#define ALBIREO_TRAINING_DIALOGUE_H_

#include <algorithm>
#include <string>
#include <vector>

/*
    The dialogues of a corpus: the questions and answers a session learns in the template of the
    Cygnus models of the library, <question><text>...</text><answer><text>...</text>, each turn
    behind its role and its text between the marks of a text. A dialogue travels as a document of
    the corpus: each turn behind the record separator (0x1E), its role apart from its text by the
    unit separator (0x1F). The worker turns these marks into the special tokens of the tokenizer of
    the session, and keeps their bytes for a tokenizer of bytes.
*/

namespace albireo
{
namespace training
{
    struct dialogue_turn
    {
        std::string role;   // "question" or "answer"
        std::string text;   // UTF-8, without the two separators
    };

    const char dialogue_record = '\x1e';
    const char dialogue_unit = '\x1f';

    // Whether a text may be the text of a turn: not empty, without the two separators.
    inline bool dialogue_text(const std::string& text)
    {
        return !text.empty() && text.find(dialogue_record) == std::string::npos &&
               text.find(dialogue_unit) == std::string::npos;
    }

    // The document of a dialogue; empty when a turn is out of form or the roles do not alternate from a question.
    inline std::string encode_dialogue(const std::vector<dialogue_turn>& turns)
    {
        std::string out;
        for (size_t i = 0; i < turns.size(); ++i)
        {
            const char* role = i % 2 == 0 ? "question" : "answer";
            if (turns[i].role != role || !dialogue_text(turns[i].text))
                return std::string();
            out += dialogue_record;
            out += role;
            out += dialogue_unit;
            out += turns[i].text;
        }
        return out;
    }

    // The turns of a dialogue document; false for a document that is no dialogue or is out of form, which is then
    // read as a plain text.
    inline bool decode_dialogue(const std::string& document, std::vector<dialogue_turn>& turns)
    {
        turns.clear();
        if (document.empty() || document[0] != dialogue_record)
            return false;
        size_t at = 1;
        while (at <= document.size())
        {
            const size_t end = std::min(document.find(dialogue_record, at), document.size());
            const std::string part = document.substr(at, end - at);
            const size_t unit = part.find(dialogue_unit);
            if (unit == std::string::npos)
                return false;
            dialogue_turn t;
            t.role = part.substr(0, unit);
            t.text = part.substr(unit + 1);
            const char* expected = turns.size() % 2 == 0 ? "question" : "answer";
            if (t.role != expected || !dialogue_text(t.text))
                return false;
            turns.push_back(t);
            at = end + 1;
        }
        return !turns.empty();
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
