// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "texts.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>

namespace albireo
{
namespace training
{
namespace window_model
{
    namespace
    {
        const std::map<std::string, std::array<const char*, 5>>& table()
        {
            static const std::map<std::string, std::array<const char*, 5>> texts = {
#include "../texts.inc"
            };
            return texts;
        }
    }

    language language_of_code(const std::string& code)
    {
        const std::string head = code.substr(0, 2);
        if (head == "fr") return language::french;
        if (head == "de") return language::german;
        if (head == "it") return language::italian;
        if (head == "es") return language::spanish;
        return language::english;
    }

    const char* code_of(language l)
    {
        static const char* const codes[] = {"en", "fr", "de", "it", "es"};
        return codes[static_cast<int>(l)];
    }

    std::string text(const std::string& key, language l)
    {
        const auto& texts = table();
        const auto at = texts.find(key);
        if (at == texts.end())
            return key;
        const char* t = at->second[static_cast<size_t>(l)];
        return t && *t ? std::string(t) : std::string(at->second[0]);
    }

    bool translated(const std::string& key, language l)
    {
        const auto& texts = table();
        const auto at = texts.find(key);
        if (at == texts.end())
            return false;
        const char* t = at->second[static_cast<size_t>(l)];
        return t && *t;
    }

    std::string say(const std::string& key, language l,
        std::initializer_list<std::pair<const char*, std::string>> values)
    {
        const std::string t = text(key, l);
        std::string out;
        for (size_t i = 0; i < t.size();)
        {
            bool replaced = false;
            for (const auto& v : values)
            {
                const size_t n = std::strlen(v.first);
                if (n > 0 && t.compare(i, n, v.first) == 0)
                {
                    out += v.second;
                    i += n;
                    replaced = true;
                    break;
                }
            }
            if (!replaced)
                out += t[i++];
        }
        return out;
    }

    const char* colon(language l)
    {
        return l == language::french ? " : " : ": ";
    }

    std::string label(const std::string& key, language l)
    {
        return text(key, l) + colon(l);
    }

    std::vector<std::string> text_keys()
    {
        std::vector<std::string> keys;
        for (const auto& kv : table())
            keys.push_back(kv.first);
        return keys;
    }

    std::string decimal(double v, int decimals, language l)
    {
        if (!std::isfinite(v))
            return "-";
        char b[64];
        std::snprintf(b, sizeof(b), "%.*f", std::max(0, std::min(decimals, 9)), v);
        std::string s = b;
        if (l != language::english)
            for (char& c : s)
                if (c == '.')
                    c = ',';
        return s;
    }
}
}
}
