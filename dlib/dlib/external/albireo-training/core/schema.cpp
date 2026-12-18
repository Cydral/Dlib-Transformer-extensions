// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#include "schema.h"

#include <cmath>

namespace albireo
{
namespace training
{

    json parse_canonical(const std::string& text, size_t max_bytes, size_t max_depth, size_t max_values)
    {
        if (text.size() > max_bytes)
            throw schema_error("document of " + std::to_string(text.size()) + " bytes, more than " +
                std::to_string(max_bytes));
        json value;
        std::string error;
        if (!json::parse(text, value, &error, max_depth, max_values))
            throw schema_error("invalid document: " + error);
        if (value.dump() != text)
            throw schema_error("document not in its canonical form");
        return value;
    }

    bool utf8_text(const std::string& text)
    {
        const unsigned char* p = reinterpret_cast<const unsigned char*>(text.data());
        const size_t n = text.size();
        for (size_t i = 0; i < n;)
        {
            const unsigned char c = p[i];
            if (c < 0x80)
            {
                if (c == 0)
                    return false;
                ++i;
                continue;
            }
            size_t len = 0;
            unsigned long cp = 0;
            if ((c & 0xe0) == 0xc0) { len = 2; cp = c & 0x1f; }
            else if ((c & 0xf0) == 0xe0) { len = 3; cp = c & 0x0f; }
            else if ((c & 0xf8) == 0xf0) { len = 4; cp = c & 0x07; }
            else return false;
            if (i + len > n)
                return false;
            for (size_t k = 1; k < len; ++k)
            {
                const unsigned char t = p[i + k];
                if ((t & 0xc0) != 0x80)
                    return false;
                cp = (cp << 6) | (t & 0x3f);
            }
            if ((len == 2 && cp < 0x80) || (len == 3 && cp < 0x800) || (len == 4 && cp < 0x10000) ||
                cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff))
                return false;
            i += len;
        }
        return true;
    }

    std::string text_form(const std::string& bytes)
    {
        const unsigned char* p = reinterpret_cast<const unsigned char*>(bytes.data());
        const size_t n = bytes.size();
        std::string out;
        out.reserve(n);
        for (size_t i = 0; i < n;)
        {
            const size_t len = p[i] == 0 ? 0 : json::utf8_sequence_length(p + i, n - i);
            if (len == 0)
            {
                out += "\xef\xbf\xbd";
                ++i;
            }
            else
            {
                out.append(bytes, i, len);
                i += len;
            }
        }
        return out;
    }

    bool clean_text(const std::string& text, bool allow_line_ends)
    {
        const size_t n = text.size();
        for (size_t i = 0; i < n;)
        {
            const unsigned char c = static_cast<unsigned char>(text[i]);
            if (c < 0x80)
            {
                if (c == 0x7f || (c < 0x20 && c != '\t' && !(allow_line_ends && (c == '\n' || c == '\r'))))
                    return false;
                ++i;
                continue;
            }
            size_t len = 0;
            unsigned long cp = 0;
            if ((c & 0xe0) == 0xc0) { len = 2; cp = c & 0x1f; }
            else if ((c & 0xf0) == 0xe0) { len = 3; cp = c & 0x0f; }
            else if ((c & 0xf8) == 0xf0) { len = 4; cp = c & 0x07; }
            else return false;
            if (i + len > n)
                return false;
            for (size_t k = 1; k < len; ++k)
            {
                const unsigned char t = static_cast<unsigned char>(text[i + k]);
                if ((t & 0xc0) != 0x80)
                    return false;
                cp = (cp << 6) | (t & 0x3f);
            }
            if ((len == 2 && cp < 0x80) || (len == 3 && cp < 0x800) || (len == 4 && cp < 0x10000) ||
                cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff) || (cp >= 0x80 && cp < 0xa0))
                return false;
            i += len;
        }
        return true;
    }

    strict_object::strict_object(const json& value, const std::string& path, size_t max_members)
        : value_(&value), path_(path)
    {
        if (!value.is_object())
            throw schema_error(path + ": object expected");
        if (value.size() > max_members)
            throw schema_error(path + ": more than " + std::to_string(max_members) + " members");
    }

    bool strict_object::has(const char* name) const
    {
        return value_->contains(name);
    }

    void strict_object::fail(const char* name, const std::string& why) const
    {
        throw schema_error((path_.empty() ? std::string(name) : path_ + "." + name) + ": " + why);
    }

    const json& strict_object::member(const char* name)
    {
        if (!value_->contains(name))
            fail(name, "missing");
        read_.insert(name);
        return (*value_)[name];
    }

    std::string strict_object::text(const char* name, size_t max_bytes)
    {
        const json& v = member(name);
        if (!v.is_string())
            fail(name, "string expected");
        const std::string& s = v.as_string();
        if (s.size() > max_bytes)
            fail(name, "longer than " + std::to_string(max_bytes) + " bytes");
        if (!clean_text(s, false))
            fail(name, "invalid characters");
        return s;
    }

    std::string strict_object::text(const char* name, size_t max_bytes, const std::string& fallback)
    {
        return has(name) ? text(name, max_bytes) : fallback;
    }

    std::string strict_object::token(const char* name, size_t max_bytes, const char* extra)
    {
        const std::string s = text(name, max_bytes);
        const std::string allowed(extra ? extra : "");
        for (char c : s)
        {
            const bool alnum = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
            if (!alnum && allowed.find(c) == std::string::npos)
                fail(name, "unexpected character");
        }
        return s;
    }

    std::string strict_object::hex(const char* name, size_t bytes)
    {
        const std::string s = text(name, 2 * bytes);
        if (s.size() != 2 * bytes)
            fail(name, std::to_string(2 * bytes) + " hexadecimal digits expected");
        for (char c : s)
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')))
                fail(name, "lower case hexadecimal digits expected");
        return s;
    }

    std::string strict_object::choice(const char* name, const std::vector<std::string>& allowed)
    {
        const json& v = member(name);
        if (!v.is_string())
            fail(name, "string expected");
        for (const std::string& a : allowed)
            if (a == v.as_string())
                return a;
        fail(name, "value outside its list");
    }

    std::string strict_object::choice(const char* name, const std::vector<std::string>& allowed,
        const std::string& fallback)
    {
        return has(name) ? choice(name, allowed) : fallback;
    }

    std::vector<std::string> strict_object::choices(const char* name, const std::vector<std::string>& allowed)
    {
        const json& v = member(name);
        if (!v.is_array())
            fail(name, "array expected");
        if (v.size() > allowed.size())
            fail(name, "more values than its list holds");
        std::vector<std::string> out;
        std::set<std::string> seen;
        for (const json& e : v.elements())
        {
            if (!e.is_string())
                fail(name, "strings expected");
            bool known = false;
            for (const std::string& a : allowed)
                known = known || a == e.as_string();
            if (!known)
                fail(name, "value outside its list");
            if (!seen.insert(e.as_string()).second)
                fail(name, "repeated value");
            out.push_back(e.as_string());
        }
        return out;
    }

    long long strict_object::integer(const char* name, long long lo, long long hi)
    {
        const json& v = member(name);
        if (!v.is_integer())
            fail(name, "integer expected");
        const long long x = v.as_int();
        if (x < lo || x > hi)
            fail(name, "outside [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
        return x;
    }

    long long strict_object::integer(const char* name, long long lo, long long hi, long long fallback)
    {
        return has(name) ? integer(name, lo, hi) : fallback;
    }

    double strict_object::number(const char* name, double lo, double hi)
    {
        const json& v = member(name);
        if (!v.is_number())
            fail(name, "number expected");
        const double x = v.as_double();
        if (!std::isfinite(x) || x < lo || x > hi)
            fail(name, "outside its bounds");
        return x;
    }

    double strict_object::number(const char* name, double lo, double hi, double fallback)
    {
        return has(name) ? number(name, lo, hi) : fallback;
    }

    bool strict_object::boolean(const char* name)
    {
        const json& v = member(name);
        if (!v.is_bool())
            fail(name, "boolean expected");
        return v.as_bool();
    }

    bool strict_object::boolean(const char* name, bool fallback)
    {
        return has(name) ? boolean(name) : fallback;
    }

    strict_object strict_object::object(const char* name, size_t max_members)
    {
        const json& v = member(name);
        return strict_object(v, path_.empty() ? std::string(name) : path_ + "." + name, max_members);
    }

    const json& strict_object::array(const char* name, size_t max_count)
    {
        const json& v = member(name);
        if (!v.is_array())
            fail(name, "array expected");
        if (v.size() > max_count)
            fail(name, "more than " + std::to_string(max_count) + " elements");
        return v;
    }

    const json& strict_object::raw(const char* name)
    {
        return member(name);
    }

    void strict_object::done() const
    {
        for (const auto& kv : value_->items())
            if (read_.count(kv.first) == 0)
            {
                /*
                    The name of the member comes from the sender, a member of a session or a worker: the error, which
                    the journal and the window show, names it in 64 printable characters of ASCII at most (0.12.0).
                */
                std::string named;
                for (char ch : kv.first)
                {
                    if (named.size() >= 64)
                    {
                        named += "...";
                        break;
                    }
                    named += ch >= 0x20 && ch < 0x7f ? ch : '?';
                }
                throw schema_error((path_.empty() ? named : path_ + "." + named) + ": unknown member");
            }
    }

}
}
