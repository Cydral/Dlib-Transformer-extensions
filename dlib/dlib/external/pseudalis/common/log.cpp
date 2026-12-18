// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#include "log.h"

#include <chrono>
#include <cstdio>
#include <ctime>
#include <fstream>

#include "platform.h"

namespace pseudalis
{

    namespace
    {
        // The code point of the UTF-8 sequence at p (n bytes available) and its length, 0 when there is none.
        size_t code_point(const unsigned char* p, size_t n, unsigned long& cp)
        {
            const unsigned char c = p[0];
            size_t len;
            if (c < 0x80) { cp = c; return 1; }
            if ((c & 0xE0) == 0xC0) { len = 2; cp = c & 0x1F; }
            else if ((c & 0xF0) == 0xE0) { len = 3; cp = c & 0x0F; }
            else if ((c & 0xF8) == 0xF0) { len = 4; cp = c & 0x07; }
            else return 0;
            if (len > n) return 0;
            for (size_t k = 1; k < len; ++k)
            {
                if ((p[k] & 0xC0) != 0x80) return 0;
                cp = (cp << 6) | (p[k] & 0x3F);
            }
            if ((len == 2 && cp < 0x80) || (len == 3 && cp < 0x800) || (len == 4 && cp < 0x10000)) return 0;
            if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return 0;
            return len;
        }
    }

    /*
        The message as one line of text, whatever bytes it carries: the line ends written \n and
        \r, the other control characters and the bytes outside UTF-8 written \xHH, and the C1
        controls, the separators of lines and of paragraphs and the marks that turn the direction
        of a text written \uHHHH, so that a message holds no second line, no sequence a terminal
        obeys and no text that reads otherwise than it is stored.  The tab stays.
    */
    std::string log_text(const std::string& message)
    {
        static const char* hex = "0123456789abcdef";
        std::string out;
        out.reserve(message.size());
        const unsigned char* p = reinterpret_cast<const unsigned char*>(message.data());
        const size_t n = message.size();
        for (size_t i = 0; i < n;)
        {
            unsigned long cp = 0;
            const size_t len = code_point(p + i, n - i, cp);
            if (len == 0 || (cp < 0x20 && cp != '\t') || cp == 0x7F)
            {
                const unsigned char c = p[i];
                if (len != 0 && c == '\n') out += "\\n";
                else if (len != 0 && c == '\r') out += "\\r";
                else
                {
                    out += "\\x";
                    out += hex[c >> 4];
                    out += hex[c & 0xF];
                }
                ++i;
                continue;
            }
            if ((cp >= 0x80 && cp <= 0x9F) || cp == 0x2028 || cp == 0x2029 || (cp >= 0x202A && cp <= 0x202E) ||
                (cp >= 0x2066 && cp <= 0x2069) || cp == 0x200E || cp == 0x200F || cp == 0x061C)
            {
                out += "\\u";
                for (int shift = 12; shift >= 0; shift -= 4)
                    out += hex[(cp >> shift) & 0xF];
            }
            else
                out.append(message, i, len);
            i += len;
        }
        return out;
    }

    log_file& log_file::instance()
    {
        static log_file f;
        return f;
    }

    void log_file::open(const std::string& path, uint64_t max_bytes)
    {
        std::lock_guard<std::mutex> lock(m_);
        path_ = path;
        max_bytes_ = max_bytes;
        make_dirs(parent_path(path));
    }

    void log_file::write(log_level level, const std::string& message)
    {
        if (static_cast<int>(level) < static_cast<int>(level_)) return;
        static const char* names[] = { "debug", "info", "warning", "error" };
        const auto now = std::chrono::system_clock::now();
        const std::time_t t = std::chrono::system_clock::to_time_t(now);
        const long ms = static_cast<long>(
            std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() % 1000);
        std::tm tm;
#if defined(_WIN32)
        localtime_s(&tm, &t);
#else
        localtime_r(&t, &tm);
#endif
        char stamp[64];
        std::strftime(stamp, sizeof(stamp), "%Y-%m-%d %H:%M:%S", &tm);
        char ms_part[8];
        std::snprintf(ms_part, sizeof(ms_part), ".%03ld", ms);
        const std::string line = std::string(stamp) + ms_part + " [" + names[static_cast<int>(level)] + "] " +
            log_text(message);

        std::lock_guard<std::mutex> lock(m_);
        recent_.push_back(line);
        while (recent_.size() > 500) recent_.pop_front();
        if (console_)
        {
            std::fputs(line.c_str(), stderr);
            std::fputc('\n', stderr);
        }
        if (path_.empty()) return;
        if (file_size(path_) > max_bytes_) rename_file(path_, path_ + ".1");
#if defined(_WIN32)
        std::ofstream out(widen(path_).c_str(), std::ios::app | std::ios::binary);
#else
        std::ofstream out(path_, std::ios::app | std::ios::binary);
#endif
        if (out)
        {
            out << line;
#if defined(_WIN32)
            out << "\r\n";
#else
            out << "\n";
#endif
        }
    }

    std::deque<std::string> log_file::recent() const
    {
        std::lock_guard<std::mutex> lock(m_);
        return recent_;
    }

}
