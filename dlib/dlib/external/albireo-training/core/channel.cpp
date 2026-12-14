// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "channel.h"

#include <cstdint>
#include <utility>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <unistd.h>
#endif

namespace albireo
{
namespace training
{
    channel::channel(reader read, writer write, size_t max_frame)
        : read_(std::move(read)), write_(std::move(write)), max_frame_(max_frame), closed_(false)
    {
    }

    channel::channel(channel&& other)
        : read_(std::move(other.read_)), write_(std::move(other.write_)), max_frame_(other.max_frame_),
          closed_(other.closed_.load())
    {
    }

    bool channel::read_exact(char* data, size_t n)
    {
        size_t done = 0;
        while (done < n)
        {
            const size_t got = read_(data + done, n - done);
            if (got == 0)
                return false;
            done += got;
        }
        return true;
    }

    bool channel::send(const std::string& payload)
    {
        if (closed_ || payload.size() > max_frame_)
            return false;
        const uint32_t n = static_cast<uint32_t>(payload.size());
        const char head[4] = {static_cast<char>(n & 0xff), static_cast<char>((n >> 8) & 0xff),
                              static_cast<char>((n >> 16) & 0xff), static_cast<char>((n >> 24) & 0xff)};
        if (!write_(head, 4) || (!payload.empty() && !write_(payload.data(), payload.size())))
        {
            closed_ = true;
            return false;
        }
        return true;
    }

    bool channel::receive(std::string& payload)
    {
        payload.clear();
        if (closed_)
            return false;
        unsigned char head[4];
        if (!read_exact(reinterpret_cast<char*>(head), 4))
        {
            closed_ = true;
            return false;
        }
        const size_t n = static_cast<size_t>(head[0]) | (static_cast<size_t>(head[1]) << 8) |
                         (static_cast<size_t>(head[2]) << 16) | (static_cast<size_t>(head[3]) << 24);
        if (n > max_frame_)
        {
            closed_ = true;
            return false;
        }
        payload.resize(n);
        if (n && !read_exact(&payload[0], n))
        {
            payload.clear();
            closed_ = true;
            return false;
        }
        return true;
    }

#if defined(_WIN32)
    channel handle_channel(void* in, void* out, size_t max_frame)
    {
        HANDLE hin = static_cast<HANDLE>(in), hout = static_cast<HANDLE>(out);
        return channel(
            [hin](char* data, size_t n) -> size_t {
                DWORD got = 0;
                const DWORD want = static_cast<DWORD>(n > (1u << 30) ? (1u << 30) : n);
                if (!ReadFile(hin, data, want, &got, nullptr))
                    return 0;
                return got;
            },
            [hout](const char* data, size_t n) -> bool {
                size_t done = 0;
                while (done < n)
                {
                    DWORD wrote = 0;
                    const DWORD want = static_cast<DWORD>(n - done > (1u << 30) ? (1u << 30) : n - done);
                    if (!WriteFile(hout, data + done, want, &wrote, nullptr) || wrote == 0)
                        return false;
                    done += wrote;
                }
                return true;
            },
            max_frame);
    }
#else
    channel fd_channel(int in, int out, size_t max_frame)
    {
        return channel(
            [in](char* data, size_t n) -> size_t {
                for (;;)
                {
                    const ssize_t got = ::read(in, data, n);
                    if (got < 0 && errno == EINTR)
                        continue;
                    return got > 0 ? static_cast<size_t>(got) : 0;
                }
            },
            [out](const char* data, size_t n) -> bool {
                size_t done = 0;
                while (done < n)
                {
                    const ssize_t wrote = ::write(out, data + done, n - done);
                    if (wrote < 0 && errno == EINTR)
                        continue;
                    if (wrote <= 0)
                        return false;
                    done += static_cast<size_t>(wrote);
                }
                return true;
            },
            max_frame);
    }
#endif
}
}
