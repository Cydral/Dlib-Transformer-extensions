// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "probe.h"

#include <cstdio>
#include "../../albireo/common/platform.h"
#include "schema.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <netdb.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace albireo
{
namespace training
{
    bool probe_write(const std::string& folder)
    {
        const std::string path = join_path(folder, "albireo-training-probe-" + random_hex(8) + ".tmp");
#if defined(_WIN32)
        HANDLE h = CreateFileW(widen(path).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
            FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
        if (h == INVALID_HANDLE_VALUE) return false;
        CloseHandle(h);
        return true;
#else
        FILE* f = std::fopen(path.c_str(), "wbx");
        if (!f) return false;
        std::fclose(f);
        remove_file(path);
        return true;
#endif
    }

    bool probe_read(const std::string& folder)
    {
        return dir_exists(folder) && !list_dir(folder).empty();
    }

    bool probe_connect(const std::string& target)
    {
        const size_t colon = target.rfind(':');
        if (colon == std::string::npos) return false;
        const std::string host = target.substr(0, colon), port = target.substr(colon + 1);
#if defined(_WIN32)
        WSADATA wsa;
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return false;
#endif
        addrinfo hints = {}, *found = nullptr;
        hints.ai_socktype = SOCK_STREAM;
        bool ok = false;
        if (getaddrinfo(host.c_str(), port.c_str(), &hints, &found) == 0)
        {
            for (addrinfo* a = found; a && !ok; a = a->ai_next)
            {
#if defined(_WIN32)
                SOCKET s = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
                if (s == INVALID_SOCKET) continue;
                ok = connect(s, a->ai_addr, static_cast<int>(a->ai_addrlen)) == 0;
                closesocket(s);
#else
                const int s = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
                if (s < 0) continue;
                ok = connect(s, a->ai_addr, a->ai_addrlen) == 0;
                close(s);
#endif
            }
            freeaddrinfo(found);
        }
#if defined(_WIN32)
        WSACleanup();
#endif
        return ok;
    }

    json run_probe(const json& request)
    {
        strict_object o(request, "probe", 8);
        o.choice("type", {"probe"});
        json writes = json::object(), reads = json::object();
        const json& w = o.array("write", 16);
        const json& r = o.array("read", 16);
        // Every element a folder named by a short text: anything else breaks the protocol.
        for (const json* list : {&w, &r})
            for (size_t i = 0; i < list->size(); ++i)
                if (!(*list)[i].is_string() || (*list)[i].as_string().empty() || (*list)[i].as_string().size() > 4096)
                    throw schema_error("probe: folders are texts");
        for (size_t i = 0; i < w.size(); ++i)
            writes[w[i].as_string()] = probe_write(w[i].as_string());
        for (size_t i = 0; i < r.size(); ++i)
            reads[r[i].as_string()] = probe_read(r[i].as_string());
        const std::string target = o.has("connect") ? o.text("connect", 256) : std::string();
        o.done();
        json m = json::object();
        m["type"] = "probe";
        m["write"] = writes;
        m["read"] = reads;
        m["connect"] = !target.empty() && probe_connect(target);
        return m;
    }
}
}
