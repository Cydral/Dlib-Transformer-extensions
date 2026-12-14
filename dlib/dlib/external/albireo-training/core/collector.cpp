// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "collector.h"

#include <algorithm>
#include <cctype>
#include <set>
#include <stdexcept>
#include "probe.h"
#include "schema.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include "../../albireo/common/platform.h"
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace albireo
{
namespace training
{
    namespace
    {
        const std::set<std::string>& read_reasons()
        {
            static const std::set<std::string> r = {"", "format", "protected", "unreadable", "empty", "link",
                                                    "on_demand", "not_regular", "too_large"};
            return r;
        }

        json facts_json(const file_facts& f, const std::string& reason)
        {
            json m = json::object();
            m["type"] = "file";
            m["path"] = f.path;
            m["size"] = static_cast<unsigned long long>(f.size);
            m["modified"] = static_cast<long long>(f.modified);
            m["hidden"] = f.hidden;
            m["system"] = f.system;
            m["encrypted"] = f.encrypted;
            m["on_demand"] = f.on_demand;
            m["link"] = f.link;
            m["reason"] = reason;
            return m;
        }

        std::vector<std::string> texts_of(const json& list, const std::string& path, size_t max_count)
        {
            if (!list.is_array() || list.size() > max_count)
                throw schema_error(path + ": array of at most " + std::to_string(max_count) + " paths expected");
            std::vector<std::string> out;
            for (size_t i = 0; i < list.size(); ++i)
            {
                if (!list[i].is_string() || list[i].as_string().size() > 32768 ||
                    !clean_text(list[i].as_string(), false))
                    throw schema_error(path + ": invalid path");
                out.push_back(list[i].as_string());
            }
            return out;
        }

        json paths_json(const std::vector<std::string>& paths)
        {
            json a = json::array();
            for (const auto& p : paths)
                a.push_back(p);
            return a;
        }
    }

    bool read_document_bytes(const std::string& path, uint64_t max_bytes, std::string& bytes, std::string& reason)
    {
        bytes.clear();
        reason.clear();
#if defined(_WIN32)
        // A share, a device or a path of the namespace of the system is never opened: only a path of a
        // local drive, which the redirector of the network does not serve.
        const bool letter = path.size() >= 3
            && ((path[0] >= 'A' && path[0] <= 'Z') || (path[0] >= 'a' && path[0] <= 'z'));
        const bool local = letter && path[1] == ':' && (path[2] == '\\' || path[2] == '/');
        if (!local)
        {
            reason = "not_regular";
            return false;
        }
        HANDLE h = CreateFileW(widen(path).c_str(), GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
            FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h == INVALID_HANDLE_VALUE)
        {
            reason = "unreadable";
            return false;
        }
        FILE_ATTRIBUTE_TAG_INFO tag = {};
        LARGE_INTEGER size = {};
        bool ok = GetFileInformationByHandleEx(h, FileAttributeTagInfo, &tag, sizeof(tag)) != 0;
        if (!ok) reason = "unreadable";
        else if (GetFileType(h) != FILE_TYPE_DISK) reason = "not_regular";
        // A file of a cloud kept on demand is a reparse point as well: named for what it is.
        else if (tag.FileAttributes & (FILE_ATTRIBUTE_OFFLINE | 0x40000 | 0x400000)) reason = "on_demand";
        else if (tag.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) reason = "link";
        else if (tag.FileAttributes & FILE_ATTRIBUTE_DIRECTORY) reason = "not_regular";
        else if (!GetFileSizeEx(h, &size)) reason = "unreadable";
        else if (static_cast<uint64_t>(size.QuadPart) > max_bytes) reason = "too_large";
        /*
            The file Windows opened is the one named (opened_as_named(), D20): a junction or a link among its folders,
            made after the walk met them, would lead to another drive or a share.
        */
        if (reason.empty() && !opened_as_named(h, path))
            reason = "link";
        if (reason.empty())
        {
            bytes.resize(static_cast<size_t>(size.QuadPart));
            size_t done = 0;
            while (done < bytes.size())
            {
                DWORD got = 0;
                const DWORD want = static_cast<DWORD>(std::min<size_t>(bytes.size() - done, 1u << 24));
                if (!ReadFile(h, &bytes[done], want, &got, nullptr) || got == 0)
                    break;
                done += got;
            }
            if (done != bytes.size())
            {
                reason = "unreadable";
                bytes.clear();
            }
        }
        CloseHandle(h);
        return reason.empty();
#else
        const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NOCTTY | O_NONBLOCK);
        if (fd < 0)
        {
            reason = errno == ELOOP ? "link" : "unreadable";
            return false;
        }
        struct stat st;
        if (::fstat(fd, &st) != 0) reason = "unreadable";
        else if (!S_ISREG(st.st_mode)) reason = "not_regular";
        else if (static_cast<uint64_t>(st.st_size) > max_bytes) reason = "too_large";
        if (reason.empty())
        {
            bytes.resize(static_cast<size_t>(st.st_size));
            size_t done = 0;
            while (done < bytes.size())
            {
                const ssize_t got = ::read(fd, &bytes[done], bytes.size() - done);
                if (got < 0 && errno == EINTR)
                    continue;
                if (got <= 0)
                    break;
                done += static_cast<size_t>(got);
            }
            if (done != bytes.size())
            {
                reason = "unreadable";
                bytes.clear();
            }
        }
        ::close(fd);
        return reason.empty();
#endif
    }

    int run_collector(channel& ch)
    {
        std::string frame;
        while (ch.receive(frame))
        {
            json request;
            std::string type;
            try
            {
                request = parse_canonical(frame, ch.max_frame(), 8, 1 << 16);
                type = request["type"].as_string();
            }
            catch (const std::exception&)
            {
                return 2;
            }
            if (type == "quit")
                return 0;
            try
            {
                if (type == "inventory")
                {
                    strict_object o(request, "request", 8);
                    o.choice("type", {"inventory"});
                    inventory_scope scope;
                    scope.roots = texts_of(o.raw("roots"), "roots", 256);
                    scope.excluded = texts_of(o.raw("excluded"), "excluded", 4096);
                    const effective_policy policy = effective_policy::from_json(o.raw("policy"));
                    const int64_t now = o.integer("now", 0, 1LL << 40);
                    o.done();
                    const inventory_counts c = walk_inventory(scope, policy, now,
                        [&](const file_facts& f, const std::string& why) {
                            return ch.send(facts_json(f, why).dump());
                        });
                    json end = json::object();
                    end["type"] = "end";
                    end["folders"] = static_cast<unsigned long long>(c.folders);
                    end["files"] = static_cast<unsigned long long>(c.files);
                    end["admitted"] = static_cast<unsigned long long>(c.admitted);
                    end["refused_folders"] = static_cast<unsigned long long>(c.refused_folders);
                    end["refused_roots"] = static_cast<unsigned long long>(c.refused_roots);
                    if (!ch.send(end.dump()))
                        return 1;
                }
                else if (type == "read")
                {
                    strict_object o(request, "request", 8);
                    o.choice("type", {"read"});
                    const std::string path = o.text("path", 32768);
                    const std::string family = o.choice("family", document_families());
                    const uint64_t max_bytes = static_cast<uint64_t>(o.integer("max_bytes", 1, 1LL << 34));
                    o.done();
                    std::string bytes, reason;
                    extraction x;
                    if (read_document_bytes(path, max_bytes, bytes, reason))
                        x = extract_text(bytes, family);
                    else
                        x.reason = reason;
                    json head = json::object();
                    head["type"] = "text";
                    head["reason"] = x.reason;
                    head["format"] = x.format;
                    head["bytes"] = static_cast<unsigned long long>(x.text.size());
                    if (!ch.send(head.dump()))
                        return 1;
                    for (size_t at = 0; at < x.text.size(); at += collector_text_frame)
                        if (!ch.send(x.text.substr(at, collector_text_frame)))
                            return 1;
                }
                else if (type == "probe")
                {
                    if (!ch.send(run_probe(request).dump()))
                        return 1;
                }
                else if (type == "long_paths")
                {
                    strict_object o(request, "request", 2);
                    o.choice("type", {"long_paths"});
                    const std::vector<std::string> paths = texts_of(o.raw("paths"), "paths", 256);
                    o.done();
                    json longer = json::array(), unlisted = json::array();
                    for (const std::string& path : paths)
                    {
#if defined(_WIN32)
                        bool hidden = false;
                        longer.push_back(long_path(path, &hidden));
                        unlisted.push_back(hidden);
#else
                        longer.push_back(path);
                        unlisted.push_back(false);
#endif
                    }
                    json answer = json::object();
                    answer["type"] = "long_paths";
                    answer["paths"] = longer;
                    answer["unlisted"] = unlisted;
                    if (!ch.send(answer.dump()))
                        return 1;
                }
                else
                {
                    return 2;
                }
            }
            catch (const std::exception&)
            {
                // A request outside its schema ends the collector: the service broke the protocol.
                return 2;
            }
        }
        return 0;
    }

    collector_client::collector_client(channel& ch, size_t max_text) : ch_(ch), max_text_(max_text) {}

    namespace
    {
        // A path in its plain form: no empty, "." or ".." component, no NUL, so that the comparison of
        // its text with the roots of the scope decides what it designates.
        bool plain_path(const std::string& path)
        {
            if (path.empty() || path.find('\0') != std::string::npos)
                return false;
            size_t start = 0;
            bool first = true;
            while (start <= path.size())
            {
                size_t end = path.find_first_of("/\\", start);
                if (end == std::string::npos) end = path.size();
                const std::string part = path.substr(start, end - start);
                // The leading empty part of a path from the root of a POSIX system.
                if (part.empty() ? !(first && end == 0) : (part == "." || part == ".."))
                    return false;
                first = false;
                start = end + 1;
            }
            return path.back() != '/' && path.back() != '\\';
        }

        // The bounds of what one inventory may bring, whatever the collector reports.
        const uint64_t max_inventory_path_bytes = 512ull << 20;

        // Whether text is UTF-8: no overlong form, no surrogate, nothing beyond U+10FFFF.
        bool valid_utf8(const std::string& text)
        {
            const unsigned char* p = reinterpret_cast<const unsigned char*>(text.data());
            const unsigned char* end = p + text.size();
            while (p < end)
            {
                const unsigned char c = *p;
                size_t n = 0;
                uint32_t cp = 0, least = 0;
                if (c < 0x80) { ++p; continue; }
                else if ((c & 0xE0) == 0xC0) { n = 1; cp = c & 0x1F; least = 0x80; }
                else if ((c & 0xF0) == 0xE0) { n = 2; cp = c & 0x0F; least = 0x800; }
                else if ((c & 0xF8) == 0xF0) { n = 3; cp = c & 0x07; least = 0x10000; }
                else return false;
                if (static_cast<size_t>(end - p) <= n) return false;
                for (size_t i = 1; i <= n; ++i)
                {
                    if ((p[i] & 0xC0) != 0x80) return false;
                    cp = (cp << 6) | (p[i] & 0x3F);
                }
                if (cp < least || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
                p += n + 1;
            }
            return true;
        }
    }

    inventory_counts collector_client::inventory(const inventory_scope& scope, const effective_policy& policy,
        int64_t now, const std::function<bool(const file_facts&, const std::string&)>& visit)
    {
        if (broken_)
            throw std::runtime_error("the collector broke its protocol");
        json req = json::object();
        req["type"] = "inventory";
        req["roots"] = paths_json(scope.roots);
        req["excluded"] = paths_json(scope.excluded);
        req["policy"] = policy.to_json();
        req["now"] = static_cast<long long>(now);
        if (!ch_.send(req.dump()))
        {
            broken_ = true;
            throw std::runtime_error("the collector does not answer");
        }
        bool visiting = true;
        size_t files = 0;
        uint64_t path_bytes = 0;
        std::string frame;
        try
        {
            while (ch_.receive(frame))
            {
                const json m = parse_canonical(frame, 1 << 17, 4, 64);
                strict_object o(m, "answer", 16);
                const std::string type = o.choice("type", {"file", "end"});
                if (type == "end")
                {
                    inventory_counts c;
                    c.folders = static_cast<size_t>(o.integer("folders", 0, 1LL << 40));
                    c.files = static_cast<size_t>(o.integer("files", 0, 1LL << 40));
                    c.admitted = static_cast<size_t>(o.integer("admitted", 0, 1LL << 40));
                    c.refused_folders = static_cast<size_t>(o.integer("refused_folders", 0, 1LL << 40));
                    c.refused_roots = static_cast<size_t>(o.integer("refused_roots", 0, 1LL << 40));
                    o.done();
                    return c;
                }
                file_facts f;
                f.path = o.text("path", 32768);
                f.size = static_cast<uint64_t>(o.integer("size", 0, 1LL << 50));
                f.modified = o.integer("modified", -(1LL << 40), 1LL << 40);
                f.hidden = o.boolean("hidden");
                f.system = o.boolean("system");
                f.encrypted = o.boolean("encrypted");
                f.on_demand = o.boolean("on_demand");
                f.link = o.boolean("link");
                o.token("reason", 32, "_");
                o.done();
                // A collector that reports more than the scope allows breaks the protocol.
                path_bytes += f.path.size();
                if (++files > scope.max_files || path_bytes > max_inventory_path_bytes)
                    throw schema_error("an inventory larger than its bounds");
                if (!plain_path(f.path))
                    throw schema_error("a path that is not in its plain form");
                // The decision is the service's own, on the facts reported, within the scope asked.
                bool inside = false;
                for (const auto& root : scope.roots)
                    inside = inside || path_within(f.path, root);
                for (const auto& e : scope.excluded)
                    inside = inside && !path_within(f.path, e);
                if (!inside)
                    throw schema_error("a file outside the scope of the inventory");
                if (visiting && !visit(f, admit_file(f, policy, now)))
                    visiting = false;
            }
        }
        catch (const inventory_stopped&)
        {
            // The caller stops the walk: the rest of its answer is never read.
            broken_ = true;
            throw;
        }
        catch (const std::exception&)
        {
            broken_ = true;
            throw std::runtime_error("the collector broke its protocol");
        }
        broken_ = true;
        throw std::runtime_error("the collector ended during an inventory");
    }

    extraction collector_client::read(const file_facts& f, uint64_t max_bytes)
    {
        if (broken_)
            throw std::runtime_error("the collector broke its protocol");
        json req = json::object();
        req["type"] = "read";
        req["path"] = f.path;
        req["family"] = family_of(f.path);
        req["max_bytes"] = static_cast<unsigned long long>(max_bytes);
        if (family_of(f.path).empty() || !ch_.send(req.dump()))
            throw std::runtime_error("the collector does not answer");
        extraction x;
        std::string frame;
        try
        {
            if (!ch_.receive(frame))
                throw schema_error("no answer");
            const json m = parse_canonical(frame, 1 << 12, 2, 16);
            strict_object o(m, "answer", 8);
            o.choice("type", {"text"});
            x.reason = o.token("reason", 32, "_");
            x.format = o.token("format", 32, "-_");
            const long long n = o.integer("bytes", 0, static_cast<long long>(max_text_));
            o.done();
            if (!read_reasons().count(x.reason) || (!x.reason.empty() && n != 0))
                throw schema_error("an answer outside the protocol");
            x.text.reserve(static_cast<size_t>(std::min<long long>(n, 1 << 20)));
            while (static_cast<long long>(x.text.size()) < n)
            {
                if (!ch_.receive(frame) || frame.empty() || frame.size() > collector_text_frame ||
                    static_cast<long long>(x.text.size() + frame.size()) > n)
                    throw schema_error("a text of another size than announced");
                x.text += frame;
            }
            // A text holds no NUL and is UTF-8: anything else is set aside, the protocol kept.
            if (x.text.find('\0') != std::string::npos || !valid_utf8(x.text))
            {
                x.text.clear();
                x.reason = "unreadable";
            }
        }
        catch (const std::exception&)
        {
            broken_ = true;
            throw std::runtime_error("the collector broke its protocol");
        }
        return x;
    }

    namespace
    {
        // The folders of a path, its drive or root first, whatever its separators.
        std::vector<std::string> path_parts(const std::string& path)
        {
            std::vector<std::string> parts;
            size_t start = 0;
            while (start <= path.size())
            {
                size_t end = path.find_first_of("/\\", start);
                if (end == std::string::npos)
                    end = path.size();
                if (end > start)
                    parts.push_back(path.substr(start, end - start));
                start = end + 1;
            }
            return parts;
        }

        /*
            Whether longer writes out the short names of named and nothing else: the same drive and folders,
            compared without regard to case as Windows compares names (the case the disk holds may differ from the
            one an account wrote, beyond ASCII too), but those of named with a "~", each of which becomes the name
            of a folder, never "." or "..", a stream or a wildcard.
        */
        bool writes_out(const std::string& named, const std::string& longer)
        {
            const std::vector<std::string> a = path_parts(named), b = path_parts(longer);
            if (a.size() != b.size() || a.empty() || longer.find('\0') != std::string::npos)
                return false;
            const auto same = [](const std::string& x, const std::string& y) {
                bool ascii = x.size() == y.size();
                for (size_t i = 0; ascii && i < x.size(); ++i)
                    ascii = std::tolower(static_cast<unsigned char>(x[i])) ==
                        std::tolower(static_cast<unsigned char>(y[i]));
#if defined(_WIN32)
                return ascii || CompareStringOrdinal(widen(x).c_str(), -1, widen(y).c_str(), -1, TRUE) == CSTR_EQUAL;
#else
                return ascii;
#endif
            };
            for (size_t i = 0; i < a.size(); ++i)
                if (!same(a[i], b[i]) && (i == 0 || a[i].find('~') == std::string::npos || b[i] == "." ||
                        b[i] == ".." || b[i].find_first_of(":*?\"<>|") != std::string::npos))
                    return false;
            return true;
        }
    }

    std::vector<std::string> collector_client::long_paths(const std::vector<std::string>& paths,
        std::vector<bool>* unlisted)
    {
        if (broken_)
            throw std::runtime_error("the collector broke its protocol");
        if (paths.size() > 256)
            throw std::invalid_argument("more than 256 paths for their long names");
        json req = json::object();
        req["type"] = "long_paths";
        req["paths"] = paths_json(paths);
        if (!ch_.send(req.dump()))
        {
            broken_ = true;
            throw std::runtime_error("the collector does not answer");
        }
        std::vector<std::string> longer;
        std::vector<bool> hidden;
        std::string frame;
        try
        {
            if (!ch_.receive(frame))
                throw schema_error("no answer");
            const json m = parse_canonical(frame, 1 << 24, 3, 512);
            strict_object o(m, "answer", 3);
            o.choice("type", {"long_paths"});
            longer = texts_of(o.raw("paths"), "paths", 256);
            const json& flags = o.raw("unlisted");
            o.done();
            if (longer.size() != paths.size() || !flags.is_array() || flags.size() != paths.size())
                throw schema_error("another number of paths than asked");
            for (const json& f : flags.elements())
            {
                if (!f.is_bool())
                    throw schema_error("a flag that is not a boolean");
                hidden.push_back(f.as_bool());
            }
            for (size_t i = 0; i < paths.size(); ++i)
                if (longer[i].size() > 32768 || !writes_out(paths[i], longer[i]))
                    throw schema_error("a path that is not the one asked");
        }
        catch (const std::exception&)
        {
            broken_ = true;
            throw std::runtime_error("the collector broke its protocol");
        }
        if (unlisted)
            *unlisted = hidden;
        return longer;
    }

    void collector_client::quit()
    {
        json req = json::object();
        req["type"] = "quit";
        ch_.send(req.dump());
    }
}
}
