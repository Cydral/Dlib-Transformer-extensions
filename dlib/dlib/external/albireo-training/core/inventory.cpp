// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "inventory.h"

#include <cctype>

#include <algorithm>
#include <map>
#include <memory>
#include <set>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include "../../albireo/common/platform.h"
#else
#include <dirent.h>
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
        const std::map<std::string, std::string>& families_by_extension()
        {
            static const std::map<std::string, std::string> table = [] {
                std::map<std::string, std::string> m;
                const std::pair<const char*, const char*> lists[] = {
                    {"word", "docx docm dotx dotm"},
                    {"powerpoint", "pptx pptm potx potm ppsx ppsm"},
                    {"excel", "xlsx xlsm xltx xltm"},
                    {"pdf", "pdf"},
                    {"text", "txt text"},
                    {"markdown", "md markdown"},
                    {"html", "html htm xhtml"},
                    {"data", "csv tsv json xml yaml yml sql"},
                    {"code", "c cc cpp cxx h hh hpp hxx cs java js ts py rb go rs php swift kt scala sh ps1 bat "
                             "cmd m mm r pl lua vb"}};
                for (const auto& l : lists)
                {
                    std::string list = l.second, word;
                    list += ' ';
                    for (char c : list)
                    {
                        if (c != ' ') { word += c; continue; }
                        if (!word.empty()) m[word] = l.first;
                        word.clear();
                    }
                }
                return m;
            }();
            return table;
        }

        std::string lower_ascii(std::string s)
        {
            for (char& c : s)
                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            return s;
        }

        std::string base_name(const std::string& path)
        {
            const size_t slash = path.find_last_of("/\\");
            return slash == std::string::npos ? path : path.substr(slash + 1);
        }

        std::string folded(std::string p)
        {
            std::replace(p.begin(), p.end(), '\\', '/');
            while (p.size() > 1 && p.back() == '/' && !(p.size() == 3 && p[1] == ':')) p.pop_back();
#if defined(_WIN32)
            std::wstring w = widen(p);
            if (!w.empty()) CharLowerBuffW(&w[0], static_cast<DWORD>(w.size()));
            p = narrow(w);
#endif
            return p;
        }

        bool excluded_folder(const inventory_scope& scope, const std::string& path)
        {
            for (const auto& e : scope.excluded)
                if (path_within(path, e)) return true;
            return false;
        }

        std::string join(const std::string& folder, const std::string& name)
        {
            if (folder.empty()) return name;
            const char last = folder.back();
#if defined(_WIN32)
            if (last == '\\' || last == '/') return folder + name;
            return folder + "\\" + name;
#else
            if (last == '/') return folder + name;
            return folder + "/" + name;
#endif
        }

        struct walker
        {
            const inventory_scope& scope;
            const effective_policy& policy;
            int64_t now;
            const std::function<bool(const file_facts&, const std::string&)>& visit;
            inventory_counts counts;
            bool stop = false;

            bool file(const file_facts& f)
            {
                if (counts.files >= scope.max_files) { stop = true; return false; }
                ++counts.files;
                const std::string why = admit_file(f, policy, now);
                if (why.empty()) ++counts.admitted;
                if (!visit(f, why)) stop = true;
                return !stop;
            }

#if defined(_WIN32)
            void walk(const std::string& folder, size_t depth)
            {
                if (stop) return;
                ++counts.folders;
                std::wstring pattern = widen(join(folder, "*"));
                if (pattern.size() > 240 && pattern.compare(0, 4, L"\\\\?\\") != 0) pattern = L"\\\\?\\" + pattern;
                WIN32_FIND_DATAW data;
                HANDLE h = FindFirstFileExW(pattern.c_str(), FindExInfoBasic, &data, FindExSearchNameMatch, nullptr,
                    FIND_FIRST_EX_LARGE_FETCH);
                if (h == INVALID_HANDLE_VALUE) return;
                std::vector<std::pair<std::string, WIN32_FIND_DATAW>> entries;
                do
                {
                    const std::wstring name = data.cFileName;
                    if (name == L"." || name == L"..") continue;
                    entries.emplace_back(narrow(name), data);
                } while (FindNextFileW(h, &data));
                FindClose(h);
                std::sort(entries.begin(), entries.end(),
                    [](const std::pair<std::string, WIN32_FIND_DATAW>& a,
                       const std::pair<std::string, WIN32_FIND_DATAW>& b) { return a.first < b.first; });
                for (const auto& e : entries)
                {
                    if (stop) return;
                    const DWORD a = e.second.dwFileAttributes;
                    const std::string path = join(folder, e.first);
                    const bool reparse = (a & FILE_ATTRIBUTE_REPARSE_POINT) != 0;
                    // A name beginning with a dot is hidden as on the other systems: the folders of the tools
                    // that Windows shows (.ssh, .aws, .git) stay out of the walk.
                    const bool hidden = (a & FILE_ATTRIBUTE_HIDDEN) != 0 || e.first[0] == '.';
                    if (a & FILE_ATTRIBUTE_DIRECTORY)
                    {
                        if (reparse || hidden || (a & FILE_ATTRIBUTE_SYSTEM) ||
                            depth + 1 > scope.max_depth || excluded_folder(scope, path))
                        {
                            ++counts.refused_folders;
                            continue;
                        }
                        walk(path, depth + 1);
                        continue;
                    }
                    file_facts f;
                    f.path = path;
                    f.size = (static_cast<uint64_t>(e.second.nFileSizeHigh) << 32) | e.second.nFileSizeLow;
                    const uint64_t ticks = (static_cast<uint64_t>(e.second.ftLastWriteTime.dwHighDateTime) << 32) |
                                           e.second.ftLastWriteTime.dwLowDateTime;
                    f.modified = ticks > 116444736000000000ull
                        ? static_cast<int64_t>((ticks - 116444736000000000ull) / 10000000ull) : 0;
                    f.hidden = hidden;
                    f.system = (a & FILE_ATTRIBUTE_SYSTEM) != 0;
                    f.encrypted = (a & FILE_ATTRIBUTE_ENCRYPTED) != 0;
                    f.on_demand = (a & (FILE_ATTRIBUTE_OFFLINE | 0x40000 | 0x400000)) != 0;
                    f.link = reparse;
                    if (!file(f)) return;
                }
            }
#else
            void walk_fd(int dir, const std::string& folder, size_t depth)
            {
                if (stop) { close(dir); return; }
                ++counts.folders;
                DIR* d = fdopendir(dir);
                if (!d) { close(dir); return; }
                // Closed on every way out, a visitor that stops the walk by an exception included.
                const std::unique_ptr<DIR, int (*)(DIR*)> held(d, closedir);
                std::vector<std::string> names;
                while (dirent* e = readdir(d))
                {
                    const std::string name = e->d_name;
                    if (name != "." && name != "..") names.push_back(name);
                }
                std::sort(names.begin(), names.end());
                for (const auto& name : names)
                {
                    if (stop) break;
                    struct stat st;
                    if (fstatat(dirfd(d), name.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0) continue;
                    const std::string path = join(folder, name);
                    const bool hidden = name[0] == '.';
                    if (S_ISDIR(st.st_mode))
                    {
                        if (hidden || depth + 1 > scope.max_depth || excluded_folder(scope, path))
                        {
                            ++counts.refused_folders;
                            continue;
                        }
                        const int sub = openat(dirfd(d), name.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
                        if (sub < 0) { ++counts.refused_folders; continue; }
                        walk_fd(sub, path, depth + 1);
                        continue;
                    }
                    if (!S_ISREG(st.st_mode) && !S_ISLNK(st.st_mode)) continue;
                    file_facts f;
                    f.path = path;
                    f.size = static_cast<uint64_t>(st.st_size);
                    f.modified = static_cast<int64_t>(st.st_mtime);
                    f.hidden = hidden;
                    f.link = S_ISLNK(st.st_mode);
                    if (!file(f)) break;
                }
            }
#endif
        };
    }

    std::string extension_of(const std::string& path)
    {
        const std::string name = base_name(path);
        const size_t dot = name.find_last_of('.');
        if (dot == std::string::npos || dot == 0) return "";
        return lower_ascii(name.substr(dot + 1));
    }

    std::string family_of(const std::string& path)
    {
        const auto& table = families_by_extension();
        const auto it = table.find(extension_of(path));
        return it == table.end() ? std::string() : it->second;
    }

    bool sensitive_extension(const std::string& extension)
    {
        static const std::set<std::string> sensitive = {"kdbx", "kdb", "pem", "key", "pfx", "p12", "ppk", "pst",
                                                        "ost"};
        return sensitive.count(extension) != 0;
    }

    std::string admit_file(const file_facts& f, const effective_policy& policy, int64_t now)
    {
        if (f.link) return "link";
        if (f.on_demand) return "on_demand";
        if (f.hidden) return "hidden";
        if (f.system) return "system";
        if (f.encrypted) return "encrypted";
        const std::string extension = extension_of(f.path);
        if (sensitive_extension(extension)) return "sensitive";
        if (std::find(policy.excluded_extensions.begin(), policy.excluded_extensions.end(), extension) !=
            policy.excluded_extensions.end())
            return "extension";
        const std::string family = family_of(f.path);
        if (family.empty()) return "type";
        if (std::find(policy.families.begin(), policy.families.end(), family) == policy.families.end())
            return "family";
        if (f.size == 0) return "empty";
        if (f.size > static_cast<uint64_t>(policy.max_file_mb) * (1ull << 20)) return "too_large";
        if (policy.max_age_days > 0 && now - f.modified > policy.max_age_days * 86400) return "too_old";
        return "";
    }

    bool path_within(const std::string& path, const std::string& folder)
    {
        const std::string p = folded(path), f = folded(folder);
        if (f.empty() || p.size() < f.size() || p.compare(0, f.size(), f) != 0) return false;
        return p.size() == f.size() || p[f.size()] == '/' || f.back() == '/';
    }

    inventory_counts walk_inventory(const inventory_scope& scope, const effective_policy& policy, int64_t now,
        const std::function<bool(const file_facts&, const std::string&)>& visit)
    {
        walker w{scope, policy, now, visit, inventory_counts(), false};
        for (const auto& root : scope.roots)
        {
            if (w.stop) break;
            if (excluded_folder(scope, root)) { ++w.counts.refused_folders; continue; }
#if defined(_WIN32)
            // A root on a local drive only: a share would be opened through the redirector of the network.
            const bool local = root.size() >= 3 && std::isalpha(static_cast<unsigned char>(root[0])) &&
                root[1] == ':' && (root[2] == '\\' || root[2] == '/');
            const DWORD a = local ? GetFileAttributesW(widen(root).c_str()) : INVALID_FILE_ATTRIBUTES;
            if (a == INVALID_FILE_ATTRIBUTES || !(a & FILE_ATTRIBUTE_DIRECTORY) || (a & FILE_ATTRIBUTE_REPARSE_POINT))
            {
                ++w.counts.refused_folders;
                continue;
            }
            w.walk(root, 0);
#else
            const int dir = open(root.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
            if (dir < 0) { ++w.counts.refused_folders; continue; }
            w.walk_fd(dir, root, 0);
#endif
        }
        return w.counts;
    }
}
}
