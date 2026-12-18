// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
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

#if defined(_WIN32)
        /*
            A root of an inventory on Windows (D20): a folder of a fixed drive, which is no link itself, and that
            Windows opens as the very path named (opened_as_named()), so that a junction or a link among its parents,
            which would lead to another drive, a share or anywhere else, refuses it, as a short name (8.3) among its
            folders does, the exclusions being matched against the long names the walk meets (long_path()). A share,
            or a letter that names one, would be opened through the redirector of the network, and a removable drive
            is left out as the network is (section 6), whoever named the folder.
        */
        bool fixed_root(const std::string& root)
        {
            if (root.size() < 3 || !std::isalpha(static_cast<unsigned char>(root[0])) || root[1] != ':' ||
                    (root[2] != '\\' && root[2] != '/'))
                return false;
            if (GetDriveTypeW(widen(root.substr(0, 2) + "\\").c_str()) != DRIVE_FIXED)
                return false;
            std::wstring named = widen(root);
            std::replace(named.begin(), named.end(), L'/', L'\\');
            while (named.size() > 3 && named.back() == L'\\')
                named.pop_back();
            const HANDLE h = CreateFileW(named.c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE |
                FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
                nullptr);
            if (h == INVALID_HANDLE_VALUE)
                return false;
            BY_HANDLE_FILE_INFORMATION info = {};
            const bool ok = GetFileInformationByHandle(h, &info) &&
                (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) &&
                !(info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) && opened_as_named(h, narrow(named));
            CloseHandle(h);
            return ok;
        }
#endif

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
            size_t rank = 0;    // of the root walked
            /*
                The names from the root to the file after which the walk resumes (0.15.0), while the walk has not
                passed that file: at each depth, a name before the one of the path is passed by, the one of the path
                is entered (a folder) or passed by (the file itself), and any later name ends the resumption.
            */
            std::vector<std::string> after;
            bool resuming = false;

            // Whether the entry name at depth is passed by, and *inside whether it is a folder of the path to enter.
            bool passed_by(const std::string& name, size_t depth, bool folder, bool* inside)
            {
                *inside = false;
                if (!resuming || depth >= after.size())
                    return false;
                const int order = name.compare(after[depth]);
                if (order < 0)
                    return true;
                if (order > 0)
                {
                    resuming = false;
                    return false;
                }
                if (depth + 1 == after.size())
                {
                    // The file listed last; a folder that took its name comes after it, walked as usual.
                    resuming = false;
                    return !folder;
                }
                if (!folder)
                {
                    resuming = false;
                    return false;
                }
                *inside = true;
                return false;
            }

            bool file(file_facts& f)
            {
                if (counts.files >= scope.max_files) { stop = true; return false; }
                ++counts.files;
                f.root = rank;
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
                    bool inside = false;
                    if (passed_by(e.first, depth, (a & FILE_ATTRIBUTE_DIRECTORY) != 0, &inside))
                        continue;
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
                            if (inside)
                                resuming = false;
                            continue;
                        }
                        walk(path, depth + 1);
                        // Past the folder of the file listed last, the walk goes on as usual.
                        if (inside)
                            resuming = false;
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
                    bool inside = false;
                    if (passed_by(name, depth, S_ISDIR(st.st_mode), &inside))
                        continue;
                    const std::string path = join(folder, name);
                    const bool hidden = name[0] == '.';
                    if (S_ISDIR(st.st_mode))
                    {
                        const int sub = hidden || depth + 1 > scope.max_depth || excluded_folder(scope, path) ? -1 :
                            openat(dirfd(d), name.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
                        if (sub < 0)
                        {
                            ++counts.refused_folders;
                            if (inside)
                                resuming = false;
                            continue;
                        }
                        walk_fd(sub, path, depth + 1);
                        // Past the folder of the file listed last, the walk goes on as usual.
                        if (inside)
                            resuming = false;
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

#if defined(_WIN32)
    bool opened_as_named(void* handle, const std::string& path)
    {
        if (path.size() < 3 || !std::isalpha(static_cast<unsigned char>(path[0])) || path[1] != ':')
            return false;
        wchar_t device[MAX_PATH] = {};
        if (!QueryDosDeviceW(widen(path.substr(0, 2)).c_str(), device, MAX_PATH))
            return false;
        std::wstring named = std::wstring(device) + widen(path.substr(2));
        std::replace(named.begin(), named.end(), L'/', L'\\');
        while (named.size() > 1 && named.back() == L'\\')
            named.pop_back();
        std::vector<wchar_t> opened(32768);
        const DWORD n = GetFinalPathNameByHandleW(static_cast<HANDLE>(handle), opened.data(),
            static_cast<DWORD>(opened.size()), FILE_NAME_NORMALIZED | VOLUME_NAME_NT);
        if (n == 0 || n >= opened.size())
            return false;
        std::wstring at(opened.data(), n);
        while (at.size() > 1 && at.back() == L'\\')
            at.pop_back();
        return CompareStringOrdinal(at.c_str(), -1, named.c_str(), -1, TRUE) == CSTR_EQUAL;
    }

    std::string long_path(const std::string& path, bool* unlisted)
    {
        if (unlisted)
            *unlisted = false;
        if (path.size() < 3 || !std::isalpha(static_cast<unsigned char>(path[0])) || path[1] != ':' ||
            (path[2] != '\\' && path[2] != '/'))
            return path;
        std::wstring named = widen(path);
        std::replace(named.begin(), named.end(), L'/', L'\\');
        /*
            Each folder as Windows lists it in its parent, from the root of the drive down, none entered before it is
            known to be no link; from a folder that cannot be written out, the rest of the path as named.
        */
        std::wstring out = named.substr(0, 3);
        size_t start = 3;
        while (start < named.size())
        {
            size_t end = named.find(L'\\', start);
            if (end == std::wstring::npos)
                end = named.size();
            const std::wstring part = named.substr(start, end - start);
            if (part.empty() || part.find_first_of(L"*?") != std::wstring::npos)
                return narrow(out + named.substr(start));
            WIN32_FIND_DATAW found = {};
            const std::wstring at = L"\\\\?\\" + out + part;
            const HANDLE h = FindFirstFileExW(at.c_str(), FindExInfoBasic, &found, FindExSearchNameMatch, nullptr, 0);
            if (h == INVALID_HANDLE_VALUE)
            {
                /*
                    A missing name, or a name that cannot be a folder there, leaves nothing to walk under it; a folder
                    that cannot be listed hides those below.
                */
                const DWORD error = GetLastError();
                if (unlisted && error != ERROR_FILE_NOT_FOUND && error != ERROR_PATH_NOT_FOUND &&
                    error != ERROR_DIRECTORY && error != ERROR_INVALID_NAME && error != ERROR_BAD_PATHNAME)
                    *unlisted = true;
                return narrow(out + named.substr(start));
            }
            FindClose(h);
            // A link or a junction is never entered: the rest stays as named, which the walk refuses.
            if (found.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)
                return narrow(out + named.substr(start));
            out += found.cFileName;
            if (end < named.size())
                out += L'\\';
            start = end + 1;
        }
        return narrow(out);
    }
#endif

    namespace
    {
        // The folders of a path, its drive or root first, whatever its separators.
        std::vector<std::string> folders_of_path(const std::string& path)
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

        bool short_shape(const std::string& name)
        {
            const size_t tilde = name.find('~');
            return tilde != std::string::npos && tilde + 1 < name.size() &&
                std::isdigit(static_cast<unsigned char>(name[tilde + 1]));
        }
    }

    bool holds_short_name(const std::string& path)
    {
        for (const std::string& part : folders_of_path(path))
            if (short_shape(part))
                return true;
        return false;
    }

    bool may_meet(const std::string& folder, const std::string& root)
    {
        const std::vector<std::string> a = folders_of_path(folder), b = folders_of_path(root);
        if (a.empty() || b.empty())
            return false;
        for (size_t i = 0; i < std::min(a.size(), b.size()); ++i)
            if ((i == 0 || !short_shape(a[i])) && folded(a[i]) != folded(b[i]))
                return false;
        return true;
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
        walker w{scope, policy, now, visit, inventory_counts(), false, 0, std::vector<std::string>(), false};
        const auto refused_root = [&](size_t rank) {
            ++w.counts.refused_folders;
            ++w.counts.refused_roots;
            if (w.counts.refused_ranks.size() < 256)
                w.counts.refused_ranks.push_back(rank);
        };
        for (size_t rank = 0; rank < scope.roots.size(); ++rank)
        {
            const std::string& root = scope.roots[rank];
            if (w.stop) break;
            /*
                A root that an exclusion covers reads nothing either, which its rank tells as for a root missing
                (0.14.0): a folder of a master written out inside a folder the walk never enters, the folder of
                OneDrive where Windows moved the documents, is no folder this computer reads.
            */
            if (excluded_folder(scope, root))
            {
                ++w.counts.refused_folders;
                if (w.counts.refused_ranks.size() < 256)
                    w.counts.refused_ranks.push_back(rank);
                continue;
            }
#if defined(_WIN32)
            // A folder of a fixed drive that no link leads to (fixed_root()).
            if (!fixed_root(root))
            {
                refused_root(rank);
                continue;
            }
#else
            const int dir = open(root.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
            if (dir < 0)
            {
                refused_root(rank);
                continue;
            }
#endif
            // A walk that resumes (0.15.0) checks the roots before its own, and walks none of them.
            if (rank < scope.resume_root)
            {
#if !defined(_WIN32)
                close(dir);
#endif
                continue;
            }
            w.rank = rank;
            w.after.clear();
            w.resuming = false;
            if (rank == scope.resume_root && !scope.resume_path.empty() && path_within(scope.resume_path, root) &&
                    folded(scope.resume_path) != folded(root))
            {
                // The names below the root, the separators of either kind.
                const std::string below = scope.resume_path.substr(root.size());
                std::string name;
                for (const char c : below)
                {
#if defined(_WIN32)
                    const bool separator = c == '\\' || c == '/';
#else
                    const bool separator = c == '/';
#endif
                    if (!separator)
                        name += c;
                    else if (!name.empty())
                    {
                        w.after.push_back(name);
                        name.clear();
                    }
                }
                if (!name.empty())
                    w.after.push_back(name);
                w.resuming = !w.after.empty();
            }
#if defined(_WIN32)
            w.walk(root, 0);
#else
            w.walk_fd(dir, root, 0);
#endif
        }
        return w.counts;
    }
}
}
