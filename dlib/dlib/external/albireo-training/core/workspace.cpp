// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#include "workspace.h"

#include <algorithm>
#include <set>

#include "../../albireo/common/platform.h"
#include "../../albireo/host/crypto.h"
#include "keys.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <cerrno>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace albireo
{
namespace training
{

    const std::vector<std::string>& workspace_folders()
    {
        static const std::vector<std::string> v = { "corpus", "tokens", "models", "traces", "exchange", "logs" };
        return v;
    }

    namespace
    {
        const char* const marker_name = ".albireo-training";

        std::vector<std::string> split(const std::string& path)
        {
            std::vector<std::string> out;
            size_t start = 0;
            for (;;)
            {
                const size_t slash = path.find('/', start);
                out.push_back(path.substr(start, slash == std::string::npos ? std::string::npos : slash - start));
                if (slash == std::string::npos)
                    return out;
                start = slash + 1;
            }
        }

        bool valid_name(const std::string& n)
        {
            if (n.empty() || n.size() > 128 || n[0] == '.')
                return false;
            for (char c : n)
                if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' ||
                        c == '-' || c == '_'))
                    return false;
            return true;
        }

        bool valid_session(const std::string& s)
        {
            if (s.size() != 32)
                return false;
            for (char c : s)
                if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')))
                    return false;
            return true;
        }
    }

    bool valid_relative_path(const std::string& path)
    {
        const std::vector<std::string> parts = split(path);
        if (parts.size() < 2 || parts.size() > 8)
            return false;
        const std::vector<std::string>& top = workspace_folders();
        if (std::find(top.begin(), top.end(), parts[0]) == top.end())
            return false;
        for (const std::string& p : parts)
            if (!valid_name(p))
                return false;
        return true;
    }

#if defined(_WIN32)

    // ---------------------------------------------------------------------------------------
    // Windows: every name is opened with FILE_FLAG_OPEN_REPARSE_POINT, refused when it is a
    // reparse point, and the final path of what was opened must lie under the workspace.
    // ---------------------------------------------------------------------------------------

    namespace
    {
        struct handle
        {
            HANDLE h = INVALID_HANDLE_VALUE;
            handle() {}
            explicit handle(HANDLE v) : h(v) {}
            ~handle() { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); }
            handle(const handle&) = delete;
            handle& operator=(const handle&) = delete;
            bool ok() const { return h != INVALID_HANDLE_VALUE; }
        };

        std::wstring final_of(HANDLE h)
        {
            wchar_t buf[4096];
            const DWORD n = GetFinalPathNameByHandleW(h, buf, 4096, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
            if (n == 0 || n >= 4096)
                return std::wstring();
            return std::wstring(buf, n);
        }

        bool is_reparse(HANDLE h, bool& directory)
        {
            BY_HANDLE_FILE_INFORMATION info;
            if (!GetFileInformationByHandle(h, &info))
                return true;
            directory = (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
            return (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0;
        }

        HANDLE open_dir(const std::wstring& path)
        {
            return CreateFileW(path.c_str(), FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES | SYNCHRONIZE,
                FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        }

        // The full path of the folders of parts but the last, each checked; create makes the missing ones.
        bool walk(const std::wstring& root, const std::wstring& root_final, const std::vector<std::string>& parts,
            bool create, std::vector<std::unique_ptr<handle>>& held, std::wstring& dir)
        {
            dir = root;
            for (size_t i = 0; i + 1 < parts.size(); ++i)
            {
                dir += L"\\" + widen(parts[i]);
                std::unique_ptr<handle> h(new handle(open_dir(dir)));
                if (!h->ok() && create && GetLastError() == ERROR_FILE_NOT_FOUND)
                {
                    if (!CreateDirectoryW(dir.c_str(), nullptr) && GetLastError() != ERROR_ALREADY_EXISTS)
                        return false;
                    h.reset(new handle(open_dir(dir)));
                }
                bool directory = false;
                if (!h->ok() || is_reparse(h->h, directory) || !directory)
                    return false;
                const std::wstring f = final_of(h->h);
                if (f.size() <= root_final.size() || f.compare(0, root_final.size(), root_final) != 0 ||
                    f[root_final.size()] != L'\\')
                    return false;
                held.push_back(std::move(h));
            }
            return true;
        }

        enum class removal { removed, missing, refused };
        // What the final name of an entry never completed holds (written_here()).
        enum class planned_file { absent, ours, other, unreadable };

        removal remove_by_handle(const std::wstring& path, const std::wstring& root_final, bool folder)
        {
            handle h(CreateFileW(path.c_str(), DELETE | FILE_READ_ATTRIBUTES,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                FILE_FLAG_OPEN_REPARSE_POINT | (folder ? FILE_FLAG_BACKUP_SEMANTICS : 0), nullptr));
            if (!h.ok())
            {
                const DWORD e = GetLastError();
                return e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND ? removal::missing : removal::refused;
            }
            bool directory = false;
            if (is_reparse(h.h, directory) || directory != folder)
                return removal::refused;
            const std::wstring f = final_of(h.h);
            if (f.size() <= root_final.size() || f.compare(0, root_final.size(), root_final) != 0 ||
                f[root_final.size()] != L'\\')
                return removal::refused;
            FILE_DISPOSITION_INFO d;
            d.DeleteFile = TRUE;
            return SetFileInformationByHandle(h.h, FileDispositionInfo, &d, sizeof(d)) ? removal::removed
                : removal::refused;
        }

        std::vector<std::string> names_in(const std::wstring& dir)
        {
            std::vector<std::string> out;
            WIN32_FIND_DATAW fd;
            HANDLE f = FindFirstFileW((dir + L"\\*").c_str(), &fd);
            if (f == INVALID_HANDLE_VALUE)
                return out;
            do
            {
                const std::wstring n = fd.cFileName;
                if (n != L"." && n != L"..")
                    out.push_back(narrow(n));
            } while (FindNextFileW(f, &fd));
            FindClose(f);
            return out;
        }

        // dir and the folders under it, parents before children, links and junctions not entered.
        void folders_under(const std::wstring& dir, std::vector<std::wstring>& out, size_t depth = 0)
        {
            const DWORD a = GetFileAttributesW(dir.c_str());
            if (a == INVALID_FILE_ATTRIBUTES || !(a & FILE_ATTRIBUTE_DIRECTORY) || (a & FILE_ATTRIBUTE_REPARSE_POINT))
                return;
            out.push_back(dir);
            if (depth >= 8)
                return;
            for (const std::string& n : names_in(dir))
                folders_under(dir + L"\\" + widen(n), out, depth + 1);
        }

        std::wstring root_final_of(long long root_handle)
        {
            return final_of(reinterpret_cast<HANDLE>(root_handle));
        }

        /*
            Brings to the disk the name a rename just gave: the file opened for writing and flushed, its record with
            its new name written through the log of the volume. MOVEFILE_WRITE_THROUGH holds only for a move made as a
            copy.
        */
        bool flush_name(const std::wstring& path)
        {
            handle f(CreateFileW(path.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr));
            return f.ok() && FlushFileBuffers(f.h);
        }
    }

    void workspace::create(const std::string& root, const std::string& installation_id)
    {
        const std::wstring w = widen(root);
        if (!CreateDirectoryW(w.c_str(), nullptr))
        {
            if (GetLastError() != ERROR_ALREADY_EXISTS)
                throw workspace_error("the workspace cannot be created: " + root);
            handle h(open_dir(w));
            bool directory = false;
            if (!h.ok() || is_reparse(h.h, directory) || !directory || !names_in(w).empty())
                throw workspace_error("the workspace must be a new or empty folder: " + root);
        }
        /*
            The marker is written whole under a temporary name and reaches the disk, then takes its name, which it
            never replaces, and its name reaches the disk in turn: a crash leaves no marker cut short, at most a
            temporary copy, which settle_marker() removes.
        */
        const std::wstring temp = w + L"\\" + widen(std::string(marker_name) + ".tmp-" + to_hex(random_bytes(4)));
        const std::wstring marker = w + L"\\" + widen(marker_name);
        const std::string text = installation_id + "\n";
        bool written = false;
        {
            handle f(CreateFileW(temp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL,
                nullptr));
            DWORD n = 0;
            written = f.ok() && WriteFile(f.h, text.data(), static_cast<DWORD>(text.size()), &n, nullptr) &&
                n == text.size() && FlushFileBuffers(f.h);
        }
        if (!written || !MoveFileExW(temp.c_str(), marker.c_str(), MOVEFILE_WRITE_THROUGH))
        {
            DeleteFileW(temp.c_str());
            throw workspace_error("the marker of the workspace cannot be written");
        }
        if (!flush_name(marker))
            throw workspace_error("the marker of the workspace cannot reach the disk");
    }

    void workspace::settle_marker(const std::string& root, const std::string& installation_id)
    {
        const std::wstring w = widen(root);
        bool missing = false;
        {
            handle d(open_dir(w));
            bool directory = false;
            missing = !d.ok() && GetLastError() == ERROR_FILE_NOT_FOUND;
            if (!missing && (!d.ok() || is_reparse(d.h, directory) || !directory))
                return;
        }
        if (missing)
        {
            create(root, installation_id);
            return;
        }
        const std::string copies = std::string(marker_name) + ".tmp-";
        bool marker = false, others = false;
        for (const std::string& n : names_in(w))
        {
            if (n == marker_name)
                marker = true;
            else if (n.compare(0, copies.size(), copies) == 0)
                DeleteFileW((w + L"\\" + widen(n)).c_str());
            else
                others = true;
        }
        // Nothing but the marker is left, a copy that could not be removed holding the folder as well.
        if (others || names_in(w).size() != (marker ? 1u : 0u))
            return;
        const std::wstring path = w + L"\\" + widen(marker_name);
        if (marker)
        {
            const std::string expected = installation_id + "\n";
            {
                handle m(CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                    FILE_FLAG_OPEN_REPARSE_POINT, nullptr));
                char buf[128];
                DWORD n = 0;
                bool directory = false;
                if (!m.ok() || is_reparse(m.h, directory) || directory || !ReadFile(m.h, buf, sizeof(buf), &n, nullptr))
                    return;
                // A whole marker, this one or one of another installation, stays; anything else is written again.
                const std::string held(buf, n);
                if (held.size() == expected.size() && held.back() == '\n' &&
                        held.find_first_not_of("0123456789abcdef") == expected.size() - 1)
                    return;
            }
            if (!DeleteFileW(path.c_str()))
                return;
        }
        create(root, installation_id);
    }

    workspace::workspace(const std::string& root, const std::string& installation_id, journal& j, long long budget)
        : root_(root), j_(j), budget_(budget)
    {
        HANDLE h = open_dir(widen(root));
        bool directory = false;
        if (h == INVALID_HANDLE_VALUE || is_reparse(h, directory) || !directory)
        {
            if (h != INVALID_HANDLE_VALUE)
                CloseHandle(h);
            throw workspace_error("no workspace at " + root);
        }
        root_handle_ = reinterpret_cast<long long>(h);
        handle m(CreateFileW((widen(root) + L"\\" + widen(marker_name)).c_str(), GENERIC_READ, FILE_SHARE_READ,
            nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr));
        char buf[128];
        DWORD n = 0;
        if (!m.ok() || !ReadFile(m.h, buf, sizeof(buf), &n, nullptr) ||
            std::string(buf, n) != installation_id + "\n")
        {
            CloseHandle(h);
            throw workspace_error("the folder " + root + " is no workspace of this installation");
        }
    }

    workspace::~workspace()
    {
        if (root_handle_ != -1)
            CloseHandle(reinterpret_cast<HANDLE>(root_handle_));
    }

    void workspace::write_file(const std::string& session, const std::string& path, const std::string& data)
    {
        if (!valid_relative_path(path) || !valid_session(session) || split(path).size() < 3 ||
            split(path)[1] != session)
            throw workspace_error("invalid path in the workspace: " + path);
        if (j_.registered_bytes() + static_cast<long long>(data.size()) > budget_)
            throw workspace_error("the budget of the workspace cannot hold " + path);
        const std::vector<std::string> parts = split(path);
        const std::string temp = path + ".part-" + to_hex(random_bytes(4));
        // An entry of the same path that a crash left incomplete goes first, with the file it wrote.
        file_entry stale;
        if (j_.find_file(path, stale) && !stale.complete)
            remove_file(path);
        /*
            The entry holds the size and the SHA-256 of the file before anything is written, so that a crash between
            the rename and the completion leaves a final name that remove_file() and purge() know as written here.
        */
        const std::string digest = sha256_hex(data);
        // The budget checked again with the entry, under one lock of the journal (0.10.0).
        const long long id = j_.enter_file(session, path, temp, static_cast<long long>(data.size()), digest, budget_);
        if (id < 0)
            throw workspace_error("the budget of the workspace cannot hold " + path);
        const std::wstring root_final = root_final_of(root_handle_);
        std::vector<std::unique_ptr<handle>> held;
        std::wstring dir;
        if (!walk(widen(root_), root_final, parts, true, held, dir))
        {
            j_.forget_file(id);
            throw workspace_error("the folders of " + path + " cannot be made within the workspace");
        }
        const std::wstring tw = dir + L"\\" + widen(split(temp).back());
        const std::wstring fw = dir + L"\\" + widen(parts.back());
        bool written = false;
        {
            handle f(CreateFileW(tw.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr));
            size_t done = 0;
            while (f.ok() && done < data.size())
            {
                DWORD w = 0;
                const DWORD chunk = static_cast<DWORD>(std::min<size_t>(data.size() - done, 1 << 24));
                if (!WriteFile(f.h, data.data() + done, chunk, &w, nullptr) || w == 0)
                    break;
                done += w;
            }
            written = f.ok() && done == data.size() && FlushFileBuffers(f.h);
        }
        /*
            Without MOVEFILE_REPLACE_EXISTING the final name is never replaced. A write or a rename that fails takes
            its temporary file and its entry away: the name is free again, and no purge removes a file this
            workspace did not write.
        */
        if (!written || !MoveFileExW(tw.c_str(), fw.c_str(), MOVEFILE_WRITE_THROUGH))
        {
            DeleteFileW(tw.c_str());
            j_.forget_file(id);
            throw workspace_error(written ? "the file " + path + " cannot take its name" :
                "the file " + path + " cannot be written");
        }
        /*
            A complete entry names a file whose name reached the disk. A name that a program holding the file keeps
            from the disk for a moment is tried again; past that, the entry stays incomplete, as a crash leaves it, and
            settle(), remove_file() or a new writing of the path take the file away.
        */
        bool flushed = flush_name(fw);
        for (int attempt = 0; !flushed && attempt < 10; ++attempt)
        {
            Sleep(50);
            flushed = flush_name(fw);
        }
        if (!flushed)
            throw workspace_error("the file " + path + " cannot reach the disk now");
        j_.complete_file(id, static_cast<long long>(data.size()), digest);
    }

    std::string workspace::read_file(const std::string& path, long long max_bytes)
    {
        file_entry e;
        if (!valid_relative_path(path) || !j_.find_file(path, e) || !e.complete || e.size > max_bytes)
            throw workspace_error("no complete file " + path + " in the registry");
        const std::wstring root_final = root_final_of(root_handle_);
        std::vector<std::unique_ptr<handle>> held;
        std::wstring dir;
        const std::vector<std::string> parts = split(path);
        if (!walk(widen(root_), root_final, parts, false, held, dir))
            throw workspace_error("the file " + path + " cannot be reached within the workspace");
        handle f(CreateFileW((dir + L"\\" + widen(parts.back())).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
            OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr));
        bool directory = false;
        if (!f.ok() || is_reparse(f.h, directory) || directory)
            throw workspace_error("the file " + path + " cannot be opened");
        std::string data(static_cast<size_t>(e.size), '\0');
        size_t done = 0;
        while (done < data.size())
        {
            DWORD r = 0;
            const DWORD chunk = static_cast<DWORD>(std::min<size_t>(data.size() - done, 1 << 24));
            if (!ReadFile(f.h, &data[done], chunk, &r, nullptr) || r == 0)
                break;
            done += r;
        }
        if (done != data.size() || sha256_hex(data) != e.sha256)
            throw workspace_error("the file " + path + " differs from its entry");
        return data;
    }

    namespace
    {
        removal remove_relative(const std::string& root, const std::wstring& root_final, const std::string& path)
        {
            const std::vector<std::string> parts = split(path);
            std::vector<std::unique_ptr<handle>> held;
            std::wstring dir;
            if (!walk(widen(root), root_final, parts, false, held, dir))
            {
                // A missing folder on the way means a missing file; anything else is refused.
                const DWORD e = GetLastError();
                return e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND ? removal::missing : removal::refused;
            }
            return remove_by_handle(dir + L"\\" + widen(parts.back()), root_final, false);
        }

        /*
            What the final name of an entry never completed holds: nothing, the file this workspace wrote there (the
            size and the SHA-256 the entry planned, which a crash between the rename and the completion leaves),
            another file, or a file that cannot be read now, whose entry then stays for a later removal.
        */
        planned_file written_here(const std::string& root, const std::wstring& root_final, const file_entry& e)
        {
            if (e.complete || e.sha256.empty())
                return planned_file::other;
            const std::vector<std::string> parts = split(e.path);
            std::vector<std::unique_ptr<handle>> held;
            std::wstring dir;
            if (!walk(widen(root), root_final, parts, false, held, dir))
            {
                const DWORD error = GetLastError();
                return error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND ? planned_file::absent :
                    planned_file::unreadable;
            }
            handle f(CreateFileW((dir + L"\\" + widen(parts.back())).c_str(), GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                FILE_FLAG_OPEN_REPARSE_POINT, nullptr));
            if (!f.ok())
            {
                const DWORD error = GetLastError();
                return error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND ? planned_file::absent :
                    planned_file::unreadable;
            }
            bool directory = false;
            LARGE_INTEGER size;
            if (is_reparse(f.h, directory) || directory)
                return planned_file::other;
            if (!GetFileSizeEx(f.h, &size))
                return planned_file::unreadable;
            if (size.QuadPart != e.planned)
                return planned_file::other;
            sha256_stream h;
            std::vector<char> buf(1 << 20);
            for (;;)
            {
                DWORD r = 0;
                if (!ReadFile(f.h, buf.data(), static_cast<DWORD>(buf.size()), &r, nullptr))
                    return planned_file::unreadable;
                if (r == 0)
                    break;
                h.update(buf.data(), r);
            }
            return h.hex() == e.sha256 ? planned_file::ours : planned_file::other;
        }
    }

    void workspace::remove_file(const std::string& path)
    {
        file_entry e;
        if (!j_.find_file(path, e))
            throw workspace_error("no file " + path + " in the registry");
        if (!valid_relative_path(e.path) || !valid_relative_path(e.temp))
            throw workspace_error("the entry of " + path + " leads outside the workspace");
        const std::wstring root_final = root_final_of(root_handle_);
        const removal a = remove_relative(root_, root_final, e.temp);
        const planned_file held = e.complete ? planned_file::ours : written_here(root_, root_final, e);
        const removal b = held == planned_file::ours ? remove_relative(root_, root_final, e.path) :
            held == planned_file::unreadable ? removal::refused : removal::missing;
        if (a == removal::refused || b == removal::refused)
            throw workspace_error("the file " + path + " cannot be removed from the workspace now");
        j_.forget_file(e.id);
    }

    purge_report workspace::purge(const std::string& session)
    {
        purge_report r;
        const std::wstring root_final = root_final_of(root_handle_);
        for (const file_entry& e : j_.files(session))
        {
            // An entry the registry holds against its rules is refused, and an entry never completed
            // loses its temporary name, and its final name only when it holds what the entry planned:
            // another file there is no file of this workspace, which foreign_files() then reports.
            if (!valid_relative_path(e.path) || !valid_relative_path(e.temp))
            {
                r.refused.push_back(e.path);
                continue;
            }
            const removal a = remove_relative(root_, root_final, e.temp);
            const planned_file held = e.complete ? planned_file::ours : written_here(root_, root_final, e);
            const removal b = held == planned_file::ours ? remove_relative(root_, root_final, e.path) :
                held == planned_file::unreadable ? removal::refused : removal::missing;
            if (a == removal::refused || b == removal::refused)
            {
                r.refused.push_back(e.path);
                continue;
            }
            if (b == removal::removed || a == removal::removed)
                ++r.removed;
            else
                ++r.missing;
            j_.forget_file(e.id);
        }
        r.foreign = foreign_files(session);
        // The folders of the session, from the deepest, each removed only when empty.
        for (const std::string& top : workspace_folders())
        {
            std::vector<std::wstring> folders;
            folders_under(widen(root_) + L"\\" + widen(top) + L"\\" + widen(session), folders);
            for (auto it = folders.rbegin(); it != folders.rend(); ++it)
                if (names_in(*it).empty() && remove_by_handle(*it, root_final, true) == removal::removed)
                    ++r.folders_removed;
        }
        return r;
    }

    std::vector<std::string> workspace::foreign_files(const std::string& session)
    {
        std::set<std::string> known;
        for (const file_entry& e : j_.files(session))
        {
            known.insert(e.path);
            known.insert(e.temp);
        }
        std::vector<std::string> out;
        for (const std::string& top : workspace_folders())
        {
            std::vector<std::string> stack(1, top + "/" + session);
            while (!stack.empty())
            {
                const std::string rel = stack.back();
                stack.pop_back();
                std::wstring dir = widen(root_);
                for (const std::string& part : split(rel))
                    dir += L"\\" + widen(part);
                for (const std::string& n : names_in(dir))
                {
                    const std::string p = rel + "/" + n;
                    const DWORD a = GetFileAttributesW((dir + L"\\" + widen(n)).c_str());
                    if (a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY) &&
                        !(a & FILE_ATTRIBUTE_REPARSE_POINT) && split(p).size() < 8)
                        stack.push_back(p);
                    else if (!known.count(p))
                        out.push_back(p);
                }
            }
        }
        std::sort(out.begin(), out.end());
        return out;
    }

#else

    // ---------------------------------------------------------------------------------------
    // POSIX: every folder is opened within the one before it with O_NOFOLLOW, from a
    // descriptor of the root, and every file is reached through the descriptor of its folder.
    // ---------------------------------------------------------------------------------------

    namespace
    {
        struct fd_holder
        {
            int fd = -1;
            explicit fd_holder(int v = -1) : fd(v) {}
            ~fd_holder() { if (fd >= 0) ::close(fd); }
            fd_holder(const fd_holder&) = delete;
            fd_holder& operator=(const fd_holder&) = delete;
            void reset(int v) { if (fd >= 0) ::close(fd); fd = v; }
            int release() { const int v = fd; fd = -1; return v; }
        };

        // A descriptor of the folder of the last name of parts, -1 with errno when it cannot be reached.
        int walk(int root, const std::vector<std::string>& parts, bool create)
        {
            fd_holder dir(::dup(root));
            if (dir.fd < 0)
                return -1;
            for (size_t i = 0; i + 1 < parts.size(); ++i)
            {
                int next = ::openat(dir.fd, parts[i].c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
                if (next < 0 && errno == ENOENT && create)
                {
                    if (::mkdirat(dir.fd, parts[i].c_str(), 0700) != 0 && errno != EEXIST)
                        return -1;
                    next = ::openat(dir.fd, parts[i].c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
                }
                if (next < 0)
                    return -1;
                dir.reset(next);
            }
            return dir.release();
        }

        enum class removal { removed, missing, refused };
        // What the final name of an entry never completed holds (written_here()).
        enum class planned_file { absent, ours, other, unreadable };

        removal remove_relative(int root, const std::string& path)
        {
            const std::vector<std::string> parts = split(path);
            errno = 0;
            fd_holder dir(walk(root, parts, false));
            if (dir.fd < 0)
                return errno == ENOENT ? removal::missing : removal::refused;
            struct stat st;
            if (::fstatat(dir.fd, parts.back().c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0)
                return errno == ENOENT ? removal::missing : removal::refused;
            if (!S_ISREG(st.st_mode))
                return removal::refused;
            return ::unlinkat(dir.fd, parts.back().c_str(), 0) == 0 ? removal::removed : removal::refused;
        }

        /*
            What the final name of an entry never completed holds: nothing, the file this workspace wrote there (the
            size and the SHA-256 the entry planned, which a crash between the link and the completion leaves),
            another file, or a file that cannot be read now, whose entry then stays for a later removal.
        */
        planned_file written_here(int root, const file_entry& e)
        {
            if (e.complete || e.sha256.empty())
                return planned_file::other;
            const std::vector<std::string> parts = split(e.path);
            errno = 0;
            fd_holder dir(walk(root, parts, false));
            if (dir.fd < 0)
                return errno == ENOENT ? planned_file::absent : planned_file::unreadable;
            fd_holder f(::openat(dir.fd, parts.back().c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC));
            if (f.fd < 0)
                return errno == ENOENT ? planned_file::absent : errno == ELOOP ? planned_file::other :
                    planned_file::unreadable;
            struct stat st;
            if (::fstat(f.fd, &st) != 0)
                return planned_file::unreadable;
            if (!S_ISREG(st.st_mode) || st.st_size != e.planned)
                return planned_file::other;
            sha256_stream h;
            std::vector<char> buf(1 << 20);
            for (;;)
            {
                const ssize_t n = ::read(f.fd, buf.data(), buf.size());
                if (n < 0 && errno == EINTR)
                    continue;
                if (n < 0)
                    return planned_file::unreadable;
                if (n == 0)
                    break;
                h.update(buf.data(), static_cast<size_t>(n));
            }
            return h.hex() == e.sha256 ? planned_file::ours : planned_file::other;
        }

        std::vector<std::string> names_in(int root, const std::string& rel)
        {
            std::vector<std::string> out;
            std::vector<std::string> parts = split(rel);
            parts.push_back("x");
            fd_holder dir(walk(root, parts, false));
            if (dir.fd < 0)
                return out;
            DIR* d = ::fdopendir(dir.release());
            if (!d)
                return out;
            while (struct dirent* e = ::readdir(d))
            {
                const std::string n = e->d_name;
                if (n != "." && n != "..")
                    out.push_back(n);
            }
            ::closedir(d);
            std::sort(out.begin(), out.end());
            return out;
        }

        bool write_all(int fd, const std::string& data)
        {
            size_t done = 0;
            while (done < data.size())
            {
                const ssize_t n = ::write(fd, data.data() + done, data.size() - done);
                if (n < 0 && errno == EINTR)
                    continue;
                if (n <= 0)
                    return false;
                done += static_cast<size_t>(n);
            }
            return true;
        }
    }

    void workspace::create(const std::string& root, const std::string& installation_id)
    {
        if (::mkdir(root.c_str(), 0700) != 0)
        {
            if (errno != EEXIST)
                throw workspace_error("the workspace cannot be created: " + root);
            fd_holder d(::open(root.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
            if (d.fd < 0 || !list_dir(root).empty())
                throw workspace_error("the workspace must be a new or empty folder: " + root);
        }
        fd_holder d(::open(root.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
        if (d.fd < 0)
            throw workspace_error("the workspace cannot be opened: " + root);
        /*
            The marker is written whole under a temporary name and reaches the disk, then a link gives it its name,
            which a link never replaces, and the folder reaches the disk: a crash leaves no marker cut short, at most
            a temporary copy, which settle_marker() removes.
        */
        const std::string temp = std::string(marker_name) + ".tmp-" + to_hex(random_bytes(4));
        bool written = false;
        {
            fd_holder m(::openat(d.fd, temp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600));
            written = m.fd >= 0 && write_all(m.fd, installation_id + "\n") && ::fsync(m.fd) == 0;
        }
        const bool linked = written && ::linkat(d.fd, temp.c_str(), d.fd, marker_name, 0) == 0;
        ::unlinkat(d.fd, temp.c_str(), 0);
        if (!linked || ::fsync(d.fd) != 0)
            throw workspace_error("the marker of the workspace cannot be written");
    }

    void workspace::settle_marker(const std::string& root, const std::string& installation_id)
    {
        fd_holder d(::open(root.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
        if (d.fd < 0)
        {
            if (errno == ENOENT)
                create(root, installation_id);
            return;
        }
        const std::string copies = std::string(marker_name) + ".tmp-";
        bool marker = false, others = false;
        for (const std::string& n : list_dir(root))
        {
            if (n == marker_name)
                marker = true;
            else if (n.compare(0, copies.size(), copies) == 0)
                ::unlinkat(d.fd, n.c_str(), 0);
            else
                others = true;
        }
        // Nothing but the marker is left, a copy that could not be removed holding the folder as well.
        if (others || list_dir(root).size() != (marker ? 1u : 0u))
            return;
        if (marker)
        {
            const std::string expected = installation_id + "\n";
            fd_holder m(::openat(d.fd, marker_name, O_RDONLY | O_NOFOLLOW | O_CLOEXEC));
            char buf[128];
            const ssize_t n = m.fd < 0 ? -1 : ::read(m.fd, buf, sizeof(buf));
            if (n < 0)
                return;
            // A whole marker, this one or one of another installation, stays; anything else is written again.
            const std::string held(buf, static_cast<size_t>(n));
            if (held.size() == expected.size() && held.back() == '\n' &&
                    held.find_first_not_of("0123456789abcdef") == expected.size() - 1)
                return;
            if (::unlinkat(d.fd, marker_name, 0) != 0)
                return;
        }
        create(root, installation_id);
    }

    workspace::workspace(const std::string& root, const std::string& installation_id, journal& j, long long budget)
        : root_(root), j_(j), budget_(budget)
    {
        fd_holder d(::open(root.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
        if (d.fd < 0)
            throw workspace_error("no workspace at " + root);
        fd_holder m(::openat(d.fd, marker_name, O_RDONLY | O_NOFOLLOW | O_CLOEXEC));
        char buf[128];
        const ssize_t n = m.fd < 0 ? -1 : ::read(m.fd, buf, sizeof(buf));
        if (n <= 0 || std::string(buf, static_cast<size_t>(n)) != installation_id + "\n")
            throw workspace_error("the folder " + root + " is no workspace of this installation");
        root_handle_ = d.release();
    }

    workspace::~workspace()
    {
        if (root_handle_ >= 0)
            ::close(static_cast<int>(root_handle_));
    }

    void workspace::write_file(const std::string& session, const std::string& path, const std::string& data)
    {
        if (!valid_relative_path(path) || !valid_session(session) || split(path).size() < 3 ||
            split(path)[1] != session)
            throw workspace_error("invalid path in the workspace: " + path);
        if (j_.registered_bytes() + static_cast<long long>(data.size()) > budget_)
            throw workspace_error("the budget of the workspace cannot hold " + path);
        const std::vector<std::string> parts = split(path);
        const std::string temp = path + ".part-" + to_hex(random_bytes(4));
        const std::string temp_name = split(temp).back();
        // An entry of the same path that a crash left incomplete goes first, with the file it wrote.
        file_entry stale;
        if (j_.find_file(path, stale) && !stale.complete)
            remove_file(path);
        /*
            The entry holds the size and the SHA-256 of the file before anything is written, so that a crash between
            the link and the completion leaves a final name that remove_file() and purge() know as written here.
        */
        const std::string digest = sha256_hex(data);
        // The budget checked again with the entry, under one lock of the journal (0.10.0).
        const long long id = j_.enter_file(session, path, temp, static_cast<long long>(data.size()), digest, budget_);
        if (id < 0)
            throw workspace_error("the budget of the workspace cannot hold " + path);
        fd_holder dir(walk(static_cast<int>(root_handle_), parts, true));
        if (dir.fd < 0)
        {
            j_.forget_file(id);
            throw workspace_error("the folders of " + path + " cannot be made within the workspace");
        }
        bool written = false;
        {
            fd_holder f(::openat(dir.fd, temp_name.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC,
                0600));
            written = f.fd >= 0 && write_all(f.fd, data) && ::fsync(f.fd) == 0;
        }
        /*
            A link and then the removal of the temporary name: the final name is never replaced. A write or a link that
            fails takes its temporary file and its entry away: the name is free again, and no purge removes a file
            this workspace did not write.
        */
        if (!written || ::linkat(dir.fd, temp_name.c_str(), dir.fd, parts.back().c_str(), 0) != 0)
        {
            ::unlinkat(dir.fd, temp_name.c_str(), 0);
            j_.forget_file(id);
            throw workspace_error(written ? "the file " + path + " cannot take its name" :
                "the file " + path + " cannot be written");
        }
        ::unlinkat(dir.fd, temp_name.c_str(), 0);
        ::fsync(dir.fd);
        j_.complete_file(id, static_cast<long long>(data.size()), digest);
    }

    std::string workspace::read_file(const std::string& path, long long max_bytes)
    {
        file_entry e;
        if (!valid_relative_path(path) || !j_.find_file(path, e) || !e.complete || e.size > max_bytes)
            throw workspace_error("no complete file " + path + " in the registry");
        const std::vector<std::string> parts = split(path);
        fd_holder dir(walk(static_cast<int>(root_handle_), parts, false));
        fd_holder f(dir.fd < 0 ? -1 : ::openat(dir.fd, parts.back().c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC));
        struct stat st;
        if (f.fd < 0 || ::fstat(f.fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size != e.size)
            throw workspace_error("the file " + path + " cannot be opened");
        std::string data(static_cast<size_t>(e.size), '\0');
        size_t done = 0;
        while (done < data.size())
        {
            const ssize_t n = ::read(f.fd, &data[done], data.size() - done);
            if (n < 0 && errno == EINTR)
                continue;
            if (n <= 0)
                break;
            done += static_cast<size_t>(n);
        }
        if (done != data.size() || sha256_hex(data) != e.sha256)
            throw workspace_error("the file " + path + " differs from its entry");
        return data;
    }

    void workspace::remove_file(const std::string& path)
    {
        file_entry e;
        if (!j_.find_file(path, e))
            throw workspace_error("no file " + path + " in the registry");
        if (!valid_relative_path(e.path) || !valid_relative_path(e.temp))
            throw workspace_error("the entry of " + path + " leads outside the workspace");
        const removal a = remove_relative(static_cast<int>(root_handle_), e.temp);
        const planned_file held = e.complete ? planned_file::ours : written_here(static_cast<int>(root_handle_), e);
        const removal b = held == planned_file::ours ? remove_relative(static_cast<int>(root_handle_), e.path) :
            held == planned_file::unreadable ? removal::refused : removal::missing;
        if (a == removal::refused || b == removal::refused)
            throw workspace_error("the file " + path + " cannot be removed from the workspace now");
        j_.forget_file(e.id);
    }

    purge_report workspace::purge(const std::string& session)
    {
        purge_report r;
        const int root = static_cast<int>(root_handle_);
        for (const file_entry& e : j_.files(session))
        {
            if (!valid_relative_path(e.path) || !valid_relative_path(e.temp))
            {
                r.refused.push_back(e.path);
                continue;
            }
            // An entry never completed loses its final name only when it holds what the entry planned.
            const removal a = remove_relative(root, e.temp);
            const planned_file held = e.complete ? planned_file::ours : written_here(root, e);
            const removal b = held == planned_file::ours ? remove_relative(root, e.path) :
                held == planned_file::unreadable ? removal::refused : removal::missing;
            if (a == removal::refused || b == removal::refused)
            {
                r.refused.push_back(e.path);
                continue;
            }
            if (a == removal::removed || b == removal::removed)
                ++r.removed;
            else
                ++r.missing;
            j_.forget_file(e.id);
        }
        r.foreign = foreign_files(session);
        // The folders of the session, from the deepest, each removed only when empty.
        for (const std::string& top : workspace_folders())
        {
            fd_holder t(::openat(root, top.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
            if (t.fd < 0)
                continue;
            std::vector<std::string> stack(1, session);
            std::vector<std::string> order;
            while (!stack.empty())
            {
                const std::string rel = stack.back();
                stack.pop_back();
                order.push_back(rel);
                for (const std::string& n : names_in(root, top + "/" + rel))
                {
                    struct stat st;
                    std::vector<std::string> parts = split(top + "/" + rel + "/" + n);
                    fd_holder parent(walk(root, parts, false));
                    if (parent.fd >= 0 && ::fstatat(parent.fd, n.c_str(), &st, AT_SYMLINK_NOFOLLOW) == 0 &&
                        S_ISDIR(st.st_mode))
                        stack.push_back(rel + "/" + n);
                }
            }
            for (auto it = order.rbegin(); it != order.rend(); ++it)
            {
                std::vector<std::string> parts = split(top + "/" + *it);
                fd_holder parent(walk(root, parts, false));
                if (parent.fd >= 0 && ::unlinkat(parent.fd, parts.back().c_str(), AT_REMOVEDIR) == 0)
                    ++r.folders_removed;
            }
        }
        return r;
    }

    std::vector<std::string> workspace::foreign_files(const std::string& session)
    {
        std::set<std::string> known;
        for (const file_entry& e : j_.files(session))
        {
            known.insert(e.path);
            known.insert(e.temp);
        }
        std::vector<std::string> out;
        const int root = static_cast<int>(root_handle_);
        for (const std::string& top : workspace_folders())
        {
            std::vector<std::string> stack(1, top + "/" + session);
            while (!stack.empty())
            {
                const std::string rel = stack.back();
                stack.pop_back();
                for (const std::string& n : names_in(root, rel))
                {
                    const std::string p = rel + "/" + n;
                    std::vector<std::string> parts = split(p);
                    fd_holder parent(walk(root, parts, false));
                    struct stat st;
                    if (parent.fd >= 0 && ::fstatat(parent.fd, n.c_str(), &st, AT_SYMLINK_NOFOLLOW) == 0 &&
                        S_ISDIR(st.st_mode))
                        stack.push_back(p);
                    else if (!known.count(p))
                        out.push_back(p);
                }
            }
        }
        std::sort(out.begin(), out.end());
        return out;
    }

#endif

    settle_report workspace::settle()
    {
        settle_report r;
        for (const file_entry& e : j_.files())
        {
            if (e.complete)
                continue;
            try
            {
                remove_file(e.path);
                ++r.removed;
            }
            catch (const workspace_error&)
            {
                r.kept.push_back(e.path);
            }
        }
        return r;
    }

}
}
