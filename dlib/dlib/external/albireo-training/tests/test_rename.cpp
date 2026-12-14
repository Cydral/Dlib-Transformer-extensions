// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    The renames of an export through the handles of its files (windows/file_rename.h), made as the service makes
    them (client_folder in host/service.cpp): the folder held open without sharing its deletion, each new file
    created under a name drawn and deleted with its handle until it takes its name (in a folder of the network,
    only once a step fails), the current folder of the process being the system folder, as for a service, and each
    rename naming its name beside the handle of the folder held, or its full path in a folder of the network. A new
    file takes its name; a file of that name goes aside, the new one takes the name and the former one goes; a
    rename never replaces a file; an export undone gives the former file its name again; a request too small, an
    empty name and a name that holds a separator are refused; one request serves names of every length; a rename to
    a full path, beyond MAX_PATH as well, takes its name. The cases run in a new folder within the folder given, by
    default the temporary folder of the account, and remove it; the line before the last tells what the rename of
    the versions before 0.10.0, a name given to SetFileInformationByHandle beside the handle of the folder, does
    there. Windows alone.

        test_rename [folder]
*/
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../windows/file_rename.h"

namespace win = albireo::training::win;

namespace
{
    int failures = 0;

    void check(bool ok, const std::string& what)
    {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
        if (!ok)
            ++failures;
    }

    // A handle closed at the end of its scope.
    class handle
    {
    public:
        explicit handle(HANDLE h = INVALID_HANDLE_VALUE) : h_(h) {}
        handle(const handle&) = delete;
        handle& operator=(const handle&) = delete;
        ~handle() { close(); }

        HANDLE get() const { return h_; }
        bool valid() const { return h_ != INVALID_HANDLE_VALUE && h_ != nullptr; }

        void close()
        {
            if (valid())
                CloseHandle(h_);
            h_ = INVALID_HANDLE_VALUE;
        }

    private:
        HANDLE h_;
    };

    // UTF-8 of a path, for the messages.
    std::string narrow(const std::wstring& w)
    {
        if (w.empty())
            return std::string();
        const int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()), nullptr, 0, nullptr,
            nullptr);
        std::string s(n > 0 ? static_cast<size_t>(n) : 0, '\0');
        if (n > 0)
            WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()), &s[0], n, nullptr, nullptr);
        return s;
    }

    // The path of an open file or folder as Windows resolved it, in the form \\?\..., or an empty path.
    std::wstring resolved(HANDLE h)
    {
        std::vector<wchar_t> buffer(MAX_PATH + 1);
        DWORD n = GetFinalPathNameByHandleW(h, buffer.data(), static_cast<DWORD>(buffer.size()),
            FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
        if (n >= buffer.size())
        {
            buffer.resize(n + 1);
            n = GetFinalPathNameByHandleW(h, buffer.data(), static_cast<DWORD>(buffer.size()),
                FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
        }
        return n == 0 || n >= buffer.size() ? std::wstring() : std::wstring(buffer.data(), n);
    }

    // Whether the file of that handle goes with its last handle, as the export sets it.
    bool set_deleted(HANDLE file, bool deleted)
    {
        FILE_DISPOSITION_INFO gone = { static_cast<BOOLEAN>(deleted ? TRUE : FALSE) };
        return SetFileInformationByHandle(file, FileDispositionInfo, &gone, sizeof(gone)) != 0;
    }

    bool exists(const std::wstring& path)
    {
        return GetFileAttributesW(path.c_str()) != INVALID_FILE_ATTRIBUTES;
    }

    // The bytes of the file of path, or "(none)" when it cannot be read.
    std::string content_of(const std::wstring& path)
    {
        handle h(CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL, nullptr));
        if (!h.valid())
            return "(none)";
        char buffer[256];
        DWORD got = 0;
        if (!ReadFile(h.get(), buffer, sizeof(buffer), &got, nullptr))
            return "(none)";
        return std::string(buffer, got);
    }

    // A file written whole under path, as an earlier export left it.
    bool written(const std::wstring& path, const std::string& content)
    {
        handle h(CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr));
        DWORD put = 0;
        return h.valid() && WriteFile(h.get(), content.data(), static_cast<DWORD>(content.size()), &put, nullptr) &&
            put == content.size();
    }

    /*
        A file of the export staged under path as the service stages it, holding content: deleted with its handle
        but in a folder of the network, whose redirector may refuse the writes of such a file.
    */
    HANDLE staged(const std::wstring& path, const std::string& content, bool remote)
    {
        HANDLE h = CreateFileW(path.c_str(), GENERIC_WRITE | DELETE | SYNCHRONIZE, 0, nullptr, CREATE_NEW,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        if (h == INVALID_HANDLE_VALUE)
            return h;
        DWORD put = 0;
        if ((!remote && !set_deleted(h, true)) ||
                !WriteFile(h, content.data(), static_cast<DWORD>(content.size()), &put, nullptr) ||
                put != content.size() || !FlushFileBuffers(h))
        {
            set_deleted(h, true);
            CloseHandle(h);
            return INVALID_HANDLE_VALUE;
        }
        return h;
    }

    // A file of the folder opened as the export sets it aside: the right to delete, its deletion shared with none.
    HANDLE former(const std::wstring& path)
    {
        return CreateFileW(path.c_str(), DELETE | SYNCHRONIZE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
            OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    }

    // The folder of the cases, held as the export holds it, and the rename the export makes in it.
    struct folder_held
    {
        HANDLE handle;
        std::wstring dir;   // as Windows resolved it, in the form \\?\..., without a separator at its end
        bool remote;

        std::wstring path(const std::wstring& name) const
        {
            return dir + L"\\" + name;
        }

        // The room of a rename to name: of the name, or of its full path in a folder of the network.
        size_t room(const std::wstring& name) const
        {
            return win::rename_room(remote ? path(name).size() : name.size());
        }

        bool rename(HANDLE file, const std::wstring& name, std::vector<unsigned long long>& request) const
        {
            return remote ? win::rename_to(file, path(name), request) : win::rename_within(file, handle, name,
                request);
        }
    };

    // Gives a staged file the name name as the export does: its deletion cancelled, then its rename.
    bool place(const folder_held& f, HANDLE file, const std::wstring& name, std::vector<unsigned long long>& request)
    {
        if (set_deleted(file, false) && f.rename(file, name, request))
            return true;
        const DWORD why = GetLastError();
        set_deleted(file, true);
        SetLastError(why);
        return false;
    }

    /*
        The rename of the versions before 0.10.0: the name alone, given to SetFileInformationByHandle beside the
        handle of the folder held. Returns 0 when the file took a name, the error of Windows otherwise.
    */
    DWORD former_form(HANDLE file, HANDLE folder, const std::wstring& name)
    {
        std::vector<unsigned long long> buffer((sizeof(FILE_RENAME_INFO) + (name.size() + 1) * sizeof(wchar_t)) /
            sizeof(unsigned long long) + 1, 0ull);
        FILE_RENAME_INFO* info = reinterpret_cast<FILE_RENAME_INFO*>(buffer.data());
        info->RootDirectory = folder;
        info->FileNameLength = static_cast<DWORD>(name.size() * sizeof(wchar_t));
        std::memcpy(info->FileName, name.c_str(), name.size() * sizeof(wchar_t));
        return SetFileInformationByHandle(file, FileRenameInfo, info, static_cast<DWORD>(buffer.size() *
            sizeof(unsigned long long))) ? 0 : GetLastError();
    }

    // The error of a case that failed, for its line.
    std::string error_of(bool ok, DWORD why)
    {
        return ok ? std::string() : " (error " + std::to_string(why) + ")";
    }

    void cases(const folder_held& f)
    {
        const std::string form = f.remote ? " to its full path" : " beside the handle of the folder";
        // A new file takes its name.
        {
            std::vector<unsigned long long> request(f.room(L"parameters.bin"));
            handle file(staged(f.path(L".albireo-training-1.partial"), "parameters 1", f.remote));
            const bool placed = file.valid() && place(f, file.get(), L"parameters.bin", request);
            const DWORD why = placed ? 0 : GetLastError();
            file.close();
            check(placed && content_of(f.path(L"parameters.bin")) == "parameters 1" &&
                !exists(f.path(L".albireo-training-1.partial")), "a new file takes its name through its handle" +
                form + error_of(placed, why));
        }

        // A file of that name goes aside, the new one takes the name, then the former one goes.
        {
            const std::wstring target = f.path(L"report.json");
            std::vector<unsigned long long> request(f.room(L".albireo-training-2.partial"));
            const bool before = written(target, "report 1");
            handle file(staged(f.path(L".albireo-training-3.partial"), "report 2", f.remote));
            handle old(former(target));
            const bool in_place = old.valid() && resolved(old.get()) == target;
            const bool set_aside = in_place && f.rename(old.get(), L".report.json.former-1", request);
            const DWORD why = set_aside ? 0 : GetLastError();
            const bool placed = set_aside && file.valid() && place(f, file.get(), L"report.json", request);
            file.close();
            const bool left = placed && f.rename(old.get(), L".albireo-training-2.partial", request);
            const bool deleted = left && set_deleted(old.get(), true);
            old.close();
            check(before && in_place && set_aside && placed && left && deleted && content_of(target) == "report 2" &&
                !exists(f.path(L".report.json.former-1")) && !exists(f.path(L".albireo-training-2.partial")),
                "a file of that name goes aside, the new one takes the name and the former one goes" +
                error_of(set_aside, why));
        }

        // A rename never replaces a file.
        {
            const std::wstring target = f.path(L"model.gguf");
            std::vector<unsigned long long> request(f.room(L"model.gguf"));
            const bool before = written(target, "model 1");
            handle file(staged(f.path(L".albireo-training-4.partial"), "model 2", f.remote));
            const bool placed = file.valid() && place(f, file.get(), L"model.gguf", request);
            const DWORD why = placed ? 0 : GetLastError();
            file.close();
            DeleteFileW(f.path(L".albireo-training-4.partial").c_str());
            check(before && !placed && why == ERROR_ALREADY_EXISTS && content_of(target) == "model 1",
                "a rename to the name of a file fails with error 183 and leaves the file" +
                error_of(why == ERROR_ALREADY_EXISTS, why));
        }

        // An export undone: the new file leaves the name and goes, the former one takes its name again.
        {
            const std::wstring target = f.path(L"parameters.bin");
            std::vector<unsigned long long> request(f.room(L".albireo-training-5.partial"));
            handle file(staged(f.path(L".albireo-training-6.partial"), "parameters 2", f.remote));
            handle old(former(target));
            const bool set_aside = old.valid() && f.rename(old.get(), L".parameters.bin.former-1", request);
            const bool placed = set_aside && file.valid() && place(f, file.get(), L"parameters.bin", request);
            const bool left = placed && f.rename(file.get(), L".albireo-training-5.partial", request);
            const bool deleted = left && set_deleted(file.get(), true);
            file.close();
            const bool back = set_aside && f.rename(old.get(), L"parameters.bin", request);
            old.close();
            check(set_aside && placed && left && deleted && back && content_of(target) == "parameters 1" &&
                !exists(f.path(L".parameters.bin.former-1")) && !exists(f.path(L".albireo-training-5.partial")),
                "an export undone gives the former file its name again");
        }

        // A request too small, an empty name and a name that holds a separator are refused.
        {
            std::vector<unsigned long long> short_request(f.room(L"small.bin") - 1);
            std::vector<unsigned long long> request(f.room(L"..\\small.bin"));
            handle file(staged(f.path(L".albireo-training-7.partial"), "small", f.remote));
            const bool cleared = file.valid() && set_deleted(file.get(), false);
            const bool too_small = cleared && !f.rename(file.get(), L"small.bin", short_request) &&
                GetLastError() == ERROR_FILENAME_EXCED_RANGE;
            const bool empty = cleared && !(f.remote ? win::rename_to(file.get(), std::wstring(), request) :
                win::rename_within(file.get(), f.handle, std::wstring(), request));
            const bool outside = cleared && (f.remote || (!win::rename_within(file.get(), f.handle,
                L"..\\small.bin", request) && GetLastError() == ERROR_INVALID_NAME));
            const bool kept = file.valid() && resolved(file.get()) == f.path(L".albireo-training-7.partial");
            if (file.valid())
                set_deleted(file.get(), true);
            file.close();
            check(too_small && empty && outside && kept && !exists(f.path(L"small.bin")),
                "a request too small, an empty name and a name that holds a separator are refused, the file keeping "
                "its name");
        }

        // One request for names of every length: the longest first, then a short one.
        {
            const std::wstring long_name = std::wstring(180, L'n') + L".partial";
            std::vector<unsigned long long> request(f.room(long_name));
            handle file(staged(f.path(L".albireo-training-8.partial"), "short", f.remote));
            const bool first = file.valid() && place(f, file.get(), long_name, request);
            const bool second = first && f.rename(file.get(), L"a.bin", request);
            const bool named = second && resolved(file.get()) == f.path(L"a.bin");
            file.close();
            check(first && second && named && content_of(f.path(L"a.bin")) == "short" && !exists(f.path(long_name)),
                "one request serves a long name, then a short one, which ends where its name ends");
            DeleteFileW(f.path(L"a.bin").c_str());
        }

        // A rename to a full path, beyond MAX_PATH.
        {
            const std::wstring d = f.path(std::wstring(100, L'd'));
            const std::wstring e = d + L"\\" + std::wstring(100, L'e');
            const std::wstring deep = e + L"\\" + std::wstring(100, L'f');
            const bool made = CreateDirectoryW(d.c_str(), nullptr) && CreateDirectoryW(e.c_str(), nullptr) &&
                CreateDirectoryW(deep.c_str(), nullptr);
            const std::wstring target = deep + L"\\parameters.bin";
            std::vector<unsigned long long> request(win::rename_room(target.size()));
            handle file(made ? staged(deep + L"\\.albireo-training-9.partial", "deep", f.remote) :
                INVALID_HANDLE_VALUE);
            const bool placed = file.valid() && set_deleted(file.get(), false) &&
                win::rename_to(file.get(), target, request);
            const DWORD why = placed ? 0 : GetLastError();
            if (!placed && file.valid())
                set_deleted(file.get(), true);
            file.close();
            check(made && target.size() > MAX_PATH && placed && content_of(target) == "deep",
                "a rename to a full path of " + std::to_string(target.size()) + " characters, beyond MAX_PATH, "
                "takes its name" + error_of(placed, why));
            DeleteFileW(target.c_str());
        }
    }
}

int main()
{
    // The folder given, as the command line of Windows writes it, or the temporary folder of the account.
    std::wstring base;
    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (argv && argc > 1)
        base = argv[1];
    if (argv)
        LocalFree(argv);
    if (base.empty())
    {
        wchar_t temp[MAX_PATH + 1] = {};
        const DWORD n = GetTempPathW(MAX_PATH + 1, temp);
        if (n > 0 && n <= MAX_PATH)
            base.assign(temp, n);
    }
    while (!base.empty() && (base.back() == L'\\' || base.back() == L'/'))
        base.pop_back();
    std::wstring folder;
    for (int attempt = 0; attempt < 16 && folder.empty(); ++attempt)
    {
        const std::wstring name = base + L"\\albireo-training-test-rename-" + std::to_wstring(GetCurrentProcessId()) +
            L"-" + std::to_wstring((GetTickCount64() + static_cast<ULONGLONG>(attempt)) % 100000);
        if (CreateDirectoryW(name.c_str(), nullptr))
            folder = name;
    }
    if (folder.empty())
    {
        std::printf("FAIL no folder can be created in %s (error %lu)\nFAILED: 1 failure(s)\n", narrow(base).c_str(),
            GetLastError());
        return 1;
    }
    // The folder of the cases by its full path, read while the current folder is still the one of the command line.
    std::vector<wchar_t> full(32768);
    const DWORD full_length = GetFullPathNameW(folder.c_str(), static_cast<DWORD>(full.size()), full.data(), nullptr);
    if (full_length > 0 && full_length < full.size())
        folder.assign(full.data(), full_length);

    // The folder held as the export holds it, named by the path Windows resolved, and the current folder of a
    // service.
    handle held(CreateFileW(folder.c_str(), FILE_LIST_DIRECTORY | FILE_TRAVERSE | FILE_READ_ATTRIBUTES | SYNCHRONIZE,
        FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS |
        FILE_FLAG_OPEN_REPARSE_POINT, nullptr));
    std::wstring dir = held.valid() ? resolved(held.get()) : std::wstring();
    while (!dir.empty() && dir.back() == L'\\')
        dir.pop_back();
    wchar_t system[MAX_PATH + 1] = {};
    const UINT system_length = GetSystemDirectoryW(system, MAX_PATH + 1);
    const folder_held f = { held.get(), dir, dir.compare(0, 8, L"\\\\?\\UNC\\") == 0 };
    check(!dir.empty() && system_length > 0 && system_length <= MAX_PATH && SetCurrentDirectoryW(system) &&
        (f.remote || win::rename_within_ready()), std::string("the folder of the cases is held, ") +
        (f.remote ? "a folder of the network, " : "a folder of this computer, ") + "and the current folder is the "
        "system folder");
    std::string told;
    if (!dir.empty())
    {
        cases(f);

        // The rename of the versions before 0.10.0, told and not checked, from a current folder within the folder
        // of the cases, where a name read from the current folder would lead.
        const std::wstring current = f.path(L"current");
        {
            const std::wstring source = f.path(L"former-form.bin");
            const bool moved = CreateDirectoryW(current.c_str(), nullptr) && SetCurrentDirectoryW(current.c_str());
            handle file(moved && written(source, "former form") ? former(source) : INVALID_HANDLE_VALUE);
            const bool opened = file.valid();
            const DWORD why = opened ? former_form(file.get(), held.get(), L"former-form-renamed.bin") :
                GetLastError();
            file.close();
            SetCurrentDirectoryW(system);
            told = "info the rename of the versions before 0.10.0, a name given to Windows beside the handle of the "
                "folder, " + std::string(!opened ? "could not be tried" : why == 0 ? "gives the file a name" :
                "is refused") + " here" + (why == 0 ? std::string() : " (error " + std::to_string(why) + ")");
        }
        // The names the cases gave, those a case that failed may leave included; any other file stays.
        const wchar_t* const names[] = { L"parameters.bin", L"report.json", L"model.gguf", L"small.bin", L"a.bin",
            L"former-form.bin", L"former-form-renamed.bin", L".report.json.former-1", L".parameters.bin.former-1" };
        for (const wchar_t* name : names)
            DeleteFileW(f.path(name).c_str());
        for (int k = 1; k <= 9; ++k)
            DeleteFileW(f.path(L".albireo-training-" + std::to_wstring(k) + L".partial").c_str());
        DeleteFileW(f.path(std::wstring(180, L'n') + L".partial").c_str());
        DeleteFileW((current + L"\\former-form-renamed.bin").c_str());
        RemoveDirectoryW(current.c_str());
        const std::wstring d = f.path(std::wstring(100, L'd'));
        const std::wstring e = d + L"\\" + std::wstring(100, L'e');
        const std::wstring g = e + L"\\" + std::wstring(100, L'f');
        DeleteFileW((g + L"\\parameters.bin").c_str());
        DeleteFileW((g + L"\\.albireo-training-9.partial").c_str());
        RemoveDirectoryW(g.c_str());
        RemoveDirectoryW(e.c_str());
        RemoveDirectoryW(d.c_str());
    }
    held.close();
    const bool removed = RemoveDirectoryW(folder.c_str()) != 0;
    check(removed, "the folder of the cases holds no file the cases did not remove, and goes");
    if (!removed)
        std::printf("info the folder of the cases stays for its reading: %s\n", narrow(folder).c_str());
    if (!told.empty())
        std::printf("%s\n", told.c_str());
    std::printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
