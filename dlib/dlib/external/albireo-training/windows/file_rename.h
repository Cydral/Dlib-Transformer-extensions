// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_WINDOWS_FILE_RENAME_H_
#define ALBIREO_TRAINING_WINDOWS_FILE_RENAME_H_

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winternl.h>
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

/*
    The renames through a handle that the export of a session makes in the folder it holds (client_folder in
    host/service.cpp), tested by tests/test_rename.cpp. SetFileInformationByHandle reads the name of a rename as a
    path, from the current folder of the process when it is relative, whatever folder the request names beside it,
    and a file system refuses a full path beside the handle of a folder (error 87): the versions before 0.10.0
    failed so at every rename of an export. A rename within a folder of this computer goes to ntdll as it is, its
    name beside the handle of the folder held, which no path and no drive letter of the account can lead elsewhere
    (rename_within()); a server of the network refuses such a handle, and a rename within a folder of the network
    names the full path of its file (rename_to()), which that path finds again at each rename.
*/

namespace albireo
{
namespace training
{
namespace win
{
    namespace rename_detail
    {
        // NtSetInformationFile and RtlNtStatusToDosError of ntdll.dll.
        typedef LONG (NTAPI* set_information_function)(HANDLE, PIO_STATUS_BLOCK, PVOID, ULONG, int);
        typedef ULONG (NTAPI* status_error_function)(LONG);
        // FileRenameInformation of FILE_INFORMATION_CLASS (10), which the winternl.h of the Windows SDK leaves out.
        const int file_rename_information = 10;

        struct functions
        {
            set_information_function set = nullptr;
            status_error_function error = nullptr;
        };

        inline const functions& ntdll()
        {
            static const functions f = [] {
                functions found;
                const HMODULE module = GetModuleHandleW(L"ntdll.dll");
                if (module)
                {
                    found.set = reinterpret_cast<set_information_function>(reinterpret_cast<void*>(
                        GetProcAddress(module, "NtSetInformationFile")));
                    found.error = reinterpret_cast<status_error_function>(reinterpret_cast<void*>(
                        GetProcAddress(module, "RtlNtStatusToDosError")));
                }
                return found;
            }();
            return f;
        }

        // The request of a rename to name in request, which starts at zero: no replacement, and a zero after name.
        inline FILE_RENAME_INFO* request_of(const std::wstring& name, HANDLE folder,
            std::vector<unsigned long long>& request)
        {
            std::fill(request.begin(), request.end(), 0ull);
            FILE_RENAME_INFO* info = reinterpret_cast<FILE_RENAME_INFO*>(request.data());
            info->RootDirectory = folder;
            info->FileNameLength = static_cast<DWORD>(name.size() * sizeof(wchar_t));
            std::memcpy(info->FileName, name.c_str(), name.size() * sizeof(wchar_t));
            return info;
        }
    }

    /*!
        ensures
            - Returns the room, in units of the request of rename_within() and rename_to(), of a rename to a name or a
              path of length characters, the zero that ends it included.
    !*/
    inline size_t rename_room(size_t length)
    {
        return (sizeof(FILE_RENAME_INFO) + length * sizeof(wchar_t)) / sizeof(unsigned long long) + 1;
    }

    /*!
        ensures
            - Returns whether this process can rename within a folder (rename_within()), ntdll giving the functions
              it calls; looks for them the first time, so that a rename that comes after looks for nothing.
    !*/
    inline bool rename_within_ready()
    {
        const rename_detail::functions& f = rename_detail::ntdll();
        return f.set != nullptr && f.error != nullptr;
    }

    /*!
        requires
            - file was opened with the right DELETE; folder is the handle of an open folder of this computer, on the
              volume of file.
        ensures
            - Renames file to name within folder, never replacing a file of that name, the request written in
              request, which holds the room rename_room() gives for name at least: allocates nothing once
              rename_within_ready() answered true, so that an undo runs to its end.
            - Returns false when the file kept its name, GetLastError() telling why: ERROR_FILENAME_EXCED_RANGE for
              a request too small, ERROR_INVALID_NAME for an empty name, ".", ".." or a name that holds a separator or
              a colon, ERROR_PROC_NOT_FOUND when ntdll does not give its functions, ERROR_ALREADY_EXISTS for a name a
              file takes.
    !*/
    inline bool rename_within(HANDLE file, HANDLE folder, const std::wstring& name,
        std::vector<unsigned long long>& request)
    {
        if (name.empty() || name == L"." || name == L".." || name.find_first_of(L"\\/:") != std::wstring::npos)
        {
            SetLastError(ERROR_INVALID_NAME);
            return false;
        }
        if (request.size() < rename_room(name.size()))
        {
            SetLastError(ERROR_FILENAME_EXCED_RANGE);
            return false;
        }
        const rename_detail::functions& f = rename_detail::ntdll();
        if (!f.set || !f.error)
        {
            SetLastError(ERROR_PROC_NOT_FOUND);
            return false;
        }
        FILE_RENAME_INFO* info = rename_detail::request_of(name, folder, request);
        IO_STATUS_BLOCK io;
        std::memset(&io, 0, sizeof(io));
        const LONG status = f.set(file, &io, info, static_cast<ULONG>(sizeof(FILE_RENAME_INFO) + name.size() *
            sizeof(wchar_t)), rename_detail::file_rename_information);
        if (status < 0)
        {
            SetLastError(f.error(status));
            return false;
        }
        return true;
    }

    /*!
        requires
            - file was opened with the right DELETE.
        ensures
            - Renames file to target, a full path of the form \\?\..., never replacing a file of that path, the
              request written in request, which holds the room rename_room() gives for target at least: allocates
              nothing, so that an undo runs to its end.
            - Returns false when the file kept its name, GetLastError() telling why: ERROR_FILENAME_EXCED_RANGE
              for an empty target or a request too small, ERROR_ALREADY_EXISTS for a path a file takes.
    !*/
    inline bool rename_to(HANDLE file, const std::wstring& target, std::vector<unsigned long long>& request)
    {
        if (target.empty() || request.size() < rename_room(target.size()))
        {
            SetLastError(ERROR_FILENAME_EXCED_RANGE);
            return false;
        }
        FILE_RENAME_INFO* info = rename_detail::request_of(target, nullptr, request);
        return SetFileInformationByHandle(file, FileRenameInfo, info, static_cast<DWORD>(sizeof(FILE_RENAME_INFO) +
            target.size() * sizeof(wchar_t))) != 0;
    }
}
}
}

#endif
