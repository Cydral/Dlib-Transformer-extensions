// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_WINDOWS_LEFTOVERS_H_
#define ALBIREO_TRAINING_WINDOWS_LEFTOVERS_H_

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <string>

#include "../../albireo/common/platform.h"

/*
    The temporary files that a stop or a power loss leaves beside the files written whole (write_file_atomic(),
    write_file_restricted(): <name>.tmp-<8 hexadecimal digits>), which no program removes otherwise: the service
    sweeps its folders when it starts (host/service.cpp), the window the folder of its account
    (windows/window_host.cpp).
*/

namespace albireo
{
namespace training
{
namespace win
{
    /*!
        ensures
            - Removes from folder each such file whose last writing is ten minutes old at least, so that no writing
              under way loses its file; folders and links stay.
            - Returns how many files went.
    !*/
    inline size_t sweep_temporaries(const std::string& folder)
    {
        size_t removed = 0;
        WIN32_FIND_DATAW found = {};
        const HANDLE walk = FindFirstFileW(widen(join_path(folder, "*.tmp-*")).c_str(), &found);
        if (walk == INVALID_HANDLE_VALUE)
            return 0;
        FILETIME now_time = {};
        GetSystemTimeAsFileTime(&now_time);
        const unsigned long long now = static_cast<unsigned long long>(now_time.dwHighDateTime) << 32 |
            now_time.dwLowDateTime;
        const unsigned long long ten_minutes = 10ull * 60 * 10000000;
        do
        {
            const std::wstring name = found.cFileName;
            const size_t at = name.rfind(L".tmp-");
            if ((found.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) ||
                    at == std::wstring::npos || at == 0 || name.size() != at + 13 ||
                    name.find_first_not_of(L"0123456789abcdef", at + 5) != std::wstring::npos)
                continue;
            const unsigned long long written = static_cast<unsigned long long>(found.ftLastWriteTime.dwHighDateTime)
                << 32 | found.ftLastWriteTime.dwLowDateTime;
            if (written > now || now - written < ten_minutes)
                continue;
            if (DeleteFileW((widen(folder) + L"\\" + name).c_str()))
                ++removed;
        }
        while (FindNextFileW(walk, &found));
        FindClose(walk);
        return removed;
    }
}
}
}

#endif
