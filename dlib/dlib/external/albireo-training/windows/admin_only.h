// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_WINDOWS_ADMIN_ONLY_H_
#define ALBIREO_TRAINING_WINDOWS_ADMIN_ONLY_H_

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <aclapi.h>
#include <sddl.h>
#include <cwchar>
#include <string>

#include "../../albireo/common/platform.h"

/*
    The folders that SYSTEM and the administrators alone change: the installer makes and checks them
    (windows/setup.cpp), and the service checks them before it works in them for the installer, which runs it
    elevated (host/service.cpp, --migrate-state). The account that runs the program is never trusted for itself.
*/

namespace albireo
{
namespace training
{
namespace win
{
    /*
        SYSTEM, the administrators and TrustedInstaller. The account that runs this program is not among them: an
        administrator elevated shares its account with its unelevated programs, which may have made a folder, or kept a
        handle on it, before the installation. What the installer makes belongs to the administrators whatever the
        policy of the owners of new objects says (win::own_as_administrators()).
    */
    inline bool trusted_account(PSID sid)
    {
        if (!sid || !IsValidSid(sid)) return false;
        if (IsWellKnownSid(sid, WinLocalSystemSid) || IsWellKnownSid(sid, WinBuiltinAdministratorsSid)) return true;
        LPWSTR text = nullptr;
        bool installer = false;
        if (ConvertSidToStringSidW(sid, &text))
        {
            installer = std::wcscmp(text, L"S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464") == 0;
            LocalFree(text);
        }
        return installer;
    }

    /*
        Whether the folder of h is a folder itself, no link nor junction, owned by SYSTEM, the administrators or
        TrustedInstaller, whose permissions give a right to write, to delete or to change them to those accounts alone,
        or to the creator of what it will hold, which only they can make: a folder that no other account could change,
        nor open a handle on that would keep such rights.
    */
    inline bool admin_only_handle(HANDLE h)
    {
        FILE_ATTRIBUTE_TAG_INFO tag = {};
        PSID owner = nullptr;
        PACL dacl = nullptr;
        PSECURITY_DESCRIPTOR sd = nullptr;
        bool ok = GetFileInformationByHandleEx(h, FileAttributeTagInfo, &tag, sizeof(tag)) &&
            (tag.FileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) ==
                FILE_ATTRIBUTE_DIRECTORY &&
            GetSecurityInfo(h, SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION, &owner, nullptr,
                &dacl, nullptr, &sd) == ERROR_SUCCESS && dacl && trusted_account(owner);
        const ACCESS_MASK writes = FILE_WRITE_DATA | FILE_APPEND_DATA | FILE_WRITE_EA | FILE_DELETE_CHILD |
            FILE_WRITE_ATTRIBUTES | DELETE | WRITE_DAC | WRITE_OWNER | GENERIC_WRITE | GENERIC_ALL;
        for (WORD i = 0; ok && i < dacl->AceCount; ++i)
        {
            void* entry = nullptr;
            if (!GetAce(dacl, i, &entry))
            {
                ok = false;
                break;
            }
            const ACE_HEADER* header = static_cast<const ACE_HEADER*>(entry);
            if (header->AceType == ACCESS_DENIED_ACE_TYPE || header->AceType == ACCESS_DENIED_OBJECT_ACE_TYPE ||
                    header->AceType == ACCESS_DENIED_CALLBACK_ACE_TYPE ||
                    header->AceType == ACCESS_DENIED_CALLBACK_OBJECT_ACE_TYPE)
                continue;
            const ACCESS_ALLOWED_ACE* allowed = static_cast<const ACCESS_ALLOWED_ACE*>(entry);
            if ((allowed->Mask & writes) == 0) continue;
            // An entry whose layout names no account here counts as one for any account.
            const bool plain = header->AceType == ACCESS_ALLOWED_ACE_TYPE ||
                header->AceType == ACCESS_ALLOWED_CALLBACK_ACE_TYPE;
            const PSID sid = plain ? reinterpret_cast<PSID>(const_cast<DWORD*>(&allowed->SidStart)) : nullptr;
            ok = sid && (trusted_account(sid) ||
                ((header->AceFlags & INHERIT_ONLY_ACE) && IsWellKnownSid(sid, WinCreatorOwnerSid)));
        }
        if (sd) LocalFree(sd);
        return ok;
    }

    // The entry path itself, a link not followed, opened to read its attributes and its security.
    inline HANDLE open_entry_itself(const std::string& path)
    {
        return CreateFileW(widen(path).c_str(), READ_CONTROL | FILE_READ_ATTRIBUTES, FILE_SHARE_READ |
            FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS |
            FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    }

    // admin_only_handle() for the folder path, read through a handle of the entry itself.
    inline bool admin_only_entry(const std::string& path)
    {
        const HANDLE h = open_entry_itself(path);
        if (h == INVALID_HANDLE_VALUE) return false;
        const bool ok = admin_only_handle(h);
        CloseHandle(h);
        return ok;
    }

    /*
        Opens the folder path, the entry itself and never a link, and returns its handle when SYSTEM and the
        administrators alone change it (admin_only_handle()), INVALID_HANDLE_VALUE otherwise. The handle shares
        neither the renaming nor the deletion of the folder: while it stays open, the folder checked is the one
        the program works in.
    */
    inline HANDLE hold_admin_only_folder(const std::string& path)
    {
        const HANDLE h = CreateFileW(widen(path).c_str(), FILE_LIST_DIRECTORY | READ_CONTROL | FILE_READ_ATTRIBUTES |
            SYNCHRONIZE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS |
            FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        if (h != INVALID_HANDLE_VALUE && !admin_only_handle(h))
        {
            CloseHandle(h);
            return INVALID_HANDLE_VALUE;
        }
        return h;
    }
}
}
}

#endif // ALBIREO_TRAINING_WINDOWS_ADMIN_ONLY_H_
