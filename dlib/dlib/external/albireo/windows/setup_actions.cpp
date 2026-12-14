// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#include <winsock2.h>
#include <ws2tcpip.h>

#include "setup_actions.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// The COM declarations come first: the first declarations of exdisp.h in the Windows SDK use
// the interface macro of objbase.h, which windows.h leaves out with WIN32_LEAN_AND_MEAN.
// shellapi.h precedes shldisp.h, whose ShellExecute method then receives the same name as
// the calls.
#include <ole2.h>
#include <shellapi.h>
#include <shlobj.h>
#include <shobjidl.h>
#include <exdisp.h>
#include <shldisp.h>
#include <shlguid.h>
#include <aclapi.h>
#include <sddl.h>
#include <tlhelp32.h>
#include <wincrypt.h>
#include <iphlpapi.h>
#include <winhttp.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <cwchar>
#include <cwctype>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

#include "../common/browser_storage.h"
#include "../common/builtin_models.h"
#include "../common/json.h"
#include "../common/log.h"
#include "../common/platform.h"
#include "../common/version.h"
#include "../host/certificates.h"
#include "../host/crypto.h"
#include "../host/store.h"
#include "resource.h"

namespace albireo
{
namespace setup
{

    namespace
    {
        const wchar_t uninstall_key[] = L"Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\Albireo";
        const wchar_t run_key[] = L"Software\\Microsoft\\Windows\\CurrentVersion\\Run";

        // Why the service cannot be registered while it waits for its deletion.
        const char* const service_marked_text = "the service Albireo waits for its deletion: close the Services "
            "console and the programs that use the service, or restart Windows, then run the installer again";

        std::string known_folder(REFKNOWNFOLDERID id, const char* fallback)
        {
            PWSTR p = nullptr;
            std::string out;
            if (SHGetKnownFolderPath(id, 0, nullptr, &p) == S_OK) out = narrow(p);
            if (p) CoTaskMemFree(p);
            return out.empty() ? fallback : out;
        }

        // The shortcuts of the Start menu and of the desktop, shared by all the users.
        std::string start_menu_link()
        {
            const char* fallback = "C:\\ProgramData\\Microsoft\\Windows\\Start Menu\\Programs";
            return join_path(known_folder(FOLDERID_CommonPrograms, fallback), "Albireo.lnk");
        }

        std::string desktop_link()
        {
            return join_path(known_folder(FOLDERID_PublicDesktop, "C:\\Users\\Public\\Desktop"), "Albireo.lnk");
        }

        std::wstring registry_string(HKEY root, const wchar_t* key, const wchar_t* name)
        {
            wchar_t buf[2048];
            DWORD size = sizeof(buf);
            const DWORD flags = RRF_RT_REG_SZ | RRF_SUBKEY_WOW6464KEY;
            if (RegGetValueW(root, key, name, flags, nullptr, buf, &size) != ERROR_SUCCESS) return std::wstring();
            return buf;
        }

        struct service_handles
        {
            SC_HANDLE scm = nullptr;
            SC_HANDLE svc = nullptr;
            ~service_handles()
            {
                if (svc) CloseServiceHandle(svc);
                if (scm) CloseServiceHandle(scm);
            }
        };

        bool open_service(service_handles& h, DWORD access)
        {
            h.scm = OpenSCManagerW(nullptr, nullptr, SC_MANAGER_CONNECT);
            if (!h.scm) return false;
            h.svc = OpenServiceW(h.scm, widen(service_name).c_str(), access);
            return h.svc != nullptr;
        }

        std::string last_error(const char* what)
        {
            return std::string(what) + " (error " + std::to_string(GetLastError()) + ")";
        }

        bool wait_for_process(DWORD pid, unsigned timeout_ms)
        {
            if (!pid) return true;
            HANDLE p = OpenProcess(SYNCHRONIZE, FALSE, pid);
            if (!p) return true;
            const bool done = WaitForSingleObject(p, timeout_ms) == WAIT_OBJECT_0;
            CloseHandle(p);
            return done;
        }

        bool create_link(const std::wstring& link, const std::wstring& target, const std::wstring& args,
            const std::wstring& description)
        {
            IShellLinkW* sl = nullptr;
            if (FAILED(CoCreateInstance(CLSID_ShellLink, nullptr, CLSCTX_INPROC_SERVER, IID_IShellLinkW,
                    reinterpret_cast<void**>(&sl))))
                return false;
            sl->SetPath(target.c_str());
            sl->SetArguments(args.c_str());
            sl->SetDescription(description.c_str());
            sl->SetIconLocation(target.c_str(), 0);
            const std::wstring dir = target.substr(0, target.find_last_of(L'\\'));
            sl->SetWorkingDirectory(dir.c_str());
            IPersistFile* pf = nullptr;
            bool ok = false;
            if (SUCCEEDED(sl->QueryInterface(IID_IPersistFile, reinterpret_cast<void**>(&pf))))
            {
                ok = SUCCEEDED(pf->Save(link.c_str(), TRUE));
                pf->Release();
            }
            sl->Release();
            return ok;
        }

        // Compares two paths as the file systems of Windows do, letters in either case.
        bool same_text(const std::wstring& a, const std::wstring& b)
        {
            return CompareStringOrdinal(a.c_str(), static_cast<int>(a.size()), b.c_str(), static_cast<int>(b.size()),
                TRUE) == CSTR_EQUAL;
        }

        // Whether a path is folder or lies under it, both full paths without "\" at their end.
        bool same_or_inside(const std::wstring& path, const std::wstring& folder)
        {
            return path.size() >= folder.size() && same_text(path.substr(0, folder.size()), folder)
                && (path.size() == folder.size() || path[folder.size()] == L'\\');
        }

        // The full path of a folder, without "\" at its end.
        std::wstring full_folder(const std::string& dir)
        {
            std::wstring full(32768, L'\0');
            const DWORD n = GetFullPathNameW(widen(dir).c_str(), static_cast<DWORD>(full.size()), &full[0], nullptr);
            full.resize(n > 0 && n < full.size() ? n : 0);
            if (full.empty()) full = widen(dir);
            while (full.size() > 3 && (full.back() == L'\\' || full.back() == L'/')) full.pop_back();
            return full;
        }

        // The folders of Windows and of the users, which no folder of Albireo may be or hold.
        std::vector<std::string> system_folders()
        {
            static const KNOWNFOLDERID* const ids[] = { &FOLDERID_Windows, &FOLDERID_ProgramFiles,
                &FOLDERID_ProgramFilesX86, &FOLDERID_ProgramFilesCommon, &FOLDERID_ProgramData, &FOLDERID_UserProfiles,
                &FOLDERID_Public, &FOLDERID_Profile, &FOLDERID_Desktop, &FOLDERID_Documents, &FOLDERID_Downloads,
                &FOLDERID_LocalAppData, &FOLDERID_RoamingAppData };
            std::vector<std::string> folders;
            for (const KNOWNFOLDERID* id : ids) folders.push_back(known_folder(*id, ""));
            return folders;
        }

        // Whether folder (a full path) is a drive root, or is or holds a folder of Windows or of the users.
        bool system_or_root(const std::wstring& folder)
        {
            if (folder.size() <= 3) return true;
            for (const auto& f : system_folders())
                if (!f.empty() && same_or_inside(full_folder(f), folder)) return true;
            return false;
        }

        // Whether folder (a full path) lies in the folder of Windows or in the folders of the users.
        bool inside_windows_or_users(const std::wstring& folder)
        {
            for (const KNOWNFOLDERID* id : { &FOLDERID_Windows, &FOLDERID_UserProfiles, &FOLDERID_Profile })
            {
                const std::string f = known_folder(*id, "");
                if (!f.empty() && same_or_inside(folder, full_folder(f))) return true;
            }
            return false;
        }

        // SYSTEM, the administrators, TrustedInstaller, and the account that runs this program.
        bool trusted_account(PSID sid)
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
            if (installer) return true;
            HANDLE token = nullptr;
            if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) return false;
            alignas(TOKEN_USER) BYTE user[sizeof(TOKEN_USER) + SECURITY_MAX_SID_SIZE];
            DWORD size = 0;
            const bool same = GetTokenInformation(token, TokenUser, user, sizeof(user), &size)
                && EqualSid(reinterpret_cast<TOKEN_USER*>(user)->User.Sid, sid);
            CloseHandle(token);
            return same;
        }

        /*
            Whether another account than those of trusted_account() may rename folder (a full
            path), or what it holds, and put a folder of its own in its place: as its owner,
            or through a right over its permissions, its deletion or the deletion of what it
            holds.  For a drive root, its owner and the deletion of what it holds count.
        */
        bool movable_by_others(const std::wstring& folder)
        {
            const bool root = folder.size() <= 3;
            PSID owner = nullptr;
            PACL dacl = nullptr;
            PSECURITY_DESCRIPTOR sd = nullptr;
            if (GetNamedSecurityInfoW(folder.c_str(), SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION
                    | DACL_SECURITY_INFORMATION, &owner, nullptr, &dacl, nullptr, &sd) != ERROR_SUCCESS)
                return true;
            /*
                A missing list of permissions gives every right to every account, and the owner of a folder, a
                drive root included, may give itself any right.
            */
            bool others = !dacl || !trusted_account(owner);
            const ACCESS_MASK moves = root ? FILE_DELETE_CHILD | GENERIC_ALL
                : DELETE | FILE_DELETE_CHILD | WRITE_DAC | WRITE_OWNER | GENERIC_ALL;
            for (WORD i = 0; !others && i < dacl->AceCount; ++i)
            {
                void* ace = nullptr;
                if (!GetAce(dacl, i, &ace))
                {
                    others = true;
                    break;
                }
                // The entries that pass only to what the folder holds, and the denials, change nothing here.
                const ACE_HEADER* h = static_cast<const ACE_HEADER*>(ace);
                if (h->AceType != ACCESS_ALLOWED_ACE_TYPE || (h->AceFlags & INHERIT_ONLY_ACE)) continue;
                ACCESS_ALLOWED_ACE* allowed = static_cast<ACCESS_ALLOWED_ACE*>(ace);
                others = (allowed->Mask & moves) != 0 && !trusted_account(&allowed->SidStart);
            }
            LocalFree(sd);
            return others;
        }

        /*
            The first folder that exists on the path of folder (a full path), its drive root
            included, that lets another account put a folder of its own in the place of the
            next one, or an empty string.
        */
        std::wstring movable_parent(const std::wstring& folder)
        {
            if (movable_by_others(folder.substr(0, 3))) return folder.substr(0, 3);
            for (size_t at = 3; at < folder.size(); ++at)
            {
                if (folder[at] != L'\\') continue;
                const std::wstring parent = folder.substr(0, at);
                // The folders to come are made as secure_parents() makes them.
                if (!dir_exists(narrow(parent))) break;
                if (movable_by_others(parent)) return parent;
            }
            return std::wstring();
        }

        // The problem of a folder whose path another account may change: at the root of its drive, or below.
        std::string movable_problem(const std::wstring& folder)
        {
            const std::wstring movable = movable_parent(folder);
            if (movable.empty()) return std::string();
            return movable.size() <= 3 ? "folder_root_unsafe" : "folder_parent_unsafe";
        }

        // The restarts after a failure: twice, then the service stays stopped; the count resets daily.
        void set_failure_actions(SC_HANDLE svc, bool restart)
        {
            SC_ACTION actions[3] = { { SC_ACTION_RESTART, 10000 }, { SC_ACTION_RESTART, 60000 },
                { SC_ACTION_NONE, 0 } };
            SERVICE_FAILURE_ACTIONSW fa = {};
            fa.dwResetPeriod = 86400;
            // No action, with the array given, deletes the actions.
            fa.cActions = restart ? 3 : 0;
            fa.lpsaActions = actions;
            ChangeServiceConfig2W(svc, SERVICE_CONFIG_FAILURE_ACTIONS, &fa);
            SERVICE_FAILURE_ACTIONS_FLAG flag = { restart ? TRUE : FALSE };
            ChangeServiceConfig2W(svc, SERVICE_CONFIG_FAILURE_ACTIONS_FLAG, &flag);
        }
    }

    std::string default_program_dir()
    {
        return join_path(known_folder(FOLDERID_ProgramFiles, "C:\\Program Files"), "Albireo");
    }

    std::string default_models_dir()
    {
        return join_path(data_dir(), "models");
    }

    std::string folder_problem(const std::string& dir, bool program, const std::string& program_dir)
    {
        if (dir.size() < 3 || !std::isalpha(static_cast<unsigned char>(dir[0])) || dir[1] != ':'
            || (dir[2] != '\\' && dir[2] != '/'))
            return "folder_not_local";
        const UINT drive = GetDriveTypeW(widen(dir.substr(0, 2) + "\\").c_str());
        if (drive != DRIVE_FIXED && drive != DRIVE_REMOVABLE && drive != DRIVE_RAMDISK) return "folder_not_local";
        std::wstring full(32768, L'\0');
        const DWORD n = GetFullPathNameW(widen(dir).c_str(), static_cast<DWORD>(full.size()), &full[0], nullptr);
        if (n == 0 || n >= full.size()) return "folder_not_local";
        full.resize(n);
        while (full.size() > 3 && full.back() == L'\\') full.pop_back();
        if (full.size() <= 3) return "folder_system";
        // The rights of the folders of Albireo need a drive that keeps permissions: neither exFAT nor FAT32.
        std::string file_system;
        if (!drive_keeps_permissions(narrow(full), file_system))
            return file_system.empty() ? "folder_drive_unavailable" : "folder_no_permissions";
        // The folders of Windows and of the users, the data folder, and those that hold them.
        std::vector<std::string> folders = system_folders();
        folders.push_back(data_dir());
        for (const auto& f : folders)
            if (!f.empty() && same_or_inside(widen(f), full)) return "folder_system";
        // The programs of the service stay out of the folder of Windows and of the folders of the users.
        if (program && inside_windows_or_users(full)) return "folder_system";
        // The models stay apart from the programs, whose folders an update replaces.
        if (!program && !program_dir.empty())
        {
            const std::wstring programs = full_folder(program_dir);
            if (same_or_inside(full, programs) || same_or_inside(programs, full)) return "folder_overlap";
        }
        // The links on its path, as secure_folder() accepts them.
        for (size_t at = 3; at <= full.size(); ++at)
        {
            if (at < full.size() && full[at] != L'\\') continue;
            const std::string prefix = narrow(full.substr(0, at));
            if (is_link(prefix) && !owned_by_system(prefix)) return "folder_foreign";
        }
        // Another account that may rename a folder on its path could put programs of its own in their place.
        if (program)
        {
            const std::string movable = movable_problem(full);
            if (!movable.empty()) return movable;
        }
        const std::string path = narrow(full);
        if (!dir_exists(path)) return file_exists(path) ? "folder_not_empty" : std::string();
        const bool empty = list_dir(path).empty();
        // An installation of Albireo, or what one left: its list of files, or the models that came with it.
        const bool albireo = file_exists(join_path(path, "albireo-service.exe"))
            || file_exists(join_path(path, "albireo-files.json"))
            || file_exists(join_path(join_path(path, builtin_models_folder), builtin_manifest_name));
        if (program && !empty && !albireo) return "folder_not_empty";
        if (!empty && !owned_by_system(final_path(path))) return "folder_foreign";
        return std::string();
    }

    std::string data_folder_problem(const std::string& dir, const std::string& program_dir)
    {
        if (dir.size() < 3 || !std::isalpha(static_cast<unsigned char>(dir[0])) || dir[1] != ':'
            || (dir[2] != '\\' && dir[2] != '/'))
            return "folder_not_local";
        // The data stays on a fixed drive: neither a removable drive nor a network share.
        const UINT drive = GetDriveTypeW(widen(dir.substr(0, 2) + "\\").c_str());
        if (drive != DRIVE_FIXED) return drive == DRIVE_NO_ROOT_DIR ? "folder_not_local" : "folder_not_fixed";
        const std::wstring full = full_folder(dir);
        if (system_or_root(full) || inside_windows_or_users(full)) return "folder_system";
        std::string file_system;
        if (!drive_keeps_permissions(narrow(full), file_system))
            return file_system.empty() ? "folder_drive_unavailable" : "folder_no_permissions";
        if (!program_dir.empty())
        {
            const std::wstring programs = full_folder(program_dir);
            if (same_or_inside(full, programs) || same_or_inside(programs, full)) return "folder_overlap";
        }
        // The links on its path, as secure_folder() accepts them.
        for (size_t at = 3; at <= full.size(); ++at)
        {
            if (at < full.size() && full[at] != L'\\') continue;
            const std::string prefix = narrow(full.substr(0, at));
            if (is_link(prefix) && !owned_by_system(prefix)) return "folder_foreign";
        }
        // Another account that may rename a folder on its path could put its own data in its place.
        const std::string movable = movable_problem(full);
        if (!movable.empty()) return movable;
        const std::string path = narrow(full);
        if (!dir_exists(path)) return file_exists(path) ? "folder_not_empty" : std::string();
        if (list_dir(path).empty()) return std::string();
        // The data of an earlier installation, kept for this one.
        const bool albireo = file_exists(join_path(path, "settings.json"))
            || file_exists(join_path(path, "albireo.db"));
        if (!albireo) return "folder_not_empty";
        if (!owned_by_system(final_path(path))) return "folder_foreign";
        return std::string();
    }

    std::string movable_folder_problem(const std::string& dir)
    {
        return movable_problem(full_folder(dir));
    }

    std::vector<std::pair<std::string, std::string>> folder_problem_marks(const std::string& problem,
        const std::string& dir)
    {
        std::vector<std::pair<std::string, std::string>> marks = { { "d", dir } };
        const std::wstring full = full_folder(dir);
        if (problem == "folder_parent_unsafe" || problem == "folder_root_unsafe")
        {
            const std::wstring movable = movable_parent(full);
            marks.push_back({ "p", narrow(movable.empty() ? full : movable) });
            marks.push_back({ "r", narrow(full.substr(0, std::min<size_t>(full.size(), 3))) });
        }
        else if (problem == "folder_no_permissions")
        {
            std::string file_system;
            drive_keeps_permissions(narrow(full), file_system);
            marks.push_back({ "fs", file_system.empty() ? std::string("?") : file_system });
        }
        return marks;
    }

    bool secure_parents(const std::string& dir, std::string& error)
    {
        const std::wstring full = full_folder(dir);
        for (size_t at = 3; at < full.size(); ++at)
        {
            if (full[at] != L'\\') continue;
            const std::string parent = narrow(full.substr(0, at));
            if (!dir_exists(parent) && !secure_folder(parent, error)) return false;
        }
        return true;
    }

    namespace
    {
        const wchar_t albireo_key[] = L"Software\\Albireo";

        bool write_registry_string(const wchar_t* name, const std::wstring& value)
        {
            HKEY k = nullptr;
            if (RegCreateKeyExW(HKEY_LOCAL_MACHINE, albireo_key, 0, nullptr, 0, KEY_WRITE | KEY_WOW64_64KEY, nullptr,
                    &k, nullptr) != ERROR_SUCCESS)
                return false;
            const bool ok = RegSetValueExW(k, name, 0, REG_SZ, reinterpret_cast<const BYTE*>(value.c_str()),
                static_cast<DWORD>((value.size() + 1) * sizeof(wchar_t))) == ERROR_SUCCESS;
            RegCloseKey(k);
            return ok;
        }
    }

    std::string recorded_data_dir()
    {
        return narrow(registry_string(HKEY_LOCAL_MACHINE, albireo_key, L"DataDir"));
    }

    std::string default_data_dir()
    {
        return join_path(known_folder(FOLDERID_ProgramData, "C:\\ProgramData"), "Albireo");
    }

    bool record_data_dir(const std::string& dir, std::string& error)
    {
        if (write_registry_string(L"DataDir", full_folder(dir))) return true;
        error = last_error("cannot record the data folder in the registry");
        return false;
    }

    void record_models_dir(const std::string& dir, bool owned)
    {
        // Only the models folder chosen outside the data folder is recorded.
        HKEY k = nullptr;
        if (RegCreateKeyExW(HKEY_LOCAL_MACHINE, albireo_key, 0, nullptr, 0, KEY_WRITE | KEY_WOW64_64KEY, nullptr, &k,
                nullptr) != ERROR_SUCCESS)
            return;
        if (dir.empty() || path_inside(dir, data_dir()))
        {
            RegDeleteValueW(k, L"ModelsDir");
            RegDeleteValueW(k, L"ModelsDirOwned");
        }
        else
        {
            const std::wstring w = full_folder(dir);
            const DWORD flag = owned ? 1 : 0;
            RegSetValueExW(k, L"ModelsDir", 0, REG_SZ, reinterpret_cast<const BYTE*>(w.c_str()),
                static_cast<DWORD>((w.size() + 1) * sizeof(wchar_t)));
            RegSetValueExW(k, L"ModelsDirOwned", 0, REG_DWORD, reinterpret_cast<const BYTE*>(&flag), sizeof(flag));
        }
        RegCloseKey(k);
    }

    bool models_dir_owned(const std::string& dir)
    {
        DWORD owned = 0, size = sizeof(owned);
        const bool found = RegGetValueW(HKEY_LOCAL_MACHINE, albireo_key, L"ModelsDirOwned",
            RRF_RT_REG_DWORD | RRF_SUBKEY_WOW6464KEY, nullptr, &owned, &size) == ERROR_SUCCESS;
        const std::wstring recorded = registry_string(HKEY_LOCAL_MACHINE, albireo_key, L"ModelsDir");
        return found && owned == 1 && !recorded.empty() && same_text(recorded, full_folder(dir));
    }

    void forget_folders()
    {
        RegDeleteKeyExW(HKEY_LOCAL_MACHINE, albireo_key, KEY_WOW64_64KEY, 0);
    }

    bool removable_folder(const std::string& dir)
    {
        if (dir.size() < 3 || !std::isalpha(static_cast<unsigned char>(dir[0])) || dir[1] != ':'
            || (dir[2] != '\\' && dir[2] != '/'))
            return false;
        const UINT drive = GetDriveTypeW(widen(dir.substr(0, 2) + "\\").c_str());
        if (drive != DRIVE_FIXED && drive != DRIVE_REMOVABLE && drive != DRIVE_RAMDISK) return false;
        return !system_or_root(full_folder(dir));
    }

    std::vector<std::string> recorded_model_files(const std::string& folder)
    {
        std::vector<std::string> out;
        const std::string db = join_path(data_dir(), "albireo.db");
        if (!file_exists(db)) return out;
        const std::wstring dir = full_folder(folder);
        try
        {
            store s(db);
            for (const auto& m : s.models())
            {
                const std::wstring file = full_folder(m.file);
                if (!same_or_inside(file, dir) || same_text(file, dir)) continue;
                out.push_back(narrow(file));
                out.push_back(narrow(file) + ".partial");
            }
            // A download in progress writes <identifier>.gguf.partial in the models folder.
            for (const auto& id : s.pending_downloads())
                if (!id.empty() && id.find_first_of("/\\:") == std::string::npos && id.find("..") == std::string::npos)
                    out.push_back(join_path(folder, id + ".gguf.partial"));
        }
        catch (const std::exception& e)
        {
            log(std::string("the database of the models cannot be read: ") + e.what());
        }
        // The imports and the transfers in progress, which the service names so.
        for (const auto& name : list_dir(folder))
        {
            const bool partial = name.size() > 8 && name.compare(name.size() - 8, 8, ".partial") == 0;
            if (partial && (name.compare(0, 8, ".import-") == 0 || name.compare(0, 10, ".transfer-") == 0))
                out.push_back(join_path(folder, name));
        }
        return out;
    }

    std::string installed_dir()
    {
        return narrow(registry_string(HKEY_LOCAL_MACHINE, uninstall_key, L"InstallLocation"));
    }

    std::string installed_version()
    {
        return narrow(registry_string(HKEY_LOCAL_MACHINE, uninstall_key, L"DisplayVersion"));
    }

    install_options installed_options()
    {
        install_options o;
        const std::string dir = installed_dir();
        o.program_dir = dir.empty() ? default_program_dir() : dir;
        // The data folder recorded by an installation, in place or kept by its uninstallation.
        o.data_dir = data_dir();
        o.models_dir = default_models_dir();
        std::string text;
        if (read_file(join_path(data_dir(), "settings.json"), text, 1u << 20))
        {
            const json s = json::parse_or_null(text);
            const long long port = s["port"].as_int(0);
            if (port >= 1024 && port <= 65535) o.port = static_cast<int>(port);
            if (!s["models_dir"].as_string().empty()) o.models_dir = s["models_dir"].as_string();
            o.offline = s["offline"].as_bool(false);
        }
        if (!dir.empty())
        {
            o.autostart = !registry_string(HKEY_LOCAL_MACHINE, run_key, L"Albireo").empty();
            o.desktop_shortcut = file_exists(desktop_link());
        }
        return o;
    }

    bool service_exists()
    {
        service_handles h;
        return open_service(h, SERVICE_QUERY_STATUS);
    }

    bool service_running()
    {
        service_handles h;
        SERVICE_STATUS s = {};
        return open_service(h, SERVICE_QUERY_STATUS) && QueryServiceStatus(h.svc, &s)
            && s.dwCurrentState != SERVICE_STOPPED;
    }

    bool service_marked_for_deletion(std::string& error)
    {
        service_handles h;
        if (!open_service(h, SERVICE_CHANGE_CONFIG)) return false;
        // A change that changes nothing fails for a service that waits for its deletion.
        if (ChangeServiceConfigW(h.svc, SERVICE_NO_CHANGE, SERVICE_NO_CHANGE, SERVICE_NO_CHANGE, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr)
            || GetLastError() != ERROR_SERVICE_MARKED_FOR_DELETE)
            return false;
        error = service_marked_text;
        return true;
    }

    bool service_disabled()
    {
        service_handles h;
        if (!open_service(h, SERVICE_QUERY_CONFIG)) return false;
        DWORD size = 0;
        QueryServiceConfigW(h.svc, nullptr, 0, &size);
        if (size == 0) return false;
        std::vector<unsigned char> buf(size);
        QUERY_SERVICE_CONFIGW* config = reinterpret_cast<QUERY_SERVICE_CONFIGW*>(buf.data());
        return QueryServiceConfigW(h.svc, config, size, &size) && config->dwStartType == SERVICE_DISABLED;
    }

    void suspend_recovery()
    {
        service_handles h;
        if (open_service(h, SERVICE_CHANGE_CONFIG | SERVICE_START)) set_failure_actions(h.svc, false);
    }

    void restore_recovery()
    {
        service_handles h;
        if (open_service(h, SERVICE_CHANGE_CONFIG | SERVICE_START)) set_failure_actions(h.svc, true);
    }

    bool stop_service(unsigned timeout_ms, std::string& error)
    {
        service_handles h;
        if (!open_service(h, SERVICE_STOP | SERVICE_QUERY_STATUS)) return true;
        SERVICE_STATUS_PROCESS sp = {};
        DWORD needed = 0;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        DWORD pid = 0;
        for (;;)
        {
            LPBYTE status = reinterpret_cast<LPBYTE>(&sp);
            if (!QueryServiceStatusEx(h.svc, SC_STATUS_PROCESS_INFO, status, sizeof(sp), &needed))
            {
                error = last_error("cannot query the service");
                return false;
            }
            if (sp.dwProcessId) pid = sp.dwProcessId;
            if (sp.dwCurrentState == SERVICE_STOPPED) break;
            if (sp.dwCurrentState == SERVICE_RUNNING || sp.dwCurrentState == SERVICE_PAUSED)
            {
                SERVICE_STATUS ss;
                ControlService(h.svc, SERVICE_CONTROL_STOP, &ss);
            }
            if (std::chrono::steady_clock::now() > deadline)
            {
                // A service that does not stop in time is ended, so that its files can be replaced.
                if (pid)
                {
                    HANDLE p = OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE, FALSE, pid);
                    if (p)
                    {
                        TerminateProcess(p, 1);
                        WaitForSingleObject(p, 5000);
                        CloseHandle(p);
                    }
                }
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
        }
        wait_for_process(pid, 10000);
        return true;
    }

    bool start_service(std::string& error)
    {
        service_handles h;
        if (!open_service(h, SERVICE_START | SERVICE_QUERY_STATUS))
        {
            error = last_error("cannot open the service");
            return false;
        }
        if (!StartServiceW(h.svc, 0, nullptr) && GetLastError() != ERROR_SERVICE_ALREADY_RUNNING)
        {
            error = last_error("cannot start the service");
            return false;
        }
        return true;
    }

    bool set_service_start(bool automatic, std::string& error)
    {
        service_handles h;
        if (!open_service(h, SERVICE_CHANGE_CONFIG))
        {
            error = last_error("cannot open the service");
            return false;
        }
        if (!ChangeServiceConfigW(h.svc, SERVICE_NO_CHANGE, automatic ? SERVICE_AUTO_START : SERVICE_DEMAND_START,
                SERVICE_NO_CHANGE, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr))
        {
            error = last_error("cannot change the start of the service");
            return false;
        }
        if (automatic)
        {
            SERVICE_DELAYED_AUTO_START_INFO delayed = { TRUE };
            ChangeServiceConfig2W(h.svc, SERVICE_CONFIG_DELAYED_AUTO_START_INFO, &delayed);
        }
        return true;
    }

    bool register_service(const std::string& program_dir, bool keep_start_type, std::string& error)
    {
        SC_HANDLE scm = OpenSCManagerW(nullptr, nullptr, SC_MANAGER_ALL_ACCESS);
        if (!scm)
        {
            error = last_error("cannot open the service manager");
            return false;
        }
        const std::wstring name = widen(service_name);
        const std::wstring path = L"\"" + widen(join_path(program_dir, "albireo-service.exe")) + L"\"";
        SC_HANDLE svc = OpenServiceW(scm, name.c_str(), SERVICE_ALL_ACCESS);
        // The start of a service in place stays as an administrator set it, on an update.
        const bool keep = svc && keep_start_type;
        if (svc)
        {
            const DWORD start = keep ? SERVICE_NO_CHANGE : SERVICE_AUTO_START;
            if (!ChangeServiceConfigW(svc, SERVICE_WIN32_OWN_PROCESS, start, SERVICE_ERROR_NORMAL, path.c_str(),
                    nullptr, nullptr, nullptr, nullptr, nullptr, L"Albireo"))
            {
                error = GetLastError() == ERROR_SERVICE_MARKED_FOR_DELETE ? std::string(service_marked_text)
                    : last_error("cannot configure the service");
                CloseServiceHandle(svc);
                CloseServiceHandle(scm);
                return false;
            }
        }
        else
        {
            svc = CreateServiceW(scm, name.c_str(), L"Albireo", SERVICE_ALL_ACCESS, SERVICE_WIN32_OWN_PROCESS,
                SERVICE_AUTO_START, SERVICE_ERROR_NORMAL, path.c_str(), nullptr, nullptr, nullptr, nullptr, nullptr);
        }
        if (!svc)
        {
            error = last_error("cannot register the service");
            CloseServiceHandle(scm);
            return false;
        }
        std::wstring text = L"Runs the language models of Albireo and serves its local interface.";
        SERVICE_DESCRIPTIONW desc = { &text[0] };
        ChangeServiceConfig2W(svc, SERVICE_CONFIG_DESCRIPTION, &desc);
        if (!keep)
        {
            SERVICE_DELAYED_AUTO_START_INFO delayed = { TRUE };
            ChangeServiceConfig2W(svc, SERVICE_CONFIG_DELAYED_AUTO_START_INFO, &delayed);
        }
        set_failure_actions(svc, true);
        SERVICE_PRESHUTDOWN_INFO pre = { 20000 };
        ChangeServiceConfig2W(svc, SERVICE_CONFIG_PRESHUTDOWN_INFO, &pre);
        CloseServiceHandle(svc);
        CloseServiceHandle(scm);
        return true;
    }

    bool remove_service(std::string& error)
    {
        suspend_recovery();
        stop_service(30000, error);
        service_handles h;
        if (!open_service(h, DELETE)) return true;
        if (!DeleteService(h.svc) && GetLastError() != ERROR_SERVICE_MARKED_FOR_DELETE)
        {
            error = last_error("cannot delete the service");
            return false;
        }
        return true;
    }

    bool close_trays(unsigned timeout_ms)
    {
        std::vector<DWORD> pids;
        HWND w = nullptr;
        while ((w = FindWindowExW(nullptr, w, L"AlbireoTrayWindow", nullptr)) != nullptr)
        {
            DWORD pid = 0;
            GetWindowThreadProcessId(w, &pid);
            pids.push_back(pid);
            PostMessageW(w, WM_CLOSE, 0, 0);
        }
        for (DWORD pid : pids)
        {
            if (wait_for_process(pid, timeout_ms)) continue;
            HANDLE p = OpenProcess(PROCESS_TERMINATE, FALSE, pid);
            if (p)
            {
                TerminateProcess(p, 0);
                CloseHandle(p);
            }
        }
        return !pids.empty();
    }

    namespace
    {
        // Enables a privilege of the token of this process, when the token holds it.
        void enable_privilege(const wchar_t* name)
        {
            HANDLE token = nullptr;
            if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &token)) return;
            TOKEN_PRIVILEGES tp = {};
            tp.PrivilegeCount = 1;
            tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
            if (LookupPrivilegeValueW(nullptr, name, &tp.Privileges[0].Luid))
                AdjustTokenPrivileges(token, FALSE, &tp, sizeof(tp), nullptr, nullptr);
            CloseHandle(token);
        }
    }

    int start_icons_in_sessions(const std::string& program_dir, const std::string& args)
    {
        const std::wstring dir = full_folder(program_dir);
        const std::wstring exe = dir + L"\\albireo-tray.exe";
        // The icons of the folder: the processes of albireo-tray.exe whose image lies in it.
        std::vector<DWORD> icons;
        HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if (snap != INVALID_HANDLE_VALUE)
        {
            PROCESSENTRY32W e = {};
            e.dwSize = sizeof(e);
            for (BOOL more = Process32FirstW(snap, &e); more; more = Process32NextW(snap, &e))
            {
                if (_wcsicmp(e.szExeFile, L"albireo-tray.exe") != 0) continue;
                HANDLE p = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, e.th32ProcessID);
                if (!p) continue;
                std::wstring image(32768, L'\0');
                DWORD n = static_cast<DWORD>(image.size());
                if (QueryFullProcessImageNameW(p, 0, &image[0], &n))
                {
                    image.resize(n);
                    if (same_or_inside(image, dir)) icons.push_back(e.th32ProcessID);
                }
                CloseHandle(p);
            }
            CloseHandle(snap);
        }
        if (icons.empty()) return 0;
        // The environment of each user comes from userenv.dll, loaded from System32 alone.
        typedef BOOL(WINAPI * create_environment_t)(LPVOID*, HANDLE, BOOL);
        typedef BOOL(WINAPI * destroy_environment_t)(LPVOID);
        HMODULE userenv = LoadLibraryExW(L"userenv.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        const create_environment_t create_environment = userenv ? reinterpret_cast<create_environment_t>(
            reinterpret_cast<void*>(GetProcAddress(userenv, "CreateEnvironmentBlock"))) : nullptr;
        const destroy_environment_t destroy_environment = userenv ? reinterpret_cast<destroy_environment_t>(
            reinterpret_cast<void*>(GetProcAddress(userenv, "DestroyEnvironmentBlock"))) : nullptr;
        enable_privilege(L"SeAssignPrimaryTokenPrivilege");
        enable_privilege(L"SeIncreaseQuotaPrivilege");
        DWORD own_session = 0;
        ProcessIdToSessionId(GetCurrentProcessId(), &own_session);
        std::set<DWORD> sessions;
        int started = 0;
        for (DWORD pid : icons)
        {
            DWORD session = 0;
            if (!ProcessIdToSessionId(pid, &session) || !sessions.insert(session).second) continue;
            bool done = false;
            DWORD failure = 0;
            HANDLE p = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
            HANDLE token = nullptr, primary = nullptr;
            if (p && OpenProcessToken(p, TOKEN_DUPLICATE | TOKEN_QUERY, &token)
                && DuplicateTokenEx(token, TOKEN_ASSIGN_PRIMARY | TOKEN_DUPLICATE | TOKEN_QUERY | TOKEN_IMPERSONATE,
                    nullptr, SecurityImpersonation, TokenPrimary, &primary))
            {
                void* environment = nullptr;
                if (create_environment && !create_environment(&environment, primary, FALSE)) environment = nullptr;
                std::wstring cmd = L"\"" + exe + L"\" " + widen(args);
                wchar_t desktop[] = L"winsta0\\default";
                STARTUPINFOW si = {};
                si.cb = sizeof(si);
                si.lpDesktop = desktop;
                PROCESS_INFORMATION pi = {};
                done = CreateProcessAsUserW(primary, exe.c_str(), &cmd[0], nullptr, nullptr, FALSE,
                    CREATE_UNICODE_ENVIRONMENT | CREATE_NEW_PROCESS_GROUP, environment, dir.c_str(), &si, &pi) != FALSE;
                failure = done ? 0 : GetLastError();
                if (done)
                {
                    CloseHandle(pi.hThread);
                    CloseHandle(pi.hProcess);
                }
                if (environment && destroy_environment) destroy_environment(environment);
            }
            else
            {
                failure = GetLastError();
            }
            if (primary) CloseHandle(primary);
            if (token) CloseHandle(token);
            if (p) CloseHandle(p);
            // An installer that is not SYSTEM starts the icon of its own session through the shell.
            if (!done && session == own_session) done = launch_unelevated(narrow(exe), args);
            if (done) ++started;
            else log("the icon of the session " + std::to_string(session) + " cannot start (error "
                + std::to_string(failure) + ")");
        }
        if (userenv) FreeLibrary(userenv);
        return started;
    }

    namespace
    {
        // The processes, of every session, whose program lies in folder (or is folder\program), this one aside.
        std::vector<DWORD> processes_in(const std::wstring& folder, const std::string& program)
        {
            std::vector<DWORD> out;
            HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
            if (snap == INVALID_HANDLE_VALUE) return out;
            const std::wstring file = program.empty() ? std::wstring() : folder + L"\\" + widen(program);
            PROCESSENTRY32W e = {};
            e.dwSize = sizeof(e);
            for (BOOL more = Process32FirstW(snap, &e); more; more = Process32NextW(snap, &e))
            {
                if (e.th32ProcessID == 0 || e.th32ProcessID == GetCurrentProcessId()) continue;
                HANDLE p = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, e.th32ProcessID);
                if (!p) continue;
                std::wstring image(32768, L'\0');
                DWORD n = static_cast<DWORD>(image.size());
                if (QueryFullProcessImageNameW(p, 0, &image[0], &n))
                {
                    image.resize(n);
                    if (file.empty() ? same_or_inside(image, folder) : same_text(image, file))
                        out.push_back(e.th32ProcessID);
                }
                CloseHandle(p);
            }
            CloseHandle(snap);
            return out;
        }

        // The right of the administrators to end the processes of the other accounts.
        void enable_debug_privilege()
        {
            HANDLE token = nullptr;
            if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &token)) return;
            TOKEN_PRIVILEGES tp = {};
            tp.PrivilegeCount = 1;
            tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
            if (LookupPrivilegeValueW(nullptr, L"SeDebugPrivilege", &tp.Privileges[0].Luid))
                AdjustTokenPrivileges(token, FALSE, &tp, sizeof(tp), nullptr, nullptr);
            CloseHandle(token);
        }
    }

    bool end_processes(const std::string& folder, unsigned timeout_ms, const std::string& program)
    {
        const std::wstring dir = full_folder(folder);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        std::vector<DWORD> left = processes_in(dir, program);
        while (!left.empty() && std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
            left = processes_in(dir, program);
        }
        if (left.empty()) return true;
        enable_debug_privilege();
        for (DWORD pid : left)
        {
            HANDLE p = OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE, FALSE, pid);
            if (!p) continue;
            log("the process " + std::to_string(pid) + " of " + narrow(dir) + " is ended");
            TerminateProcess(p, 1);
            WaitForSingleObject(p, 5000);
            CloseHandle(p);
        }
        left = processes_in(dir, program);
        for (DWORD pid : left) log("the process " + std::to_string(pid) + " of " + narrow(dir) + " still runs");
        return left.empty();
    }

    std::string program_version(const std::string& path)
    {
        const DWORD flags = LOAD_LIBRARY_AS_DATAFILE | LOAD_LIBRARY_AS_IMAGE_RESOURCE;
        HMODULE m = LoadLibraryExW(widen(path).c_str(), nullptr, flags);
        if (!m) return std::string();
        HRSRC r = FindResourceW(m, MAKEINTRESOURCEW(VS_VERSION_INFO), RT_VERSION);
        HGLOBAL g = r ? LoadResource(m, r) : nullptr;
        const BYTE* data = g ? static_cast<const BYTE*>(LockResource(g)) : nullptr;
        const DWORD size = r ? SizeofResource(m, r) : 0;
        std::string version;
        // The fixed part of the version starts with its signature, on a boundary of 4 bytes.
        for (DWORD at = 0; data && at + sizeof(VS_FIXEDFILEINFO) <= size && version.empty(); at += 4)
        {
            VS_FIXEDFILEINFO info;
            std::memcpy(&info, data + at, sizeof(info));
            if (info.dwSignature != 0xFEEF04BD) continue;
            version = std::to_string(HIWORD(info.dwFileVersionMS)) + "." + std::to_string(LOWORD(info.dwFileVersionMS))
                + "." + std::to_string(HIWORD(info.dwFileVersionLS));
        }
        FreeLibrary(m);
        return version;
    }

    namespace
    {
        /*
            Renames a file, trying again for five seconds: a file that a scanner or an
            indexer reads is released soon.  A running program may be renamed.  With
            replace, a file of the name to stands in the way of nothing.
        */
        bool move_file(const std::string& from, const std::string& to, bool replace = false)
        {
            const DWORD flags = MOVEFILE_WRITE_THROUGH | (replace ? MOVEFILE_REPLACE_EXISTING : 0);
            DWORD e = ERROR_SUCCESS;
            for (int attempt = 0; attempt < 20; ++attempt)
            {
                if (MoveFileExW(widen(from).c_str(), widen(to).c_str(), flags)) return true;
                e = GetLastError();
                if (e != ERROR_SHARING_VIOLATION && e != ERROR_ACCESS_DENIED && e != ERROR_LOCK_VIOLATION) return false;
                std::this_thread::sleep_for(std::chrono::milliseconds(250));
            }
            // The error of the last attempt, which the waits may clear, for the message of the caller.
            SetLastError(e);
            return false;
        }

        // Deletes a file now, or under a name of its own at the next restart of Windows when it
        // is in use, so that a file installed meanwhile under its name stays.
        void delete_file(const std::string& p)
        {
            if (DeleteFileW(widen(p).c_str()) || GetLastError() == ERROR_FILE_NOT_FOUND) return;
            // A file marked read only loses the mark first.
            const DWORD attributes = GetFileAttributesW(widen(p).c_str());
            if (attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_READONLY)
                && SetFileAttributesW(widen(p).c_str(), attributes & ~FILE_ATTRIBUTE_READONLY)
                && DeleteFileW(widen(p).c_str()))
                return;
            std::string doomed = p;
            if (p.find(".old-") == std::string::npos)
            {
                const std::string aside = p + ".old-" + random_hex(8);
                if (MoveFileExW(widen(p).c_str(), widen(aside).c_str(), 0)) doomed = aside;
            }
            MoveFileExW(widen(doomed).c_str(), nullptr, MOVEFILE_DELAY_UNTIL_REBOOT);
        }
    }

    staged_files::~staged_files()
    {
        if (committed_) return;
        for (const auto& e : entries_)
            if (!e.fresh.empty()) DeleteFileW(widen(e.fresh).c_str());
    }

    std::string staged_files::add(const std::string& target)
    {
        make_dirs(parent_path(target));
        entry e;
        e.target = target;
        e.fresh = target + ".new";
        entries_.push_back(e);
        return e.fresh;
    }

    bool staged_files::write(const std::string& target, const std::function<bool(const chunk_writer&)>& body,
        std::string& error)
    {
        const std::string fresh = add(target);
        HANDLE h = CreateFileW(widen(fresh).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL,
            nullptr);
        if (h == INVALID_HANDLE_VALUE)
        {
            error = last_error(("cannot create " + fresh).c_str());
            return false;
        }
        bool ok = body([h](const void* data, size_t n) {
            const char* p = static_cast<const char*>(data);
            while (n > 0)
            {
                DWORD w = 0;
                const DWORD chunk = static_cast<DWORD>(std::min<size_t>(n, 1u << 30));
                if (!WriteFile(h, p, chunk, &w, nullptr) || w == 0) return false;
                p += w;
                n -= w;
            }
            return true;
        });
        // On the disk before the renames of commit(): a file renamed into place is never left empty.
        if (ok && !FlushFileBuffers(h))
        {
            ok = false;
            error = last_error(("cannot write " + fresh).c_str());
        }
        CloseHandle(h);
        if (!ok && error.empty()) error = "cannot write " + fresh + " (disk full?)";
        return ok;
    }

    void staged_files::remove(const std::string& target)
    {
        entry e;
        e.target = target;
        e.removal = true;
        entries_.push_back(e);
    }

    bool staged_files::commit(std::string& error)
    {
        for (size_t i = 0; i < entries_.size(); ++i)
        {
            entry& e = entries_[i];
            if (GetFileAttributesW(widen(e.target).c_str()) != INVALID_FILE_ATTRIBUTES)
            {
                const std::string aside = e.target + ".old-" + random_hex(8);
                if (!move_file(e.target, aside))
                {
                    // A file the change removes stays where it is, for finish().
                    if (e.removal)
                    {
                        e.kept = true;
                        continue;
                    }
                    error = last_error(("cannot replace " + e.target).c_str());
                    if (!restore(i, unrestored_)) error += "; not put back: " + unrestored_;
                    return false;
                }
                e.aside = aside;
            }
            if (!e.removal)
            {
                if (!move_file(e.fresh, e.target))
                {
                    error = last_error(("cannot install " + e.target).c_str());
                    if (!restore(i + 1, unrestored_)) error += "; not put back: " + unrestored_;
                    return false;
                }
                e.placed = true;
            }
        }
        committed_ = true;
        return true;
    }

    bool staged_files::restore(size_t count, std::string& failed)
    {
        bool ok = true;
        for (size_t i = count; i-- > 0;)
        {
            entry& e = entries_[i];
            // The new file goes back to its own name, which the destructor deletes.
            if (e.placed) move_file(e.target, e.fresh, true);
            // The previous file takes its place again, over the new one when that could not move.
            if (!e.aside.empty() && !move_file(e.aside, e.target, true))
            {
                ok = false;
                failed += (failed.empty() ? "" : ", ") + e.target + " (kept as " + e.aside + ")";
                log("cannot put back " + e.target + ": it stays as " + e.aside);
            }
            e.placed = false;
            e.aside.clear();
            e.kept = false;
        }
        return ok;
    }

    bool staged_files::rollback(std::string& error)
    {
        if (!committed_)
        {
            error = unrestored_;
            return unrestored_.empty();
        }
        committed_ = false;
        std::string failed;
        const bool ok = restore(entries_.size(), failed);
        if (!ok) error = failed;
        return ok;
    }

    void staged_files::finish()
    {
        // The change stays: rollback() has nothing left to put back.
        for (auto& e : entries_)
        {
            if (!e.aside.empty()) delete_file(e.aside);
            // A file to remove that could not be set aside goes now, or at the next restart of Windows.
            if (e.kept) delete_file(e.target);
            e.aside.clear();
            e.placed = false;
            e.kept = false;
        }
    }

    std::vector<std::string> staged_files::targets() const
    {
        std::vector<std::string> out;
        for (const auto& e : entries_)
            if (!e.removal) out.push_back(e.target);
        return out;
    }

    namespace
    {
        // Whether name ends with tag followed by the 8 hexadecimal digits of random_hex(8).
        bool ends_with_mark(const std::string& name, const char* tag)
        {
            const size_t n = std::strlen(tag);
            if (name.size() < n + 8 || name.compare(name.size() - n - 8, n, tag) != 0) return false;
            for (size_t i = name.size() - 8; i < name.size(); ++i)
                if (!std::isxdigit(static_cast<unsigned char>(name[i]))) return false;
            return true;
        }

        /*
            The files the programs make in their folder: those an update sets aside
            (name.old-<random>) or leaves unfinished (name.new), and the temporary files of
            a write (name.tmp-<random>).
        */
        bool program_made(const std::string& name)
        {
            const bool unfinished = name.size() > 4 && name.compare(name.size() - 4, 4, ".new") == 0;
            return unfinished || ends_with_mark(name, ".old-") || ends_with_mark(name, ".tmp-");
        }
    }

    size_t remove_old_files(const std::string& program_dir, bool now_only)
    {
        size_t left = 0;
        for (const auto& name : list_dir(program_dir))
        {
            const std::string p = join_path(program_dir, name);
            if (is_link(p)) continue;
            if (dir_exists(p))
            {
                left += remove_old_files(p, now_only);
                continue;
            }
            if (!program_made(name)) continue;
            if (!now_only) delete_file(p);
            else DeleteFileW(widen(p).c_str());
            if (file_exists(p)) ++left;
        }
        return left;
    }

    namespace
    {
        struct file_closer
        {
            void operator()(std::FILE* f) const { if (f) std::fclose(f); }
        };
        typedef std::unique_ptr<std::FILE, file_closer> file_ptr;

        file_ptr open_file(const std::string& path, const wchar_t* mode)
        {
            return file_ptr(_wfopen(widen(path).c_str(), mode));
        }

        bool read_at(std::FILE* f, uint64_t pos, void* data, size_t n)
        {
            return _fseeki64(f, static_cast<__int64>(pos), SEEK_SET) == 0 && std::fread(data, 1, n, f) == n;
        }

        template <typename T> T little(const unsigned char* p)
        {
            T v = 0;
            for (size_t i = 0; i < sizeof(T); ++i) v |= static_cast<T>(p[i]) << (8 * i);
            return v;
        }

        /*
            The layout of a program: the end of its sections, the position of the entry of
            its certificate table in its headers, and the position of the table, 0 when the
            program is not signed.
        */
        bool pe_layout(std::FILE* f, uint64_t size, uint64_t& sections_end, uint64_t& security_entry,
            uint64_t& certificates)
        {
            unsigned char dos[64];
            if (size < sizeof(dos) || !read_at(f, 0, dos, sizeof(dos)) || dos[0] != 'M' || dos[1] != 'Z') return false;
            const uint64_t pe = little<uint32_t>(dos + 0x3c);
            unsigned char head[24 + 240];
            if (pe + sizeof(head) > size || !read_at(f, pe, head, sizeof(head))) return false;
            if (std::memcmp(head, "PE\0\0", 4) != 0) return false;
            const unsigned sections = little<uint16_t>(head + 6);
            const unsigned optional = little<uint16_t>(head + 20);
            const unsigned magic = little<uint16_t>(head + 24);
            // The data directories: 96 bytes into a PE32 optional header, 112 into PE32+.
            const unsigned directories = magic == 0x20b ? 112 : 96;
            const unsigned count = little<uint32_t>(head + 24 + directories - 4);
            security_entry = pe + 24 + directories + 4 * 8;
            certificates = 0;
            if (count > 4 && directories + 5 * 8 <= optional)
            {
                const uint64_t at = little<uint32_t>(head + 24 + directories + 4 * 8);
                const uint64_t length = little<uint32_t>(head + 24 + directories + 4 * 8 + 4);
                if (at && length && at + length <= size) certificates = at;
            }
            sections_end = 0;
            const uint64_t table = pe + 24 + optional;
            for (unsigned i = 0; i < sections; ++i)
            {
                unsigned char s[40];
                if (!read_at(f, table + 40ull * i, s, sizeof(s))) return false;
                const uint64_t raw = little<uint32_t>(s + 16);
                const uint64_t at = little<uint32_t>(s + 20);
                if (raw && at + raw > sections_end) sections_end = at + raw;
            }
            return sections_end > 0 && sections_end <= size;
        }

        // Copies the first length bytes of a program, without the entry of its certificate
        // table, which the copy no longer holds.
        bool copy_program(const std::string& from, const std::wstring& to, uint64_t length, std::string& error)
        {
            file_ptr in = open_file(from, L"rb");
            file_ptr out(_wfopen(to.c_str(), L"wb"));
            if (!in || !out)
            {
                error = "cannot copy the uninstaller";
                return false;
            }
            const uint64_t size = file_size(from);
            uint64_t sections_end = 0, security_entry = 0, certificates = 0;
            const bool pe = pe_layout(in.get(), size, sections_end, security_entry, certificates);
            if (_fseeki64(in.get(), 0, SEEK_SET) != 0) return false;
            std::vector<char> b(1u << 20);
            for (uint64_t done = 0; done < length;)
            {
                const size_t n = static_cast<size_t>(std::min<uint64_t>(length - done, b.size()));
                if (std::fread(b.data(), 1, n, in.get()) != n)
                {
                    error = "cannot read " + from;
                    return false;
                }
                // The entry of the certificate table, emptied.
                if (pe && certificates && security_entry + 8 > done && security_entry < done + n)
                    for (uint64_t i = std::max(done, security_entry); i < std::min(done + n, security_entry + 8); ++i)
                        b[static_cast<size_t>(i - done)] = 0;
                if (std::fwrite(b.data(), 1, n, out.get()) != n)
                {
                    error = "cannot write the uninstaller";
                    return false;
                }
                done += n;
            }
            return std::fflush(out.get()) == 0;
        }
    }

    namespace
    {
        // A file of the models that come with an installer: the file of a model, or its projector.
        struct builtin_file
        {
            std::string name;
            std::string sha;
            uint64_t size = 0;
            int64_t offset = -1;
        };

        // The files a manifest of the models lists: each model file, then its projector when it has one.
        std::vector<builtin_file> builtin_files(const json& manifest)
        {
            std::vector<builtin_file> out;
            for (const auto& m : manifest["models"].elements())
                for (const json* e : { &m, &m["projector"] })
                {
                    if (!e->is_object()) continue;
                    builtin_file f;
                    f.name = (*e)["file"].as_string();
                    f.sha = (*e)["sha256"].as_string();
                    f.size = static_cast<uint64_t>((*e)["size"].as_int(0));
                    f.offset = (*e)["offset"].is_number() ? static_cast<int64_t>((*e)["offset"].as_int(-1)) : -1;
                    out.push_back(f);
                }
            return out;
        }
    }

    namespace
    {
        // The sizes of the files a manifest of the models lists.
        uint64_t builtin_total(const json& manifest)
        {
            uint64_t total = 0;
            for (const builtin_file& b : builtin_files(manifest)) total += b.size;
            return total;
        }

        /*
            The overlay of the file f that ends at end, from lower on: its manifest checked against
            its size, the text of the manifest in text.
        */
        bool overlay_of(std::FILE* f, uint64_t lower, uint64_t end, builtin_overlay& o, std::string& text)
        {
            uint64_t start = 0;
            builtin_trailer t;
            auto read = [&](uint64_t pos, void* data, size_t n) { return read_at(f, pos, data, n); };
            if (!find_builtin_overlay(read, lower, end, start, t, text)) return false;
            const json manifest = json::parse_or_null(text);
            bool valid = manifest["models"].is_array();
            // The files lie before the manifest.
            for (const builtin_file& b : builtin_files(manifest))
                valid = valid && b.offset >= 0 && b.size > 0
                    && static_cast<uint64_t>(b.offset) + b.size <= t.manifest_offset;
            if (!valid) return false;
            o.start = start;
            o.total = builtin_total(manifest);
            o.manifest = manifest;
            return true;
        }
    }

    std::string builtin_overlay_beside(const std::string& installer)
    {
        const size_t dot = installer.find_last_of(".\\/");
        const bool exe = dot != std::string::npos && installer[dot] == '.'
            && _wcsicmp(widen(installer.substr(dot)).c_str(), L".exe") == 0;
        return (exe ? installer.substr(0, dot) : installer) + builtin_overlay_extension;
    }

    builtin_overlay read_builtin_overlay(const std::string& installer)
    {
        builtin_overlay o;
        std::string text;
        {
            file_ptr f = open_file(installer, L"rb");
            if (!f) return o;
            const uint64_t size = file_size(installer);
            uint64_t sections_end = 0, security_entry = 0, certificates = 0;
            if (!pe_layout(f.get(), size, sections_end, security_entry, certificates)) return o;
            // The overlay ends before the certificate table, which a signing tool may precede
            // with up to 7 bytes of zeros.
            if (!overlay_of(f.get(), sections_end, certificates ? certificates : size, o, text))
                return builtin_overlay();
            o.program = o.start;
            if (o.present())
            {
                o.file = installer;
                return o;
            }
        }
        // The reference to the file of the models beside the installer, when the program and its models would
        // reach the size Windows runs; an installer without models has none.
        const json reference = o.manifest["beside"];
        const std::string expected = reference["manifest"].as_string();
        builtin_overlay described;
        described.program = o.program;
        described.beside = true;
        described.beside_size = static_cast<uint64_t>(reference["size"].as_int(0));
        described.beside_sha256 = reference["sha256"].as_string();
        described.manifest = json::parse_or_null(expected);
        if (o.manifest["version"].as_string() != ALBIREO_VERSION || described.beside_size == 0
            || described.beside_sha256.size() != 64 || !described.manifest["models"].is_array()
            || described.manifest["version"].as_string() != ALBIREO_VERSION)
            return builtin_overlay();
        described.total = builtin_total(described.manifest);
        // The file under the name of the installer, then under the name of the website.
        std::vector<std::string> candidates = { builtin_overlay_beside(installer) };
        const std::string published = join_path(parent_path(installer),
            builtin_overlay_published_name(ALBIREO_VERSION));
        if (!same_text(widen(published), widen(candidates[0]))) candidates.push_back(published);
        for (const std::string& candidate : candidates)
        {
            if (!file_exists(candidate) || file_size(candidate) != described.beside_size) continue;
            file_ptr f = open_file(candidate, L"rb");
            builtin_overlay b;
            std::string found;
            if (!f || !overlay_of(f.get(), 0, described.beside_size, b, found) || found != expected) continue;
            b.file = candidate;
            b.beside = true;
            b.program = described.program;
            b.beside_size = described.beside_size;
            b.beside_sha256 = described.beside_sha256;
            return b;
        }
        return described;
    }

    std::string builtin_models_address()
    {
        return std::string(ALBIREO_DISTRIBUTION_URL) + "/" + builtin_overlay_published_name(ALBIREO_VERSION);
    }

    void models_download::cancel()
    {
        std::lock_guard<std::mutex> lock(m_);
        cancelled_ = true;
        if (request_) WinHttpCloseHandle(static_cast<HINTERNET>(request_));
        request_ = nullptr;
    }

    bool models_download::hold(void* request)
    {
        std::lock_guard<std::mutex> lock(m_);
        if (cancelled_) return false;
        request_ = request;
        return true;
    }

    void models_download::release()
    {
        std::lock_guard<std::mutex> lock(m_);
        if (request_) WinHttpCloseHandle(static_cast<HINTERNET>(request_));
        request_ = nullptr;
    }

    namespace
    {
        // A handle of WinHTTP, closed at the end of its scope.
        class internet_handle
        {
        public:
            explicit internet_handle(HINTERNET h = nullptr) : h_(h) {}
            ~internet_handle() { reset(nullptr); }
            internet_handle(const internet_handle&) = delete;
            internet_handle& operator=(const internet_handle&) = delete;
            HINTERNET get() const { return h_; }
            void reset(HINTERNET h)
            {
                if (h_) WinHttpCloseHandle(h_);
                h_ = h;
            }

        private:
            HINTERNET h_;
        };

        // What went wrong with a request of WinHTTP, without its address.
        std::string winhttp_text(DWORD e)
        {
            switch (e)
            {
            case ERROR_WINHTTP_TIMEOUT: return "no data arrives within 60 s";
            case ERROR_WINHTTP_NAME_NOT_RESOLVED:
                return "the name of the server is not resolved: this computer may have no Internet access";
            case ERROR_WINHTTP_CANNOT_CONNECT: return "the server cannot be reached";
            case ERROR_WINHTTP_CONNECTION_ERROR: return "the connection breaks";
            case ERROR_WINHTTP_SECURE_FAILURE:
                return "the secure connection (TLS) fails, as when a filter of the network inspects the secure "
                    "connections";
            case ERROR_WINHTTP_REDIRECT_FAILED: return "a redirection leads to an address that is not secure";
            case ERROR_WINHTTP_INVALID_SERVER_RESPONSE: return "the server answers in a way that cannot be read";
            case ERROR_WINHTTP_OPERATION_CANCELLED: return "stopped";
            default: return "the transfer fails (error " + std::to_string(e) + ")";
            }
        }

        // A header of the answer to the request, or an empty text.
        std::wstring answer_header(HINTERNET request, DWORD header)
        {
            DWORD bytes = 0;
            WinHttpQueryHeaders(request, header, WINHTTP_HEADER_NAME_BY_INDEX, WINHTTP_NO_OUTPUT_BUFFER, &bytes,
                WINHTTP_NO_HEADER_INDEX);
            if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || bytes == 0) return std::wstring();
            std::wstring text(bytes / sizeof(wchar_t) + 1, L'\0');
            if (!WinHttpQueryHeaders(request, header, WINHTTP_HEADER_NAME_BY_INDEX, &text[0], &bytes,
                    WINHTTP_NO_HEADER_INDEX))
                return std::wstring();
            text.resize(bytes / sizeof(wchar_t));
            return text;
        }

        // How a request for the file of the models ends.
        enum class fetch_end { complete, retry, failed, stopped };

        // The partial file emptied, for a download from its start.
        bool restart_file(link_free_output& out, uint64_t& have, std::unique_ptr<sha256_stream>& hash,
            models_download& state)
        {
            have = 0;
            hash.reset(new sha256_stream());
            state.done = 0;
            return out.truncate(0);
        }

        /*
            One request of the bytes of the file of the models from have on: what comes is written to
            out and given to hash, and have follows the bytes written.  An answer with the whole file
            to a request from have > 0 starts the file again.
        */
        fetch_end fetch_models(HINTERNET connection, const std::wstring& object, bool secure, uint64_t size,
            link_free_output& out, uint64_t& have, std::unique_ptr<sha256_stream>& hash, models_download& state,
            std::string& error)
        {
            const HINTERNET request = WinHttpOpenRequest(connection, L"GET", object.c_str(), nullptr,
                WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, secure ? WINHTTP_FLAG_SECURE : 0);
            if (!request)
            {
                error = winhttp_text(GetLastError());
                return fetch_end::retry;
            }
            if (!state.hold(request))
            {
                WinHttpCloseHandle(request);
                error = "stopped";
                return fetch_end::stopped;
            }
            // The request belongs to state from here on: cancel() or the end of this request closes it.
            struct releaser
            {
                models_download& s;
                ~releaser() { s.release(); }
            } release_at_end = { state };
            std::wstring headers = L"Accept-Encoding: identity\r\n";
            if (have > 0) headers += L"Range: bytes=" + std::to_wstring(have) + L"-\r\n";
            if (!WinHttpSendRequest(request, headers.c_str(), static_cast<DWORD>(-1L), WINHTTP_NO_REQUEST_DATA, 0,
                    0, 0) || !WinHttpReceiveResponse(request, nullptr))
            {
                const DWORD e = GetLastError();
                error = state.cancelled() ? std::string("stopped") : winhttp_text(e);
                return state.cancelled() ? fetch_end::stopped : fetch_end::retry;
            }
            DWORD status = 0, length = sizeof(status);
            WinHttpQueryHeaders(request, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                WINHTTP_HEADER_NAME_BY_INDEX, &status, &length, WINHTTP_NO_HEADER_INDEX);
            std::wstring type = answer_header(request, WINHTTP_QUERY_CONTENT_TYPE);
            type = type.substr(0, type.find(L';'));
            for (auto& c : type) c = static_cast<wchar_t>(towlower(c));
            if (type == L"text/html" || type == L"application/xhtml+xml")
            {
                error = "a web page comes in place of the file, as a proxy or a filter of the network sends one";
                return fetch_end::failed;
            }
            if (status == 404 || status == 410)
            {
                state.unpublished = true;
                error = "the website does not serve the file (status " + std::to_string(status) + ")";
                return fetch_end::failed;
            }
            if (status == 416)
            {
                // The range asked starts beyond the file of the website: the part downloaded goes.
                error = "the website refuses the range asked (status 416)";
                return restart_file(out, have, hash, state) ? fetch_end::retry : fetch_end::failed;
            }
            if (status != 200 && status != 206)
            {
                error = status == 407 ? std::string("the proxy asks for an authentication (status 407)")
                    : "the request is answered with the status " + std::to_string(status);
                return status >= 500 || status == 408 || status == 429 ? fetch_end::retry : fetch_end::failed;
            }
            if (status == 200)
            {
                // The whole file from its first byte, also when a range was asked.
                const std::wstring whole = answer_header(request, WINHTTP_QUERY_CONTENT_LENGTH);
                if (!whole.empty() && std::wcstoull(whole.c_str(), nullptr, 10) != size)
                {
                    error = "the website serves a file of " + narrow(whole) + " bytes, the installer refers to one of "
                        + std::to_string(size) + " bytes";
                    return fetch_end::failed;
                }
                if (have > 0 && !restart_file(out, have, hash, state))
                {
                    error = "the partial file cannot be emptied";
                    return fetch_end::failed;
                }
            }
            else
            {
                // "bytes <first>-<last>/<size>": the range starts where the file stops, in a file of that size.
                const std::wstring range = answer_header(request, WINHTTP_QUERY_CONTENT_RANGE);
                const size_t slash = range.find(L'/');
                const bool starts = range.compare(0, 6, L"bytes ") == 0
                    && std::wcstoull(range.c_str() + 6, nullptr, 10) == have;
                const bool sized = slash != std::wstring::npos && (range.compare(slash + 1, std::wstring::npos, L"*")
                    == 0 || std::wcstoull(range.c_str() + slash + 1, nullptr, 10) == size);
                if (!starts || !sized)
                {
                    error = "the website answers another range than the one asked (" + narrow(range) + ")";
                    return fetch_end::failed;
                }
            }
            std::vector<char> buffer(1u << 20);
            for (;;)
            {
                // What has come is read at once, so that the progress and Stop follow the transfer closely.
                DWORD available = 0, got = 0;
                const bool read = WinHttpQueryDataAvailable(request, &available) && (available == 0
                    || WinHttpReadData(request, buffer.data(), std::min<DWORD>(available,
                    static_cast<DWORD>(buffer.size())), &got));
                if (!read)
                {
                    const DWORD e = GetLastError();
                    error = state.cancelled() ? std::string("stopped") : winhttp_text(e);
                    return state.cancelled() ? fetch_end::stopped : fetch_end::retry;
                }
                if (got == 0) break;
                if (got > size - have)
                {
                    error = "the website sends more than the " + std::to_string(size)
                        + " bytes the installer refers to";
                    return fetch_end::failed;
                }
                if (!out.write(buffer.data(), got))
                {
                    error = "the file cannot be written (error " + std::to_string(GetLastError())
                        + "): its drive may be full";
                    return fetch_end::failed;
                }
                hash->update(buffer.data(), got);
                have += got;
                state.done = have;
                if (state.cancelled())
                {
                    error = "stopped";
                    return fetch_end::stopped;
                }
            }
            if (have < size)
            {
                error = "the connection ends before the end of the file";
                return fetch_end::retry;
            }
            return fetch_end::complete;
        }
    }

    bool download_builtin_models(const builtin_overlay& o, const std::string& address, const std::string& target,
        models_download& state, std::string& error)
    {
        const uint64_t size = o.beside_size;
        if (size == 0 || o.beside_sha256.size() != 64)
        {
            error = "the installer refers to no file of models";
            return false;
        }
        const std::wstring url = widen(address);
        URL_COMPONENTS parts;
        std::memset(&parts, 0, sizeof(parts));
        parts.dwStructSize = sizeof(parts);
        parts.dwSchemeLength = static_cast<DWORD>(-1);
        parts.dwHostNameLength = static_cast<DWORD>(-1);
        parts.dwUrlPathLength = static_cast<DWORD>(-1);
        parts.dwExtraInfoLength = static_cast<DWORD>(-1);
        if (!WinHttpCrackUrl(url.c_str(), 0, 0, &parts) || !parts.lpszHostName || parts.dwHostNameLength == 0
            || (parts.nScheme != INTERNET_SCHEME_HTTP && parts.nScheme != INTERNET_SCHEME_HTTPS))
        {
            error = address + " is no address http or https";
            return false;
        }
        const std::wstring host(parts.lpszHostName, parts.dwHostNameLength);
        std::wstring object = parts.lpszUrlPath ? std::wstring(parts.lpszUrlPath, parts.dwUrlPathLength) : L"";
        if (parts.lpszExtraInfo) object += std::wstring(parts.lpszExtraInfo, parts.dwExtraInfoLength);
        if (object.empty()) object = L"/";

        // The part an earlier download left beside target, opened through no link.
        const std::string dir = parent_path(target);
        const std::string partial = file_name(target) + ".partial";
        link_free_output out;
        std::string why;
        if (!out.open(dir, partial, why))
        {
            error = "the file " + join_path(dir, partial) + " cannot be written: "
                + (why == "link" ? std::string("a link lies on its way")
                : why == "invalid" ? std::string("its folder is not on a drive of this computer") : why);
            return false;
        }
        const long long had = out.size();
        uint64_t have = had > 0 ? static_cast<uint64_t>(had) : 0;
        std::unique_ptr<sha256_stream> hash(new sha256_stream());
        if (have > size && !restart_file(out, have, hash, state))
        {
            error = "the partial file " + join_path(dir, partial) + " cannot be emptied";
            return false;
        }
        if (have > 0)
        {
            // The part downloaded earlier, read again into the hash of the whole file.
            state.checking = true;
            state.total = have;
            state.done = 0;
            std::vector<char> b(1u << 20);
            uint64_t read = 0;
            bool readable = out.seek(0);
            while (readable && read < have)
            {
                if (state.cancelled())
                {
                    error = "stopped";
                    return false;
                }
                const long long n = out.read(b.data(), static_cast<size_t>(std::min<uint64_t>(b.size(), have - read)));
                readable = n > 0;
                if (!readable) break;
                hash->update(b.data(), static_cast<size_t>(n));
                read += static_cast<uint64_t>(n);
                state.done = read;
            }
            state.checking = false;
            // A part that cannot be read again is downloaded again.
            if (!readable && !restart_file(out, have, hash, state))
            {
                error = "the partial file " + join_path(dir, partial) + " cannot be emptied";
                return false;
            }
        }
        if (!out.seek(have))
        {
            error = "the partial file " + join_path(dir, partial) + " cannot be completed";
            return false;
        }
        const uint64_t room = free_disk_space(dir);
        if (have < size && room < size - have + (64ull << 20))
        {
            error = "not enough free space in " + dir + ": " + std::to_string((size - have) >> 20) + " MB needed, "
                + std::to_string(room >> 20) + " MB available";
            return false;
        }
        state.total = size;
        state.done = have;
        if (have < size)
        {
            const std::wstring agent = widen(std::string("Albireo-Setup/") + ALBIREO_VERSION);
            // The proxy of the user, its automatic configuration included (Windows 8.1 and later), else the one of
            // WinHTTP.
            internet_handle session(WinHttpOpen(agent.c_str(), WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
                WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0));
            if (!session.get())
                session.reset(WinHttpOpen(agent.c_str(), WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, WINHTTP_NO_PROXY_NAME,
                    WINHTTP_NO_PROXY_BYPASS, 0));
            if (!session.get())
            {
                error = winhttp_text(GetLastError());
                return false;
            }
            // The resolution, the connection and the request within 30 s, each wait for data within 60 s.
            WinHttpSetTimeouts(session.get(), 30000, 30000, 30000, 60000);
            internet_handle connection(WinHttpConnect(session.get(), host.c_str(), parts.nPort, 0));
            if (!connection.get())
            {
                error = winhttp_text(GetLastError());
                return false;
            }
            const bool secure = parts.nScheme == INTERNET_SCHEME_HTTPS;
            // A transfer that breaks starts again from where it stopped, up to five times in a row without progress.
            int idle = 0;
            while (have < size)
            {
                const uint64_t before = have;
                const fetch_end end = fetch_models(connection.get(), object, secure, size, out, have, hash, state,
                    error);
                if (end == fetch_end::complete) break;
                if (end != fetch_end::retry) return false;
                idle = have > before ? 0 : idle + 1;
                if (idle >= 5) return false;
                for (int t = 0; t < 30 && !state.cancelled(); ++t) Sleep(100);
                if (state.cancelled())
                {
                    error = "stopped";
                    return false;
                }
            }
        }
        if (hash->hex() != o.beside_sha256)
        {
            out.truncate(0);
            error = "the file downloaded is not the one the installer refers to: the next attempt downloads it "
                "from its start";
            return false;
        }
        if (!out.flush())
        {
            error = "the file " + join_path(dir, partial) + " cannot be written to its drive";
            return false;
        }
        if (!out.rename(file_name(target), why))
        {
            error = "the file " + join_path(dir, partial) + " cannot take the name " + file_name(target) + ": " + why;
            return false;
        }
        return true;
    }

    namespace
    {
        // The model files that came with the installation in place: name -> SHA-256.
        std::map<std::string, std::string> installed_builtin_models(const std::string& dir)
        {
            std::string text;
            const json before = read_file(join_path(dir, builtin_manifest_name), text, 16u << 20)
                ? json::parse_or_null(text) : json();
            std::map<std::string, std::string> had;
            for (const builtin_file& b : builtin_files(before)) had[b.name] = b.sha;
            return had;
        }

        // Whether a model file of the installer is in place already, the same, and kept.
        bool builtin_in_place(const std::map<std::string, std::string>& had, const std::string& dir,
            const builtin_file& b)
        {
            const std::string target = join_path(dir, b.name);
            const auto it = had.find(b.name);
            return it != had.end() && it->second == b.sha && file_exists(target) && file_size(target) == b.size;
        }
    }

    uint64_t builtin_bytes_to_copy(const std::string& program_dir)
    {
        const builtin_overlay o = read_builtin_overlay(executable_path());
        const std::string dir = join_path(program_dir, builtin_models_folder);
        const std::map<std::string, std::string> had = installed_builtin_models(dir);
        uint64_t bytes = 0;
        for (const builtin_file& b : builtin_files(o.manifest))
            if (!builtin_in_place(had, dir, b)) bytes += b.size;
        return bytes;
    }

    bool stage_builtin_models(const std::string& program_dir, staged_files& files,
        const std::function<void(uint64_t done, uint64_t total, const std::string& file)>& progress,
        std::string& error)
    {
        const builtin_overlay o = read_builtin_overlay(executable_path());
        if (!o.present()) return true;
        // The installer, or the file of its models beside it; a missing file serves when the models are in place.
        const std::string installer = o.file;
        const std::string dir = join_path(program_dir, builtin_models_folder);
        const std::map<std::string, std::string> had = installed_builtin_models(dir);
        file_ptr in = o.missing() ? file_ptr() : open_file(installer, L"rb");
        if (!o.missing() && !in)
        {
            error = "cannot read " + installer;
            return false;
        }
        // The manifest the installation keeps: the positions of the files in the installer leave it.
        json manifest = o.manifest;
        for (auto& m : manifest["models"].elements())
        {
            m.erase("offset");
            if (m.contains("projector")) m["projector"].erase("offset");
        }
        std::set<std::string> names;
        uint64_t done = 0;
        std::vector<char> b(1u << 20);
        for (const builtin_file& f : builtin_files(o.manifest))
        {
            const std::string& name = f.name;
            const uint64_t size = f.size;
            const uint64_t at = o.start + static_cast<uint64_t>(f.offset);
            if (name.empty() || name.find_first_of("/\\:") != std::string::npos || name.find("..") != std::string::npos)
            {
                error = "invalid file name in the models of the installer: " + name;
                return false;
            }
            names.insert(name);
            if (builtin_in_place(had, dir, f))
            {
                log("model " + name + ": already installed");
                done += size;
                if (progress) progress(done, o.total, name);
                continue;
            }
            if (!in)
            {
                error = "the models of the installer lie in " + builtin_overlay_published_name(ALBIREO_VERSION)
                    + ", which is not beside it";
                return false;
            }
            sha256_stream hash;
            auto copy = [&](const chunk_writer& write) {
                if (_fseeki64(in.get(), static_cast<__int64>(at), SEEK_SET) != 0) return false;
                for (uint64_t left = size; left > 0;)
                {
                    const size_t n = static_cast<size_t>(std::min<uint64_t>(left, b.size()));
                    if (std::fread(b.data(), 1, n, in.get()) != n)
                    {
                        error = "cannot read " + installer;
                        return false;
                    }
                    if (!write(b.data(), n)) return false;
                    hash.update(b.data(), n);
                    left -= n;
                    done += n;
                    if (progress) progress(done, o.total, name);
                }
                return true;
            };
            if (!files.write(join_path(dir, name), copy, error)) return false;
            if (hash.hex() != f.sha)
            {
                error = "the model " + name + " of the installer is damaged";
                return false;
            }
            log("model " + name + ": copied");
        }
        // The models that no longer come with Albireo.
        for (const auto& kv : had)
            if (!names.count(kv.first) && kv.first.find_first_of("/\\:") == std::string::npos
                && kv.first.find("..") == std::string::npos)
                files.remove(join_path(dir, kv.first));
        // The manifest comes last, since the service registers the models it lists.
        const std::string text = manifest.dump_formatted(2) + "\n";
        return files.write(join_path(dir, builtin_manifest_name),
            [&](const chunk_writer& write) { return write(text.data(), text.size()); }, error);
    }

    bool stage_uninstaller(const std::string& program_dir, staged_files& files, std::string& error)
    {
        const std::string self = executable_path();
        const std::string target = join_path(program_dir, "albireo-setup.exe");
        if (_wcsicmp(widen(self).c_str(), widen(target).c_str()) == 0) return true;
        const std::wstring tmp = widen(files.add(target));
        // The program alone: the models or the reference to their file that follow it stay in the installer.
        const builtin_overlay overlay = read_builtin_overlay(self);
        if (overlay.program ? !copy_program(self, tmp, overlay.program, error)
                : !CopyFileW(widen(self).c_str(), tmp.c_str(), FALSE))
        {
            if (error.empty()) error = last_error("cannot copy the uninstaller");
            return false;
        }
        // The copy keeps everything but the payload; when the payload cannot be removed,
        // the uninstaller is simply larger.
        HANDLE u = BeginUpdateResourceW(tmp.c_str(), FALSE);
        if (!u) log(last_error("the uninstaller keeps its payload: BeginUpdateResource"));
        else if (!UpdateResourceW(u, RT_RCDATA, MAKEINTRESOURCEW(IDR_PAYLOAD),
                     MAKELANGID(LANG_NEUTRAL, SUBLANG_NEUTRAL), nullptr, 0))
        {
            log(last_error("the uninstaller keeps its payload: UpdateResource"));
            EndUpdateResourceW(u, TRUE);
        }
        else if (!EndUpdateResourceW(u, FALSE))
        {
            log(last_error("the uninstaller keeps its payload: EndUpdateResource"));
        }
        return true;
    }

    namespace
    {
        // The lines of the log written before the data folder is secured wait here.
        std::mutex log_m;
        bool log_ready = false;
        std::string log_waiting;

        // Appends text after the lines that wait, once the data folder is secured; log_m is held.
        void append_log(const std::string& text)
        {
            log_waiting += text;
            if (!log_ready || log_waiting.empty()) return;
            std::ofstream out(widen(join_path(join_path(data_dir(), "logs"), "setup.log")).c_str(),
                std::ios::app | std::ios::binary);
            out << log_waiting;
            log_waiting.clear();
        }
    }

    bool prepare_data_dir(std::string& error)
    {
        /*
            The installers before this one gave the data folder these permissions at their
            end only: what it holds is checked until an installation of this version records
            the check in the entry of the installed programs (register_uninstall()).
        */
        DWORD checked = 0, size = sizeof(checked);
        const bool content_checked = RegGetValueW(HKEY_LOCAL_MACHINE, uninstall_key, L"DataFolderChecked",
            RRF_RT_REG_DWORD | RRF_SUBKEY_WOW6464KEY, nullptr, &checked, &size) == ERROR_SUCCESS && checked == 1;
        const std::string dir = data_dir();
        // A data folder that another account made, or its link, is no folder of Albireo.
        if ((dir_exists(dir) || is_link(dir)) && !owned_by_system(dir))
        {
            const std::string aside = dir + ".untrusted-" + random_hex(8);
            if (!MoveFileExW(widen(dir).c_str(), widen(aside).c_str(), 0))
            {
                error = last_error(("cannot rename aside " + dir).c_str());
                return false;
            }
            log("the data folder, made by another account, is renamed " + aside);
        }
        if (!secure_parents(dir, error) || !secure_folder(dir, error, !content_checked)) return false;
        for (const char* sub : { "logs", "import", "certificates" }) make_dirs(join_path(dir, sub));
        std::lock_guard<std::mutex> lock(log_m);
        log_ready = true;
        append_log(std::string());
        return true;
    }

    bool write_settings(const install_options& o, std::string& error)
    {
        const std::string path = join_path(data_dir(), "settings.json");
        std::string text;
        json s = json::object();
        if (read_file(path, text, 1u << 20))
        {
            s = json::parse_or_null(text);
            if (!s.is_object()) s = json::object();
        }
        s["port"] = o.port;
        s["models_dir"] = o.models_dir.empty() || o.models_dir == default_models_dir() ? std::string() : o.models_dir;
        // The option of the earlier versions: the service downloads the default model of the catalog in every case.
        s.erase("default_model");
        s["offline"] = o.offline;
        // The service puts its authority in the trusted roots according to this choice.
        s["trust_authority"] = o.trust_certificate;
        if (!write_file_atomic(path, s.dump_formatted(2) + "\n"))
        {
            error = "cannot write " + path;
            return false;
        }
        return true;
    }

    bool stage_bundle(const std::function<void(uint64_t done, uint64_t total, const std::string& file)>& progress,
        std::string& error)
    {
        const std::string bundle = executable_dir();
        std::string body, sig;
        if (!read_file(join_path(bundle, "catalog.json"), body, 16u << 20)
            || !read_file(join_path(bundle, "catalog.json.sig"), sig, 4096))
            return true;
        // The catalog signed with the key of Albireo decides which models of the bundle go.
        const json catalog = json::parse_or_null(body);
        if (!verify_signature(body, sig, feed_public_key_pem) || !catalog["models"].is_array())
        {
            error = "the catalog next to the installer does not bear the signature of Albireo; "
                "its models are not installed";
            return false;
        }
        // The files of the models, and the projector of each model that reads images.
        std::set<std::string> hashes;
        for (const auto& m : catalog["models"].elements())
        {
            hashes.insert(m["sha256"].as_string());
            if (m["projector"].is_object()) hashes.insert(m["projector"]["sha256"].as_string());
        }
        hashes.erase(std::string());
        const std::string inbox = join_path(data_dir(), "import");
        if (!write_file_atomic(join_path(inbox, "catalog.json.sig"), sig)
            || !write_file_atomic(join_path(inbox, "catalog.json"), body))
        {
            error = "cannot copy the catalog of the bundle into " + inbox;
            return false;
        }
        // The models folder of programs (a build tree, an installation) holds the models
        // that come with Albireo, which the installer carries already: they are no bundle.
        const std::string source = join_path(bundle, "models");
        std::set<std::string> builtin;
        std::string text;
        // A variable holds the manifest while the loop walks its array.
        const json manifest = read_file(join_path(source, builtin_manifest_name), text, 16u << 20)
            ? json::parse_or_null(text) : json();
        for (const auto& m : manifest["models"].elements())
        {
            builtin.insert(m["file"].as_string());
            if (m["projector"].is_object()) builtin.insert(m["projector"]["file"].as_string());
        }
        std::vector<std::string> names;
        uint64_t total = 0;
        for (const auto& name : list_dir(source))
        {
            const std::string p = join_path(source, name);
            if (name.size() <= 5 || name.substr(name.size() - 5) != ".gguf" || builtin.count(name) || is_link(p)
                || !file_exists(p))
                continue;
            names.push_back(name);
            total += file_size(p);
        }
        if (!names.empty() && free_disk_space(inbox) < total + (256ull << 20))
        {
            error = "not enough free space in " + inbox + " for the models of the bundle ("
                + std::to_string(total >> 20) + " MB)";
            return false;
        }
        std::vector<char> b(1u << 20);
        uint64_t done = 0;
        std::string rejected;
        for (const auto& name : names)
        {
            // Copied under a name the service leaves alone, then named once its hash is one of the catalog.
            const std::string target = join_path(inbox, name);
            const std::string tmp = target + ".tmp-" + random_hex(8);
            sha256_stream hash;
            bool ok = false;
            {
                file_ptr in = open_file(join_path(source, name), L"rb");
                file_ptr out = open_file(tmp, L"wb");
                ok = in && out;
                for (size_t n = 0; ok && (n = std::fread(b.data(), 1, b.size(), in.get())) > 0;)
                {
                    ok = std::fwrite(b.data(), 1, n, out.get()) == n;
                    hash.update(b.data(), n);
                    done += n;
                    if (progress) progress(done, total, name);
                }
                ok = ok && !std::ferror(in.get()) && std::fflush(out.get()) == 0;
            }
            if (ok && hashes.count(hash.hex()) && rename_file(tmp, target)) continue;
            remove_file(tmp);
            rejected += (rejected.empty() ? "" : ", ") + name;
        }
        if (rejected.empty()) return true;
        error = "the models " + rejected + " of the bundle cannot be read, or are not those of its catalog";
        return false;
    }

    bool prepare_certificates(bool new_installation, std::string& error)
    {
        // A new installation lets the service make its own authority: none found in the folder stays.
        const std::string dir = join_path(data_dir(), "certificates");
        if (new_installation && !remove_certificate_files(dir))
        {
            error = last_error(("cannot replace the certificates of " + dir).c_str());
            return false;
        }
        return true;
    }

    bool authority_trusted()
    {
        return albireo::authority_trusted();
    }

    bool trust_authority(std::string& error)
    {
        return albireo::trust_authority(join_path(data_dir(), "certificates"), error);
    }

    void untrust_authority()
    {
        albireo::untrust_authority();
    }

    bool register_uninstall(const std::string& program_dir, uint64_t size_bytes, std::string& error)
    {
        HKEY k = nullptr;
        if (RegCreateKeyExW(HKEY_LOCAL_MACHINE, uninstall_key, 0, nullptr, 0, KEY_WRITE | KEY_WOW64_64KEY, nullptr, &k,
                nullptr) != ERROR_SUCCESS)
        {
            error = "cannot write the registry";
            return false;
        }
        auto str = [&](const wchar_t* name, const std::wstring& v) {
            RegSetValueExW(k, name, 0, REG_SZ, reinterpret_cast<const BYTE*>(v.c_str()),
                static_cast<DWORD>((v.size() + 1) * sizeof(wchar_t)));
        };
        auto dword = [&](const wchar_t* name, DWORD v) {
            RegSetValueExW(k, name, 0, REG_DWORD, reinterpret_cast<const BYTE*>(&v), sizeof(v));
        };
        const std::wstring dir = widen(program_dir);
        const std::wstring setup = L"\"" + widen(join_path(program_dir, "albireo-setup.exe")) + L"\"";
        str(L"DisplayName", widen(ALBIREO_FULL_NAME));
        str(L"DisplayVersion", widen(ALBIREO_VERSION));
        // The entry names no publisher: the one the versions up to 1.0.24 wrote there leaves it.
        RegDeleteValueW(k, L"Publisher");
        str(L"DisplayIcon", widen(join_path(program_dir, "albireo-tray.exe")) + L",0");
        str(L"InstallLocation", dir);
        str(L"UninstallString", setup + L" /uninstall");
        str(L"QuietUninstallString", setup + L" /uninstall /silent");
        str(L"URLInfoAbout", widen(ALBIREO_WEBSITE_URL));
        str(L"HelpLink", widen(ALBIREO_PROJECT_URL));
        str(L"Contact", widen(ALBIREO_CONTACT_EMAIL));
        str(L"Comments", L"Local language models, based on the open source Dlib-Transformer-extensions library");
        time_t now = time(nullptr);
        tm t;
        gmtime_s(&t, &now);
        wchar_t date[16];
        swprintf(date, 16, L"%04d%02d%02d", t.tm_year + 1900, t.tm_mon + 1, t.tm_mday);
        str(L"InstallDate", date);
        dword(L"EstimatedSize", static_cast<DWORD>(size_bytes / 1024));
        dword(L"NoModify", 1);
        dword(L"NoRepair", 1);
        dword(L"VersionMajor", ALBIREO_VERSION_MAJOR);
        dword(L"VersionMinor", ALBIREO_VERSION_MINOR);
        // The content of the data folder was checked at the start of this installation (prepare_data_dir()).
        dword(L"DataFolderChecked", 1);
        RegCloseKey(k);
        return true;
    }

    void remove_uninstall()
    {
        RegDeleteKeyExW(HKEY_LOCAL_MACHINE, uninstall_key, KEY_WOW64_64KEY, 0);
    }

    uninstall_entry save_uninstall_entry()
    {
        uninstall_entry entry;
        HKEY k = nullptr;
        if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, uninstall_key, 0, KEY_READ | KEY_WOW64_64KEY, &k) != ERROR_SUCCESS)
            return entry;
        entry.present = true;
        for (DWORD i = 0;; ++i)
        {
            wchar_t name[16384];
            DWORD name_size = 16384, type = 0, data_size = 0;
            if (RegEnumValueW(k, i, name, &name_size, nullptr, &type, nullptr, &data_size) != ERROR_SUCCESS) break;
            uninstall_entry::value v;
            v.name.assign(name, name_size);
            v.type = type;
            v.data.resize(data_size);
            name_size = 16384;
            if (RegEnumValueW(k, i, name, &name_size, nullptr, &type, v.data.empty() ? nullptr : &v.data[0],
                    &data_size) != ERROR_SUCCESS)
                break;
            v.data.resize(data_size);
            entry.values.push_back(v);
        }
        RegCloseKey(k);
        return entry;
    }

    void restore_uninstall_entry(const uninstall_entry& entry)
    {
        remove_uninstall();
        if (!entry.present) return;
        HKEY k = nullptr;
        if (RegCreateKeyExW(HKEY_LOCAL_MACHINE, uninstall_key, 0, nullptr, 0, KEY_WRITE | KEY_WOW64_64KEY, nullptr, &k,
                nullptr) != ERROR_SUCCESS)
        {
            log(last_error("cannot write back the entry of the installed programs"));
            return;
        }
        for (const auto& v : entry.values)
            RegSetValueExW(k, v.name.c_str(), 0, v.type, v.data.empty() ? nullptr : v.data.data(),
                static_cast<DWORD>(v.data.size()));
        RegCloseKey(k);
    }

    void set_autostart(const std::string& program_dir, bool on)
    {
        HKEY k = nullptr;
        if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, run_key, 0, KEY_WRITE | KEY_WOW64_64KEY, &k) != ERROR_SUCCESS) return;
        if (on)
        {
            const std::wstring v = L"\"" + widen(join_path(program_dir, "albireo-tray.exe")) + L"\"";
            RegSetValueExW(k, L"Albireo", 0, REG_SZ, reinterpret_cast<const BYTE*>(v.c_str()),
                static_cast<DWORD>((v.size() + 1) * sizeof(wchar_t)));
        }
        else
        {
            RegDeleteValueW(k, L"Albireo");
        }
        RegCloseKey(k);
    }

    void create_shortcuts(const std::string& program_dir, bool desktop)
    {
        const std::wstring tray = widen(join_path(program_dir, "albireo-tray.exe"));
        const std::wstring desc = L"Albireo";
        create_link(widen(start_menu_link()), tray, L"--open", desc);
        if (desktop) create_link(widen(desktop_link()), tray, L"--open", desc);
        else remove_file(desktop_link());
    }

    void remove_shortcuts()
    {
        remove_file(start_menu_link());
        remove_file(desktop_link());
    }

    bool launch_unelevated(const std::string& program, const std::string& args)
    {
        /*
            The desktop runs with the rights of the user: its shell starts the program, so
            that the tray does not inherit the rights of the installer.
        */
        bool ok = false;
        IShellWindows* windows = nullptr;
        if (SUCCEEDED(CoCreateInstance(CLSID_ShellWindows, nullptr, CLSCTX_LOCAL_SERVER, IID_IShellWindows,
                reinterpret_cast<void**>(&windows))))
        {
            VARIANT empty;
            VariantInit(&empty);
            long hwnd = 0;
            IDispatch* disp = nullptr;
            if (SUCCEEDED(windows->FindWindowSW(&empty, &empty, SWC_DESKTOP, &hwnd, SWFO_NEEDDISPATCH, &disp)) && disp)
            {
                IServiceProvider* sp = nullptr;
                if (SUCCEEDED(disp->QueryInterface(IID_IServiceProvider, reinterpret_cast<void**>(&sp))))
                {
                    IShellBrowser* browser = nullptr;
                    if (SUCCEEDED(sp->QueryService(SID_STopLevelBrowser, IID_IShellBrowser,
                        reinterpret_cast<void**>(&browser))))
                    {
                        IShellView* view = nullptr;
                        if (SUCCEEDED(browser->QueryActiveShellView(&view)))
                        {
                            IDispatch* bg = nullptr;
                            if (SUCCEEDED(view->GetItemObject(SVGIO_BACKGROUND, IID_IDispatch,
                                reinterpret_cast<void**>(&bg))))
                            {
                                IShellFolderViewDual* dual = nullptr;
                                if (SUCCEEDED(bg->QueryInterface(IID_IShellFolderViewDual,
                                    reinterpret_cast<void**>(&dual))))
                                {
                                    IDispatch* app = nullptr;
                                    if (SUCCEEDED(dual->get_Application(&app)))
                                    {
                                        IShellDispatch2* shell = nullptr;
                                        if (SUCCEEDED(app->QueryInterface(IID_IShellDispatch2,
                                            reinterpret_cast<void**>(&shell))))
                                        {
                                            BSTR file = SysAllocString(widen(program).c_str());
                                            VARIANT vargs, vdir, vop, vshow;
                                            VariantInit(&vargs);
                                            vargs.vt = VT_BSTR;
                                            vargs.bstrVal = SysAllocString(widen(args).c_str());
                                            VariantInit(&vdir);
                                            VariantInit(&vop);
                                            VariantInit(&vshow);
                                            vshow.vt = VT_I4;
                                            vshow.lVal = SW_SHOWNORMAL;
                                            ok = SUCCEEDED(shell->ShellExecute(file, vargs, vdir, vop, vshow));
                                            VariantClear(&vargs);
                                            SysFreeString(file);
                                            shell->Release();
                                        }
                                        app->Release();
                                    }
                                    dual->Release();
                                }
                                bg->Release();
                            }
                            view->Release();
                        }
                        browser->Release();
                    }
                    sp->Release();
                }
                disp->Release();
            }
            windows->Release();
        }
        // Started from here, the program would receive the rights of the installer.
        if (!ok) log("the shell of the desktop did not start " + program);
        return ok;
    }

    namespace
    {
        // Whether a server accepts a connection on the port of the loopback address; WSAStartup() was called.
        bool port_accepts(int port)
        {
            SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
            if (s == INVALID_SOCKET) return false;
            sockaddr_in a = {};
            a.sin_family = AF_INET;
            a.sin_port = htons(static_cast<u_short>(port));
            a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            const bool ok = connect(s, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0;
            closesocket(s);
            return ok;
        }

        // The port of settings.json, which the service rewrites when it falls back on its last port.
        int settings_port()
        {
            std::string text;
            if (!read_file(join_path(data_dir(), "settings.json"), text, 1u << 20)) return 8443;
            const long long port = json::parse_or_null(text)["port"].as_int(8443);
            return port >= 1024 && port <= 65535 ? static_cast<int>(port) : 8443;
        }

        typedef DWORD(WINAPI* tcp_table_function)(PVOID, PDWORD, BOOL, ULONG, TCP_TABLE_CLASS, ULONG);

        /*
            Whether the process pid listens on the TCP port of the IPv4 addresses: 1 when it
            does, 0 when no process does or another one, -1 when the table of the listening
            sockets cannot be read or does not name the process of a socket on that port.
            iphlpapi.dll comes from System32 only, at the first call.
        */
        int listened_by(DWORD pid, int port)
        {
            static const tcp_table_function table_of = []() {
                HMODULE m = LoadLibraryExW(L"iphlpapi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
                return m ? reinterpret_cast<tcp_table_function>(
                    reinterpret_cast<void*>(GetProcAddress(m, "GetExtendedTcpTable"))) : nullptr;
            }();
            if (!table_of) return -1;
            std::vector<unsigned char> buffer;
            ULONG size = 16384;
            DWORD r = ERROR_INSUFFICIENT_BUFFER;
            // The table grows between the two calls when sockets open meanwhile.
            for (int attempt = 0; attempt < 4 && r == ERROR_INSUFFICIENT_BUFFER; ++attempt)
            {
                buffer.resize(size + 4096);
                size = static_cast<ULONG>(buffer.size());
                r = table_of(buffer.data(), &size, FALSE, AF_INET, TCP_TABLE_OWNER_PID_LISTENER, 0);
            }
            if (r != NO_ERROR) return -1;
            const MIB_TCPTABLE_OWNER_PID* table = reinterpret_cast<const MIB_TCPTABLE_OWNER_PID*>(buffer.data());
            int found = 0;
            for (DWORD i = 0; i < table->dwNumEntries; ++i)
            {
                const MIB_TCPROW_OWNER_PID& row = table->table[i];
                if (ntohs(static_cast<u_short>(row.dwLocalPort)) != port) continue;
                if (row.dwOwningPid == pid) return 1;
                if (row.dwOwningPid == 0) found = -1;
            }
            return found;
        }
    }

    bool wait_for_service(unsigned timeout_ms, std::string& error)
    {
        service_handles h;
        if (!open_service(h, SERVICE_QUERY_STATUS))
        {
            error = last_error("cannot open the service");
            return false;
        }
        WSADATA wsa;
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0)
        {
            error = "cannot use the network interface of Windows";
            return false;
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        bool ok = false;
        for (;;)
        {
            SERVICE_STATUS_PROCESS sp = {};
            DWORD needed = 0;
            if (!QueryServiceStatusEx(h.svc, SC_STATUS_PROCESS_INFO, reinterpret_cast<LPBYTE>(&sp), sizeof(sp),
                    &needed))
            {
                error = last_error("cannot query the service");
                break;
            }
            if (sp.dwCurrentState == SERVICE_STOPPED)
            {
                const DWORD code = sp.dwWin32ExitCode == ERROR_SERVICE_SPECIFIC_ERROR ? sp.dwServiceSpecificExitCode
                    : sp.dwWin32ExitCode;
                // A stop without an error is the one of the service itself: for an update it started, or when asked.
                if (code == NO_ERROR)
                {
                    log("the service stopped by itself after its start, without an error");
                    ok = true;
                    break;
                }
                error = "the service stopped at its start (exit code " + std::to_string(code) + ")";
                break;
            }
            if (sp.dwCurrentState == SERVICE_RUNNING)
            {
                /*
                    The server of the service listens on the port, not another program that
                    took it meanwhile; a connection to the port tells it only when the table
                    of the sockets does not name their processes.
                */
                const int port = settings_port();
                const int listener = listened_by(sp.dwProcessId, port);
                if (listener == 1 || (listener < 0 && port_accepts(port)))
                {
                    ok = true;
                    break;
                }
            }
            if (std::chrono::steady_clock::now() > deadline)
            {
                error = "the service did not open its port " + std::to_string(settings_port()) + " within "
                    + std::to_string(timeout_ms / 1000) + " seconds";
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
        WSACleanup();
        return ok;
    }

    void log_service_tail()
    {
        std::string text;
        if (!read_file(join_path(join_path(data_dir(), "logs"), "service.log"), text, 64u << 20) || text.empty())
            return;
        // The last lines, those of the start that failed.
        const size_t keep = 4096;
        if (text.size() > keep)
        {
            const size_t from = text.find('\n', text.size() - keep);
            text = text.substr(from == std::string::npos ? text.size() - keep : from + 1);
        }
        log("the end of the log of the service:\n" + text);
    }

    namespace
    {
        // Removes a link alone, without what it leads to; its attributes are its own.
        void remove_link(const std::string& p)
        {
            const std::wstring w = widen(p);
            if (GetFileAttributesW(w.c_str()) & FILE_ATTRIBUTE_DIRECTORY) RemoveDirectoryW(w.c_str());
            else DeleteFileW(w.c_str());
        }

        const char* const file_list_name = "albireo-files.json";

        // The files the list of an installation names, relative to its folder; a name that
        // would lead out of the folder is left out.
        std::vector<std::string> listed_files(const std::string& program_dir, bool& found)
        {
            std::string text;
            found = read_file(join_path(program_dir, file_list_name), text, 16u << 20);
            const json list = found ? json::parse_or_null(text) : json();
            std::vector<std::string> out;
            for (const auto& f : list["files"].elements())
            {
                const std::string rel = f.as_string();
                if (!rel.empty() && rel[0] != '\\' && rel[0] != '/' && rel.find(':') == std::string::npos
                    && rel.find("..") == std::string::npos)
                    out.push_back(rel);
            }
            return out;
        }

        // The files under base\rel, named relative to base, without following the links.
        void collect_files(const std::string& base, const std::string& rel, std::vector<std::string>& out)
        {
            for (const auto& name : list_dir(join_path(base, rel)))
            {
                const std::string r = join_path(rel, name);
                const std::string p = join_path(base, r);
                if (!is_link(p) && dir_exists(p)) collect_files(base, r, out);
                else out.push_back(r);
            }
        }

        // The folders and the programs of Albireo at the top of a folder of programs.
        const char* const albireo_folders[] = { "engines", "web", "licenses", "models", "speech" };
        const char* const albireo_programs[] = { "albireo-service.exe", "albireo-tray.exe", "albireo-speech.exe",
            "albireo-setup.exe" };

        bool albireo_entry(const std::string& name)
        {
            for (const char* f : albireo_folders)
                if (_stricmp(name.c_str(), f) == 0) return true;
            for (const char* f : albireo_programs)
                if (_stricmp(name.c_str(), f) == 0) return true;
            return _stricmp(name.c_str(), file_list_name) == 0;
        }

        /*
            Whether an entry at the top of the folder of the programs stays after its removal:
            a folder of keep or a folder that holds one, and, when the folder does not go
            whole (all false), what is neither Albireo's nor made by its programs.
        */
        bool stays(const std::string& name, const std::wstring& path, bool all, const std::vector<std::wstring>& keep)
        {
            for (const auto& k : keep)
                if (same_or_inside(k, path)) return true;
            return !all && !program_made(name) && !albireo_entry(name);
        }

        // Whether the folder of the programs holds an entry that stays, or one that does not.
        bool holds(const std::string& folder, bool all, const std::vector<std::wstring>& keep, bool staying)
        {
            for (const auto& name : list_dir(folder))
                if (stays(name, full_folder(join_path(folder, name)), all, keep) == staying) return true;
            return false;
        }

        // The files of Albireo in a folder of programs, known by their places: its programs, and
        // the files of its engines, web application, licenses, models and voices.
        std::vector<std::string> albireo_files(const std::string& program_dir)
        {
            std::vector<std::string> files;
            for (const char* name : albireo_programs)
                if (file_exists(join_path(program_dir, name))) files.push_back(name);
            for (const char* folder : albireo_folders)
                if (!is_link(join_path(program_dir, folder))) collect_files(program_dir, folder, files);
            return files;
        }

        // Removes the folders under dir that hold nothing, deepest first, without following the links.
        void remove_empty_folders(const std::string& dir)
        {
            for (const auto& name : list_dir(dir))
            {
                const std::string p = join_path(dir, name);
                if (is_link(p) || !dir_exists(p)) continue;
                remove_empty_folders(p);
                RemoveDirectoryW(widen(p).c_str());
            }
        }

        // A path as Windows compares it: "\" between its parts.
        std::wstring windows_path(const std::string& p)
        {
            std::wstring w = widen(p);
            std::replace(w.begin(), w.end(), L'/', L'\\');
            return w;
        }

        /*
            Removes what folder holds by the rules of remove_installation(): everything with
            all, otherwise the files the programs make, and at the top of the folder of the
            programs the content of the folders of Albireo.  The folders of keep, and the
            file skip, stay; the folders left empty go.  With last, a file in use goes at the
            next restart of Windows; otherwise it stays for a later pass.
        */
        void clear_folder(const std::string& folder, bool all, bool top, const std::vector<std::wstring>& keep,
            const std::wstring& skip, bool last)
        {
            for (const auto& name : list_dir(folder))
            {
                const std::string p = join_path(folder, name);
                const std::wstring w = full_folder(p);
                if (same_text(w, skip)
                    || std::any_of(keep.begin(), keep.end(), [&](const std::wstring& k) { return same_text(w, k); }))
                    continue;
                if (is_link(p))
                {
                    if (all) remove_link(p);
                    continue;
                }
                if (dir_exists(p))
                {
                    bool albireo = false;
                    for (const char* f : albireo_folders) albireo = albireo || (top && _stricmp(name.c_str(), f) == 0);
                    // A folder of the user, in a folder of the programs that does not go whole, stays.
                    if (!all && !albireo) continue;
                    clear_folder(p, true, false, keep, skip, last);
                    RemoveDirectoryW(w.c_str());
                    continue;
                }
                if (!all && !program_made(name) && !(top && albireo_entry(name))) continue;
                if (last) delete_file(p);
                else if (!DeleteFileW(w.c_str()) && GetLastError() == ERROR_ACCESS_DENIED)
                {
                    SetFileAttributesW(w.c_str(), FILE_ATTRIBUTE_NORMAL);
                    DeleteFileW(w.c_str());
                }
            }
        }

        /*
            The removal that the copy of the uninstaller finishes once the uninstaller ends:
            the folder of the programs, the uninstaller in it, whether the folder goes whole,
            and the folders that stay.
        */
        struct removal_plan
        {
            std::string program_dir;
            std::string uninstaller;
            bool all = false;
            std::vector<std::string> keep;
        };
        removal_plan pending_removal;
        bool removal_pending = false;

        // The folder of the system programs, from which the helper processes start.
        std::wstring system_folder()
        {
            wchar_t buf[MAX_PATH];
            const UINT n = GetSystemDirectoryW(buf, MAX_PATH);
            return std::wstring(buf, n < MAX_PATH ? n : 0);
        }

        /*
            Deletes file and then folder once the process that runs file ends: cmd and ping
            of System32, by their full paths and from System32, try once a second for half a
            minute.  cmd expands %name% even between quotes: such paths wait for the restart
            of Windows, for which both are recorded first.
        */
        void delete_after_exit(const std::string& file, const std::string& folder)
        {
            MoveFileExW(widen(file).c_str(), nullptr, MOVEFILE_DELAY_UNTIL_REBOOT);
            MoveFileExW(widen(folder).c_str(), nullptr, MOVEFILE_DELAY_UNTIL_REBOOT);
            const std::wstring system = system_folder();
            const std::wstring f = widen(file), d = widen(folder);
            if (system.empty() || (f + d).find(L'%') != std::wstring::npos) return;
            const std::wstring cmd_exe = system + L"\\cmd.exe";
            std::wstring cmd = L"\"" + cmd_exe + L"\" /d /s /c \"for /l %i in (1,1,30) do (del /f /q \"" + f
                + L"\" 2>nul & if not exist \"" + f + L"\" (rd \"" + d + L"\" 2>nul & exit) & \"" + system
                + L"\\PING.EXE\" -n 2 127.0.0.1 >nul)\"";
            STARTUPINFOW si = {};
            si.cb = sizeof(si);
            PROCESS_INFORMATION pi = {};
            if (CreateProcessW(cmd_exe.c_str(), &cmd[0], nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr,
                    system.c_str(), &si, &pi))
            {
                CloseHandle(pi.hThread);
                CloseHandle(pi.hProcess);
            }
        }
    }

    void remove_folder(const std::string& path)
    {
        if (is_link(path))
        {
            remove_link(path);
            return;
        }
        if (!dir_exists(path)) return;
        for (const auto& name : list_dir(path))
        {
            const std::string p = join_path(path, name);
            if (is_link(p)) remove_link(p);
            else if (dir_exists(p)) remove_folder(p);
            else delete_file(p);
        }
        if (!RemoveDirectoryW(widen(path).c_str()))
            MoveFileExW(widen(path).c_str(), nullptr, MOVEFILE_DELAY_UNTIL_REBOOT);
    }

    std::set<int> served_ports(const std::string& data_folder)
    {
        std::string text;
        const json settings = read_file(join_path(data_folder, "settings.json"), text, 1u << 20)
            ? json::parse_or_null(text) : json();
        std::set<int> ports;
        const long long port = settings["port"].as_int(8443);
        if (port >= 1 && port <= 65535) ports.insert(static_cast<int>(port));
        const std::string db = join_path(data_folder, "albireo.db");
        if (!file_exists(db)) return ports;
        try
        {
            store s(db);
            for (int p : browser_storage::parse_ports(s.value("server_port") + "," + s.value("served_ports")))
                ports.insert(p);
        }
        catch (const std::exception& e)
        {
            log(std::string("the ports served cannot be read from the database: ") + e.what());
        }
        return ports;
    }

    namespace
    {
        // An account that has a profile on this computer: its identifier and the folder of its profile.
        struct account
        {
            std::wstring sid;
            std::string home;
        };

        // A value of the registry of type REG_SZ or REG_EXPAND_SZ, not expanded, or an empty string.
        std::wstring raw_string(HKEY root, const std::wstring& key, const wchar_t* name)
        {
            std::vector<wchar_t> buf(2048);
            DWORD bytes = static_cast<DWORD>(buf.size() * sizeof(wchar_t));
            if (RegGetValueW(root, key.c_str(), name, RRF_RT_REG_SZ | RRF_RT_REG_EXPAND_SZ | RRF_NOEXPAND, nullptr,
                    buf.data(), &bytes) != ERROR_SUCCESS)
                return std::wstring();
            return buf.data();
        }

        // The accounts of the people of this computer, the accounts of the services aside.
        std::vector<account> accounts()
        {
            std::vector<account> out;
            const std::wstring list = L"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion\\ProfileList";
            HKEY k = nullptr;
            if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, list.c_str(), 0, KEY_READ | KEY_WOW64_64KEY, &k) != ERROR_SUCCESS)
                return out;
            const std::wstring windows = full_folder(known_folder(FOLDERID_Windows, "C:\\Windows"));
            for (DWORD i = 0;; ++i)
            {
                wchar_t name[256];
                DWORD size = 256;
                const LONG r = RegEnumKeyExW(k, i, name, &size, nullptr, nullptr, nullptr, nullptr);
                if (r == ERROR_NO_MORE_ITEMS) break;
                if (r != ERROR_SUCCESS) continue;
                const std::wstring sid(name, size);
                // SYSTEM, the local service and the network service.
                if (sid == L"S-1-5-18" || sid == L"S-1-5-19" || sid == L"S-1-5-20") continue;
                const std::wstring raw = raw_string(k, sid, L"ProfileImagePath");
                wchar_t expanded[2048];
                const DWORD n = raw.empty() ? 0 : ExpandEnvironmentStringsW(raw.c_str(), expanded, 2048);
                if (n == 0 || n > 2048) continue;
                account a;
                a.sid = sid;
                a.home = narrow(expanded);
                if (!dir_exists(a.home) || same_or_inside(full_folder(a.home), windows)) continue;
                out.push_back(a);
            }
            RegCloseKey(k);
            return out;
        }

        // A folder of the application data of an account, the folder from which it is reached through no link.
        struct data_root
        {
            std::string folder;
            std::string base;
            bool local = true;      // AppData\Local, else AppData\Roaming
        };

        /*
            The folders of the application data of an account: those of its profile, and those the
            registry of the account, when it is signed in, places elsewhere (User Shell Folders),
            each reached from itself.
        */
        std::vector<data_root> data_roots(const account& a)
        {
            const std::string app_data = join_path(a.home, "AppData");
            std::vector<data_root> out;
            data_root local, roaming;
            local.folder = join_path(app_data, "Local");
            local.base = a.home;
            roaming.folder = join_path(app_data, "Roaming");
            roaming.base = a.home;
            roaming.local = false;
            out.push_back(local);
            out.push_back(roaming);
            const std::wstring key
                = a.sid + L"\\Software\\Microsoft\\Windows\\CurrentVersion\\Explorer\\User Shell Folders";
            for (const data_root& usual : { local, roaming })
            {
                std::wstring p = raw_string(HKEY_USERS, key, usual.local ? L"Local AppData" : L"AppData");
                // %USERPROFILE% alone names the account: the other variables would be those of this program.
                const std::wstring profile = L"%USERPROFILE%";
                if (p.size() >= profile.size() && same_text(p.substr(0, profile.size()), profile))
                    p = widen(a.home) + p.substr(profile.size());
                if (p.empty() || p.find(L'%') != std::wstring::npos) continue;
                data_root moved = usual;
                moved.folder = narrow(p);
                moved.base = moved.folder;
                if (!dir_exists(moved.folder) || same_text(full_folder(moved.folder), full_folder(usual.folder)))
                    continue;
                out.push_back(moved);
            }
            return out;
        }

        void add_once(std::vector<std::string>& list, const std::string& item)
        {
            if (std::find(list.begin(), list.end(), item) == list.end()) list.push_back(item);
        }
    }

    browser_storage_removal remove_browser_storage(const std::set<int>& ports,
        const std::function<bool(const std::vector<std::string>& busy)>& retry)
    {
        browser_storage_removal result;
        // The rights of the administrators over the files of every account, used through handles alone.
        enable_privilege(L"SeBackupPrivilege");
        enable_privilege(L"SeRestorePrivilege");
        struct target
        {
            std::string path;
            std::string base;
            std::string aside;
            std::string who;
        };
        std::vector<target> targets;
        size_t profiles = 0;
        for (const auto& a : accounts())
        {
            const std::string account_name = file_name(a.home);
            for (const auto& root : data_roots(a))
            {
                const std::vector<browser_storage::profile> found = root.local
                    ? browser_storage::find_profiles(root.folder, std::string())
                    : browser_storage::find_profiles(std::string(), root.folder);
                for (const auto& p : found)
                {
                    ++profiles;
                    // The ports the storage of a profile marks as those of Albireo count for that profile alone.
                    std::set<int> own = ports;
                    for (int port : browser_storage::marked_ports(p)) own.insert(port);
                    // A profile that profiles.ini places outside the folder of the account is reached from itself.
                    const bool inside = same_or_inside(full_folder(p.folder), full_folder(root.base));
                    for (const auto& path : browser_storage::find_storage(p, own))
                    {
                        target t;
                        t.path = path;
                        t.base = inside ? root.base : p.folder;
                        t.aside = p.folder;
                        t.who = p.browser + " (" + account_name + ")";
                        targets.push_back(t);
                    }
                }
            }
        }
        std::string listed;
        for (int port : ports) listed += (listed.empty() ? "" : ", ") + std::to_string(port);
        log("browsers: " + std::to_string(profiles) + " profiles, " + std::to_string(targets.size())
            + " folders of the storage of Albireo, the ports served " + listed);
        // The folders deleted, counted by browser: the log names the folders that stay alone.
        std::map<std::string, size_t> deleted;
        for (;;)
        {
            std::vector<target> busy;
            for (const auto& t : targets)
            {
                std::string detail;
                switch (remove_tree_link_free(t.path, t.base, t.aside, &detail))
                {
                case tree_removal::removed:
                    ++result.removed;
                    ++deleted[t.who];
                    break;
                case tree_removal::absent:
                    break;
                case tree_removal::busy:
                    busy.push_back(t);
                    break;
                case tree_removal::failed:
                    add_once(result.kept, t.who);
                    log("the folder " + t.path + " stays: " + (detail.empty()
                        ? std::string("a link leads to it, or an entry of it cannot be deleted") : detail));
                    break;
                }
            }
            if (busy.empty()) break;
            std::vector<std::string> names;
            for (const auto& t : busy) add_once(names, t.who);
            if (retry && retry(names))
            {
                targets = busy;
                continue;
            }
            for (const auto& t : busy)
            {
                add_once(result.kept, t.who);
                log("the folder " + t.path + " stays: a browser holds it open");
            }
            break;
        }
        for (const auto& d : deleted) log("browsers: " + std::to_string(d.second) + " folders deleted for " + d.first);
        return result;
    }

    void remove_user_settings()
    {
        const std::wstring key = L"Software\\Albireo";
        RegDeleteTreeW(HKEY_CURRENT_USER, key.c_str());
        for (DWORD i = 0;; ++i)
        {
            wchar_t name[256];
            DWORD size = 256;
            const LONG r = RegEnumKeyExW(HKEY_USERS, i, name, &size, nullptr, nullptr, nullptr, nullptr);
            if (r == ERROR_NO_MORE_ITEMS) break;
            if (r != ERROR_SUCCESS) continue;
            const std::wstring sid(name, size);
            // The classes of an account and the profile of the new accounts hold no preference of the icon.
            if (sid == L".DEFAULT" || (sid.size() > 8 && sid.compare(sid.size() - 8, 8, L"_Classes") == 0)) continue;
            RegDeleteTreeW(HKEY_USERS, (sid + L"\\" + key).c_str());
        }
    }

    void write_file_list(const std::string& program_dir, const std::vector<std::string>& files)
    {
        bool found = false;
        std::vector<std::string> before = listed_files(program_dir, found);
        // The first list also names what an earlier installation left in the places of Albireo.
        if (!found) before = albireo_files(program_dir);
        std::set<std::string> names;
        for (const auto& rel : before)
            if (file_exists(join_path(program_dir, rel))) names.insert(rel);
        // The files given are paths in program_dir, written as the installation writes it.
        std::string prefix = program_dir;
        if (!prefix.empty() && prefix.back() != '\\' && prefix.back() != '/') prefix += '\\';
        for (const auto& f : files)
            if (f.size() > prefix.size() && f.compare(0, prefix.size(), prefix) == 0)
                names.insert(f.substr(prefix.size()));
        json list = json::array();
        for (const auto& n : names) list.push_back(n);
        json doc = json::object();
        doc["files"] = list;
        if (!write_file_atomic(join_path(program_dir, file_list_name), doc.dump_formatted(2) + "\n"))
            log("cannot write the list of the files of " + program_dir);
    }

    void stage_stale_files(const std::string& program_dir, staged_files& files)
    {
        std::vector<std::wstring> placed;
        for (const auto& f : files.targets()) placed.push_back(windows_path(f));
        // The folders of the user that an earlier version accepted inside these folders keep their files.
        std::vector<std::wstring> kept = { full_folder(data_dir()) };
        std::string text;
        if (read_file(join_path(data_dir(), "settings.json"), text, 1u << 20))
        {
            const std::string models = json::parse_or_null(text)["models_dir"].as_string();
            if (!models.empty()) kept.push_back(full_folder(models));
        }
        for (const char* folder : { "engines", "web", "licenses", "speech" })
        {
            const std::string top = join_path(program_dir, folder);
            if (is_link(top) || !dir_exists(top)) continue;
            std::vector<std::string> found;
            collect_files(program_dir, folder, found);
            for (const auto& rel : found)
            {
                const std::string p = join_path(program_dir, rel);
                // remove_old_files() deletes the files an update set aside or left unfinished.
                if (is_link(p) || program_made(file_name(p))) continue;
                const std::wstring w = windows_path(p);
                if (std::any_of(placed.begin(), placed.end(), [&](const std::wstring& t) { return same_text(t, w); }))
                    continue;
                const std::wstring full = full_folder(p);
                const auto inside = [&](const std::wstring& k) { return same_or_inside(full, k); };
                if (std::any_of(kept.begin(), kept.end(), inside)) continue;
                files.remove(p);
                log("no longer part of Albireo, set aside with the change: " + rel);
            }
        }
    }

    void remove_empty_program_folders(const std::string& program_dir)
    {
        for (const char* folder : { "engines", "web", "licenses", "speech" })
        {
            const std::string top = join_path(program_dir, folder);
            if (!is_link(top) && dir_exists(top)) remove_empty_folders(top);
        }
    }

    bool remove_installation(const std::string& program_dir, const std::vector<std::string>& keep)
    {
        bool found = false;
        std::vector<std::string> files = listed_files(program_dir, found);
        // An installation older than the list: the files of Albireo, known by their places.
        if (!found) files = albireo_files(program_dir);
        files.push_back(file_list_name);
        const std::wstring dir = full_folder(program_dir);
        // The folder goes whole, unless it is a drive root or a folder of Windows or of the users.
        bool all = removable_folder(program_dir);
        if (!all) log("the folder " + program_dir + " is a folder of the system: only the files of Albireo go");
        std::vector<std::wstring> kept;
        for (const auto& k : keep)
        {
            const std::wstring w = full_folder(k);
            if (k.empty() || !same_or_inside(w, dir)) continue;
            // The folder of the programs kept whole keeps what Albireo did not install.
            if (same_text(w, dir)) all = false;
            else kept.push_back(w);
        }
        const std::wstring self = full_folder(executable_path());
        const bool inside = same_or_inside(self, dir);
        // A copy of the uninstaller of the folder finishes the removal once it ends: a file in use
        // goes at the restart of Windows only when nothing comes after this pass.
        const bool last = !inside;
        log("removal of " + program_dir);
        for (const auto& rel : files)
        {
            const std::string p = join_path(program_dir, rel);
            if (same_text(full_folder(p), self)) continue;
            if (is_link(p)) remove_link(p);
            else if (file_exists(p)) delete_file(p);
        }
        clear_folder(program_dir, all, true, kept, self, last);
        const bool removed = RemoveDirectoryW(dir.c_str()) != 0 || !dir_exists(program_dir);
        const bool others = !removed && holds(program_dir, all, kept, true);
        if (others) log("the folder " + program_dir + " stays with the folders kept, or with other files");
        if (!removed && inside)
        {
            pending_removal.program_dir = program_dir;
            pending_removal.uninstaller = narrow(self);
            pending_removal.all = all;
            pending_removal.keep.clear();
            for (const auto& k : kept) pending_removal.keep.push_back(narrow(k));
            removal_pending = true;
        }
        else if (!removed)
        {
            // The last resort: what stays in use goes at the restart of Windows, then the folder if empty.
            MoveFileExW(dir.c_str(), nullptr, MOVEFILE_DELAY_UNTIL_REBOOT);
        }
        return !others;
    }

    void finish_removal()
    {
        if (!removal_pending) return;
        removal_pending = false;
        const removal_plan& plan = pending_removal;
        /*
            The copy of the uninstaller and the removal it finishes, in a folder of its own of
            %TEMP% that only SYSTEM and the administrators change: the copy, started from
            there, loads nothing that another account placed beside it.
        */
        std::wstring temp(MAX_PATH + 1, L'\0');
        const DWORD n = GetTempPathW(static_cast<DWORD>(temp.size()), &temp[0]);
        temp.resize(n > 0 && n < temp.size() ? n : 0);
        const std::string folder = temp.empty() ? std::string() : join_path(narrow(temp), "albireo-uninstall-"
            + random_hex(8));
        const std::string copy = join_path(folder, "albireo-setup.exe");
        json doc = json::object();
        doc["program_dir"] = plan.program_dir;
        doc["uninstaller"] = plan.uninstaller;
        doc["all"] = plan.all;
        json keep = json::array();
        for (const auto& k : plan.keep) keep.push_back(k);
        doc["keep"] = keep;
        doc["parent"] = static_cast<long long>(GetCurrentProcessId());
        std::string error;
        bool started = false;
        if (!folder.empty() && !dir_exists(folder) && secure_folder(folder, error)
            && CopyFileW(widen(executable_path()).c_str(), widen(copy).c_str(), TRUE)
            && write_file_atomic(join_path(folder, "removal.json"), doc.dump()))
        {
            const std::wstring system = system_folder();
            std::wstring cmd = L"\"" + widen(copy) + L"\" /finish-removal";
            STARTUPINFOW si = {};
            si.cb = sizeof(si);
            PROCESS_INFORMATION pi = {};
            const wchar_t* from = system.empty() ? nullptr : system.c_str();
            started = CreateProcessW(widen(copy).c_str(), &cmd[0], nullptr, nullptr, FALSE,
                    DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB, nullptr, from, &si, &pi)
                || CreateProcessW(widen(copy).c_str(), &cmd[0], nullptr, nullptr, FALSE,
                    DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP, nullptr, from, &si, &pi);
            if (started)
            {
                CloseHandle(pi.hThread);
                CloseHandle(pi.hProcess);
            }
        }
        if (started)
        {
            log("the removal of " + plan.program_dir + " ends after the uninstaller, from " + folder);
            return;
        }
        // The last resort: the files in use, the uninstaller and the folder go at the restart of Windows.
        log("the removal of " + plan.program_dir + " ends at the next restart of Windows" + (error.empty() ? ""
            : ": " + error));
        if (!folder.empty() && dir_exists(folder)) remove_folder(folder);
        std::vector<std::wstring> kept;
        for (const auto& k : plan.keep) kept.push_back(widen(k));
        clear_folder(plan.program_dir, plan.all, true, kept, widen(plan.uninstaller), true);
        MoveFileExW(widen(plan.uninstaller).c_str(), nullptr, MOVEFILE_DELAY_UNTIL_REBOOT);
        MoveFileExW(widen(plan.program_dir).c_str(), nullptr, MOVEFILE_DELAY_UNTIL_REBOOT);
    }

    int complete_removal()
    {
        // The plan lies beside this copy, in a folder that only SYSTEM and the administrators change.
        const std::string folder = executable_dir();
        const std::string plan_path = join_path(folder, "removal.json");
        std::string text;
        if (!owned_by_system(folder) || !read_file(plan_path, text, 1u << 20)) return 1;
        const json plan = json::parse_or_null(text);
        const std::string program_dir = plan["program_dir"].as_string();
        const std::string uninstaller = plan["uninstaller"].as_string();
        const std::wstring dir = full_folder(program_dir);
        if (program_dir.empty() || !same_or_inside(full_folder(uninstaller), dir) || same_text(full_folder(uninstaller),
                dir))
            return 1;
        {
            // The lines go to the log of the data folder when it is still there.
            std::lock_guard<std::mutex> lock(log_m);
            log_ready = dir_exists(join_path(data_dir(), "logs"));
        }
        const DWORD parent = static_cast<DWORD>(plan["parent"].as_int(0));
        HANDLE p = parent ? OpenProcess(SYNCHRONIZE, FALSE, parent) : nullptr;
        if (p)
        {
            WaitForSingleObject(p, 120000);
            CloseHandle(p);
        }
        std::vector<std::wstring> kept;
        for (const auto& k : plan["keep"].elements()) kept.push_back(full_folder(k.as_string()));
        const bool all = plan["all"].as_bool(false) && removable_folder(program_dir);
        // Once a second for half a minute, while a file stays in use; then the restart of Windows.
        bool removed = false;
        for (int attempt = 0; attempt < 30 && !removed; ++attempt)
        {
            if (attempt > 0) std::this_thread::sleep_for(std::chrono::seconds(1));
            const bool last = attempt == 29;
            if (file_exists(uninstaller))
            {
                if (last) delete_file(uninstaller);
                else DeleteFileW(widen(uninstaller).c_str());
            }
            clear_folder(program_dir, all, true, kept, std::wstring(), last);
            removed = RemoveDirectoryW(dir.c_str()) != 0 || !dir_exists(program_dir);
            // Only what stays for good is left: the folders kept, or the files of a folder of the system.
            if (!removed && !holds(program_dir, all, kept, false)) break;
        }
        if (removed) log("the folder " + program_dir + " is removed");
        else if (holds(program_dir, all, kept, true))
            log("the folder " + program_dir + " stays with the folders kept, or with other files");
        else
        {
            log("the folder " + program_dir + " goes at the next restart of Windows");
            MoveFileExW(dir.c_str(), nullptr, MOVEFILE_DELAY_UNTIL_REBOOT);
        }
        // This copy and its folder go once it ends.
        remove_file(plan_path);
        delete_after_exit(executable_path(), folder);
        return 0;
    }

    void write_result(const std::string& operation, const std::string& previous, bool ok, bool rolled_back,
        const std::string& error)
    {
        const std::string logs = join_path(data_dir(), "logs");
        if (!dir_exists(logs)) return;
        json r = json::object();
        r["time"] = static_cast<long long>(now_unix());
        r["operation"] = operation;
        r["version"] = ALBIREO_VERSION;
        r["previous"] = previous;
        r["ok"] = ok;
        if (!ok)
        {
            r["rolled_back"] = rolled_back;
            r["error"] = error;
        }
        write_file_atomic(join_path(logs, "setup-result.json"), r.dump_formatted(2) + "\n");
    }

    void log(const std::string& line)
    {
        std::lock_guard<std::mutex> lock(log_m);
        append_log(iso_time(now_unix()) + " " + line + "\n");
    }

    void flush_log()
    {
        std::lock_guard<std::mutex> lock(log_m);
        if (log_ready || log_waiting.empty()) return;
        wchar_t temp[MAX_PATH + 1];
        const DWORD n = GetTempPathW(MAX_PATH + 1, temp);
        if (n == 0 || n > MAX_PATH) return;
        std::ofstream out(widen(join_path(narrow(std::wstring(temp, n)), "albireo-setup.log")).c_str(),
            std::ios::app | std::ios::binary);
        out << log_waiting;
        log_waiting.clear();
    }

    void detach_log()
    {
        std::lock_guard<std::mutex> lock(log_m);
        if (!log_ready) return;
        std::string text;
        read_file(join_path(join_path(data_dir(), "logs"), "setup.log"), text, 16u << 20);
        log_waiting = text + log_waiting;
        log_ready = false;
    }

}
}
