// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "confine.h"

#include <aclapi.h>
#include <fwpmu.h>
#include <sddl.h>
#include <userenv.h>
#include <wtsapi32.h>
#include <cstddef>
#include <cstring>
#include <vector>
#include "../../albireo/common/platform.h"
#include "../core/keys.h"

#ifndef PROCESS_POWER_THROTTLING_CURRENT_VERSION
#define PROCESS_POWER_THROTTLING_CURRENT_VERSION 1
#define PROCESS_POWER_THROTTLING_EXECUTION_SPEED 0x1
typedef struct _PROCESS_POWER_THROTTLING_STATE
{
    ULONG Version;
    ULONG ControlMask;
    ULONG StateMask;
} PROCESS_POWER_THROTTLING_STATE;
#endif

namespace albireo
{
namespace training
{
namespace win
{
    namespace
    {
        // The identifiers of the filtering platform that the headers of MinGW leave out, with the
        // values of fwpmu.h in the Windows SDK. A wrong value makes FwpmFilterAdd0() fail, and the
        // service then starts no confined process.
        const GUID layer_connect_v4 = {0xc38d57d1, 0x05a7, 0x4c33, {0x90, 0x4f, 0x7f, 0xbc, 0xee, 0xe6, 0x0e, 0x82}};
        const GUID layer_connect_v6 = {0x4a72393b, 0x319f, 0x44bc, {0x84, 0xc3, 0xba, 0x54, 0xdc, 0xb3, 0xb6, 0xb4}};
        const GUID layer_accept_v4 = {0xe1cd9fe7, 0xf4b5, 0x4273, {0x96, 0xc0, 0x59, 0x2e, 0x48, 0x7b, 0x86, 0x50}};
        const GUID layer_accept_v6 = {0xa3b42c97, 0x9f04, 0x4672, {0xb8, 0x7e, 0xce, 0xe9, 0xc4, 0x83, 0x25, 0x7f}};
        const GUID condition_app_id = {0xd78e1e87, 0x8644, 0x4ea5, {0x94, 0x37, 0xd8, 0x09, 0xec, 0xef, 0xc9, 0x71}};
        const UINT32 filter_flag_persistent = 0x00000001;
        // The action of the filter becomes final: no permit of another sublayer overrides it.
        const UINT32 filter_flag_clear_action_right = 0x00000008;
        const UINT32 sublayer_flag_persistent = 0x00000001;

        std::string last_error(const char* what)
        {
            return std::string(what) + " (error " + std::to_string(GetLastError()) + ")";
        }

        // A GUID derived from text, stable from one start to the next.
        GUID guid_of(const std::string& text)
        {
            const std::string h = sha256("albireo-training " + text);
            GUID g;
            std::memcpy(&g, h.data(), sizeof(g));
            g.Data3 = static_cast<unsigned short>((g.Data3 & 0x0fff) | 0x5000);
            g.Data4[0] = static_cast<unsigned char>((g.Data4[0] & 0x3f) | 0x80);
            return g;
        }

        std::string lower(const std::wstring& w)
        {
            std::wstring c = w;
            if (!c.empty()) CharLowerBuffW(&c[0], static_cast<DWORD>(c.size()));
            return narrow(c);
        }

        bool low_integrity(HANDLE token, std::string& error)
        {
            SID_IDENTIFIER_AUTHORITY authority = SECURITY_MANDATORY_LABEL_AUTHORITY;
            PSID sid = nullptr;
            if (!AllocateAndInitializeSid(&authority, 1, SECURITY_MANDATORY_LOW_RID, 0, 0, 0, 0, 0, 0, 0, &sid))
            {
                error = last_error("the low integrity SID");
                return false;
            }
            TOKEN_MANDATORY_LABEL label = {};
            label.Label.Attributes = SE_GROUP_INTEGRITY;
            label.Label.Sid = sid;
            const BOOL ok = SetTokenInformation(token, TokenIntegrityLevel, &label,
                static_cast<DWORD>(sizeof(label) + GetLengthSid(sid)));
            if (!ok) error = last_error("the low integrity of a token");
            FreeSid(sid);
            return ok != 0;
        }

        // The groups of a token, in a buffer that holds them.
        std::vector<char> token_groups(HANDLE token)
        {
            DWORD size = 0;
            GetTokenInformation(token, TokenGroups, nullptr, 0, &size);
            std::vector<char> buffer(size ? size : 1);
            if (!size || !GetTokenInformation(token, TokenGroups, buffer.data(), size, &size))
                buffer.clear();
            return buffer;
        }

        /*
            A copy of base without privilege and with a low integrity. write_restricted makes every
            write pass a second check against the restricting SIDs alone: the logon SID of the
            session, which the window station and the desktop of the session grant, and RESTRICTED,
            which a few objects of the system grant. A file of the account grants neither, and a
            low integrity writes nothing of a medium one either. The administrators, when the token
            holds them enabled (without UAC), become a group that only denies.
        */
        HANDLE restricted(HANDLE base, bool write_restricted, std::string& error)
        {
            std::vector<SID_AND_ATTRIBUTES> restricting, disabled;
            std::vector<char> groups;
            PSID restricted_sid = nullptr, admins = nullptr;
            SID_IDENTIFIER_AUTHORITY nt = SECURITY_NT_AUTHORITY;
            if (write_restricted)
            {
                groups = token_groups(base);
                const TOKEN_GROUPS* g = groups.empty() ? nullptr : reinterpret_cast<const TOKEN_GROUPS*>(groups.data());
                for (DWORD i = 0; g && i < g->GroupCount; ++i)
                    if ((g->Groups[i].Attributes & SE_GROUP_LOGON_ID) == SE_GROUP_LOGON_ID)
                    {
                        SID_AND_ATTRIBUTES a = {};
                        a.Sid = g->Groups[i].Sid;
                        restricting.push_back(a);
                    }
                if (restricting.empty())
                {
                    error = "the token of the session holds no logon SID";
                    return nullptr;
                }
                if (!AllocateAndInitializeSid(&nt, 1, SECURITY_RESTRICTED_CODE_RID, 0, 0, 0, 0, 0, 0, 0,
                        &restricted_sid))
                {
                    error = last_error("the RESTRICTED SID");
                    return nullptr;
                }
                SID_AND_ATTRIBUTES r = {};
                r.Sid = restricted_sid;
                restricting.push_back(r);
            }
            if (AllocateAndInitializeSid(&nt, 2, SECURITY_BUILTIN_DOMAIN_RID, DOMAIN_ALIAS_RID_ADMINS, 0, 0, 0, 0, 0, 0,
                    &admins))
            {
                SID_AND_ATTRIBUTES a = {};
                a.Sid = admins;
                disabled.push_back(a);
            }
            HANDLE out = nullptr;
            const DWORD flags = DISABLE_MAX_PRIVILEGE | (write_restricted ? WRITE_RESTRICTED : 0);
            const BOOL ok = CreateRestrictedToken(base, flags, static_cast<DWORD>(disabled.size()),
                disabled.empty() ? nullptr : disabled.data(), 0, nullptr, static_cast<DWORD>(restricting.size()),
                restricting.empty() ? nullptr : restricting.data(), &out);
            if (restricted_sid) FreeSid(restricted_sid);
            if (admins) FreeSid(admins);
            if (!ok)
            {
                error = last_error("a restricted token");
                return nullptr;
            }
            if (!low_integrity(out, error))
            {
                CloseHandle(out);
                return nullptr;
            }
            return out;
        }

        const GUID& sublayer_key()
        {
            static const GUID key = guid_of("sublayer");
            return key;
        }
    }

    job::job() : h_(CreateJobObjectW(nullptr, nullptr)) {}

    job::~job()
    {
        if (h_) CloseHandle(h_);
    }

    bool job::limit(uint64_t memory_bytes, unsigned processes, std::string& error)
    {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION info = {};
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE |
            JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION | JOB_OBJECT_LIMIT_ACTIVE_PROCESS;
        info.BasicLimitInformation.ActiveProcessLimit = processes;
        if (memory_bytes)
        {
            info.BasicLimitInformation.LimitFlags |= JOB_OBJECT_LIMIT_PROCESS_MEMORY;
            info.ProcessMemoryLimit = static_cast<SIZE_T>(memory_bytes);
        }
        if (!h_ || !SetInformationJobObject(h_, JobObjectExtendedLimitInformation, &info, sizeof(info)))
        {
            error = last_error("the limits of a job");
            return false;
        }
        JOBOBJECT_BASIC_UI_RESTRICTIONS ui = {};
        ui.UIRestrictionsClass = JOB_OBJECT_UILIMIT_DESKTOP | JOB_OBJECT_UILIMIT_DISPLAYSETTINGS |
            JOB_OBJECT_UILIMIT_EXITWINDOWS | JOB_OBJECT_UILIMIT_GLOBALATOMS | JOB_OBJECT_UILIMIT_HANDLES |
            JOB_OBJECT_UILIMIT_READCLIPBOARD | JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS | JOB_OBJECT_UILIMIT_WRITECLIPBOARD;
        if (!SetInformationJobObject(h_, JobObjectBasicUIRestrictions, &ui, sizeof(ui)))
        {
            error = last_error("the interface restrictions of a job");
            return false;
        }
        return true;
    }

    bool job::set_cpu_cap(int percent, std::string& error)
    {
        if (percent < 1) percent = 1;
        if (percent > 100) percent = 100;
        JOBOBJECT_CPU_RATE_CONTROL_INFORMATION rate = {};
        rate.ControlFlags = JOB_OBJECT_CPU_RATE_CONTROL_ENABLE | JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP;
        rate.CpuRate = static_cast<DWORD>(percent * 100);
        if (!h_ || !SetInformationJobObject(h_, JobObjectCpuRateControlInformation, &rate, sizeof(rate)))
        {
            error = last_error("the cap of the processor of a job");
            return false;
        }
        return true;
    }

    uint64_t job::cpu_time() const
    {
        JOBOBJECT_BASIC_ACCOUNTING_INFORMATION a = {};
        if (!h_ || !QueryInformationJobObject(h_, JobObjectBasicAccountingInformation, &a, sizeof(a), nullptr))
            return 0;
        return static_cast<uint64_t>(a.TotalUserTime.QuadPart) + static_cast<uint64_t>(a.TotalKernelTime.QuadPart);
    }

    bool job::running() const
    {
        JOBOBJECT_BASIC_ACCOUNTING_INFORMATION a = {};
        if (!h_ || !QueryInformationJobObject(h_, JobObjectBasicAccountingInformation, &a, sizeof(a), nullptr))
            return false;
        return a.ActiveProcesses > 0;
    }

    bool job::idle() const
    {
        JOBOBJECT_BASIC_ACCOUNTING_INFORMATION a = {};
        return h_ && QueryInformationJobObject(h_, JobObjectBasicAccountingInformation, &a, sizeof(a), nullptr) &&
            a.ActiveProcesses == 0;
    }

    std::vector<unsigned long> job::process_ids() const
    {
        std::vector<unsigned long> ids;
        std::vector<unsigned char> buffer(sizeof(JOBOBJECT_BASIC_PROCESS_ID_LIST) + 64 * sizeof(ULONG_PTR));
        const auto list = reinterpret_cast<JOBOBJECT_BASIC_PROCESS_ID_LIST*>(buffer.data());
        if (!h_ || !QueryInformationJobObject(h_, JobObjectBasicProcessIdList, list,
                static_cast<DWORD>(buffer.size()), nullptr))
            return ids;
        const auto first = reinterpret_cast<const ULONG_PTR*>(buffer.data() +
            offsetof(JOBOBJECT_BASIC_PROCESS_ID_LIST, ProcessIdList));
        for (DWORD i = 0; i < list->NumberOfProcessIdsInList && i < 64; ++i)
            ids.push_back(static_cast<unsigned long>(first[i]));
        return ids;
    }

    bool job::assign(HANDLE process, std::string& error)
    {
        if (!h_ || !AssignProcessToJobObject(h_, process))
        {
            error = last_error("the assignment to a job");
            return false;
        }
        return true;
    }

    void job::terminate(UINT code)
    {
        if (h_) TerminateJobObject(h_, code);
    }

    HANDLE collector_token(DWORD session_id, std::string& error)
    {
        HANDLE user = nullptr;
        if (!WTSQueryUserToken(session_id, &user))
        {
            error = last_error("the token of the session");
            return nullptr;
        }
        HANDLE primary = nullptr;
        const BOOL dup = DuplicateTokenEx(user, TOKEN_ALL_ACCESS, nullptr, SecurityImpersonation, TokenPrimary,
            &primary);
        CloseHandle(user);
        if (!dup)
        {
            error = last_error("a primary copy of the token of the session");
            return nullptr;
        }
        HANDLE out = restricted(primary, true, error);
        CloseHandle(primary);
        return out;
    }

    HANDLE worker_token(std::string& error)
    {
        HANDLE service = nullptr;
        if (!LogonUserW(L"LocalService", L"NT AUTHORITY", nullptr, LOGON32_LOGON_SERVICE, LOGON32_PROVIDER_DEFAULT,
                &service))
        {
            error = last_error("the token of LocalService");
            return nullptr;
        }
        HANDLE out = restricted(service, false, error);
        CloseHandle(service);
        return out;
    }

    bool confined_process::alive() const
    {
        return process && WaitForSingleObject(process, 0) == WAIT_TIMEOUT;
    }

    DWORD confined_process::exit_code() const
    {
        DWORD code = STILL_ACTIVE;
        if (process && !GetExitCodeProcess(process, &code)) code = STILL_ACTIVE;
        return code;
    }

    worker_desktop::worker_desktop()
    {
        // LocalService and SYSTEM only, with a low label so that a process of low integrity opens them.
        PSECURITY_DESCRIPTOR sd = nullptr;
        if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(L"D:P(A;;GA;;;SY)(A;;GA;;;LS)S:(ML;;NW;;;LW)",
                SDDL_REVISION_1, &sd, nullptr))
            return;
        SECURITY_ATTRIBUTES sa = {};
        sa.nLength = sizeof(sa);
        sa.lpSecurityDescriptor = sd;
        wchar_t station_name[] = L"AlbireoTrainingStation";
        station_ = CreateWindowStationW(station_name, 0, WINSTA_ALL_ACCESS, &sa);
        if (station_)
        {
            // A desktop is created on the window station of the calling process.
            HWINSTA previous = GetProcessWindowStation();
            if (previous && SetProcessWindowStation(station_))
            {
                wchar_t desktop_name[] = L"Worker";
                desktop_ = CreateDesktopW(desktop_name, nullptr, nullptr, 0, GENERIC_ALL, &sa);
                SetProcessWindowStation(previous);
            }
        }
        LocalFree(sd);
        if (station_ && desktop_)
            name_ = L"AlbireoTrainingStation\\Worker";
    }

    worker_desktop::~worker_desktop()
    {
        if (desktop_) CloseDesktop(desktop_);
        if (station_) CloseWindowStation(station_);
    }

    void confined_process::close()
    {
        if (to_child) CloseHandle(to_child);
        if (from_child) CloseHandle(from_child);
        if (process) CloseHandle(process);
        to_child = from_child = process = nullptr;
        pid = 0;
    }

    bool start_confined(HANDLE token, const std::wstring& program, const std::wstring& args,
        const std::wstring& desktop_name, job& j, confined_process& out, std::string& error)
    {
        if (desktop_name.empty())
        {
            error = "no desktop for a confined process";
            return false;
        }
        SECURITY_ATTRIBUTES sa = {};
        sa.nLength = sizeof(sa);
        sa.bInheritHandle = TRUE;
        HANDLE in_read = nullptr, in_write = nullptr, out_read = nullptr, out_write = nullptr;
        if (!CreatePipe(&in_read, &in_write, &sa, 1 << 16) || !CreatePipe(&out_read, &out_write, &sa, 1 << 16))
        {
            error = last_error("the pipes of a process");
            if (in_read) { CloseHandle(in_read); CloseHandle(in_write); }
            return false;
        }
        SetHandleInformation(in_write, HANDLE_FLAG_INHERIT, 0);
        SetHandleInformation(out_read, HANDLE_FLAG_INHERIT, 0);

        SIZE_T size = 0;
        InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
        std::vector<char> buffer(size);
        LPPROC_THREAD_ATTRIBUTE_LIST list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(buffer.data());
        HANDLE inherited[2] = {in_read, out_write};
        bool ok = InitializeProcThreadAttributeList(list, 1, 0, &size) &&
                  UpdateProcThreadAttribute(list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherited, sizeof(inherited),
                      nullptr, nullptr);
        STARTUPINFOEXW si = {};
        si.StartupInfo.cb = sizeof(si);
        si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        si.StartupInfo.hStdInput = in_read;
        si.StartupInfo.hStdOutput = out_write;
        si.StartupInfo.hStdError = nullptr;
        std::wstring desktop = desktop_name;
        si.StartupInfo.lpDesktop = &desktop[0];
        si.lpAttributeList = list;
        void* environment = nullptr;
        CreateEnvironmentBlock(&environment, token, FALSE);
        std::wstring command = L"\"" + program + L"\" " + args;
        const std::wstring folder = widen(parent_path(narrow(program)));
        PROCESS_INFORMATION pi = {};
        if (ok)
            ok = CreateProcessAsUserW(token, program.c_str(), &command[0], nullptr, nullptr, TRUE,
                CREATE_SUSPENDED | DETACHED_PROCESS | EXTENDED_STARTUPINFO_PRESENT | BELOW_NORMAL_PRIORITY_CLASS |
                    CREATE_UNICODE_ENVIRONMENT, environment, folder.c_str(), &si.StartupInfo, &pi) != 0;
        if (!ok) error = last_error("the start of a confined process");
        if (environment) DestroyEnvironmentBlock(environment);
        DeleteProcThreadAttributeList(list);
        CloseHandle(in_read);
        CloseHandle(out_write);
        if (!ok)
        {
            CloseHandle(in_write);
            CloseHandle(out_read);
            return false;
        }
        if (!j.assign(pi.hProcess, error))
        {
            TerminateProcess(pi.hProcess, 1);
            CloseHandle(pi.hThread);
            CloseHandle(pi.hProcess);
            CloseHandle(in_write);
            CloseHandle(out_read);
            return false;
        }
        PROCESS_POWER_THROTTLING_STATE eco = {};
        eco.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
        eco.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
        eco.StateMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
        typedef BOOL(WINAPI * set_information_fn)(HANDLE, int, LPVOID, DWORD);
        const auto set_information = reinterpret_cast<set_information_fn>(reinterpret_cast<void*>(
            GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "SetProcessInformation")));
        if (set_information)
            set_information(pi.hProcess, 4 /* ProcessPowerThrottling */, &eco, sizeof(eco));
        ResumeThread(pi.hThread);
        CloseHandle(pi.hThread);
        out.process = pi.hProcess;
        out.pid = pi.dwProcessId;
        out.to_child = in_write;
        out.from_child = out_read;
        return true;
    }

    namespace
    {
        const GUID* filter_layers(size_t& n)
        {
            static const GUID layers[4] = {layer_connect_v4, layer_connect_v6, layer_accept_v4, layer_accept_v6};
            n = 4;
            return layers;
        }

        struct engine_session
        {
            HANDLE h = nullptr;
            ~engine_session() { if (h) FwpmEngineClose0(h); }
        };
    }

    bool block_network(const std::wstring& program, std::string& error)
    {
        engine_session engine;
        FWPM_SESSION0 session = {};
        DWORD rc = FwpmEngineOpen0(nullptr, RPC_C_AUTHN_WINNT, nullptr, &session, &engine.h);
        if (rc != ERROR_SUCCESS)
        {
            error = "the filtering engine cannot be opened (error " + std::to_string(rc) + ")";
            return false;
        }
        FWP_BYTE_BLOB* app = nullptr;
        rc = FwpmGetAppIdFromFileName0(program.c_str(), &app);
        if (rc != ERROR_SUCCESS)
        {
            error = "the identity of " + narrow(program) + " for the filtering engine (error " + std::to_string(rc) +
                    ")";
            return false;
        }
        bool ok = FwpmTransactionBegin0(engine.h, 0) == ERROR_SUCCESS;
        if (ok)
        {
            FWPM_SUBLAYER0 sub = {};
            sub.subLayerKey = sublayer_key();
            wchar_t sub_name[] = L"Albireo-Training";
            sub.displayData.name = sub_name;
            sub.flags = sublayer_flag_persistent;
            sub.weight = 0xFFFF;
            rc = FwpmSubLayerAdd0(engine.h, &sub, nullptr);
            ok = rc == ERROR_SUCCESS || rc == static_cast<DWORD>(FWP_E_ALREADY_EXISTS);
        }
        size_t layers = 0;
        const GUID* layer = filter_layers(layers);
        const std::string id = lower(program);
        for (size_t i = 0; ok && i < layers; ++i)
        {
            FWPM_FILTER_CONDITION0 condition = {};
            condition.fieldKey = condition_app_id;
            condition.matchType = FWP_MATCH_EQUAL;
            condition.conditionValue.type = FWP_BYTE_BLOB_TYPE;
            condition.conditionValue.byteBlob = app;
            FWPM_FILTER0 filter = {};
            filter.filterKey = guid_of("filter " + std::to_string(i) + " " + id);
            wchar_t name[] = L"Albireo-Training: no network for the processes that read documents";
            filter.displayData.name = name;
            filter.flags = filter_flag_persistent | filter_flag_clear_action_right;
            filter.layerKey = layer[i];
            filter.subLayerKey = sublayer_key();
            filter.weight.type = FWP_UINT8;
            filter.weight.uint8 = 15;
            filter.action.type = FWP_ACTION_BLOCK;
            filter.numFilterConditions = 1;
            filter.filterCondition = &condition;
            rc = FwpmFilterAdd0(engine.h, &filter, nullptr, nullptr);
            ok = rc == ERROR_SUCCESS || rc == static_cast<DWORD>(FWP_E_ALREADY_EXISTS);
        }
        if (ok)
            ok = FwpmTransactionCommit0(engine.h) == ERROR_SUCCESS;
        else
            FwpmTransactionAbort0(engine.h);
        FwpmFreeMemory0(reinterpret_cast<void**>(&app));
        if (!ok)
            error = "the filters of " + narrow(program) + " cannot be added (error " + std::to_string(rc) + ")";
        return ok;
    }

    bool unblock_network(const std::wstring& program, std::string& error)
    {
        engine_session engine;
        FWPM_SESSION0 session = {};
        const DWORD rc = FwpmEngineOpen0(nullptr, RPC_C_AUTHN_WINNT, nullptr, &session, &engine.h);
        if (rc != ERROR_SUCCESS)
        {
            error = "the filtering engine cannot be opened (error " + std::to_string(rc) + ")";
            return false;
        }
        size_t layers = 0;
        filter_layers(layers);
        const std::string id = lower(program);
        for (size_t i = 0; i < layers; ++i)
        {
            const GUID key = guid_of("filter " + std::to_string(i) + " " + id);
            FwpmFilterDeleteByKey0(engine.h, &key);
        }
        return true;
    }

    bool remove_sublayer(std::string& error)
    {
        engine_session engine;
        FWPM_SESSION0 session = {};
        DWORD rc = FwpmEngineOpen0(nullptr, RPC_C_AUTHN_WINNT, nullptr, &session, &engine.h);
        if (rc != ERROR_SUCCESS)
        {
            error = "the filtering engine cannot be opened (error " + std::to_string(rc) + ")";
            return false;
        }
        rc = FwpmSubLayerDeleteByKey0(engine.h, &sublayer_key());
        if (rc != ERROR_SUCCESS && rc != static_cast<DWORD>(FWP_E_SUBLAYER_NOT_FOUND))
        {
            error = "the sublayer of the component holds filters still (error " + std::to_string(rc) + ")";
            return false;
        }
        return true;
    }

    bool prepare_workspace_acl(const std::wstring& folder, std::string& error)
    {
        // SYSTEM and the administrators: everything; LocalService: modify; label: low, no write up.
        PSECURITY_DESCRIPTOR sd = nullptr;
        if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(
                L"D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;0x1301bf;;;LS)S:(ML;OICI;NW;;;LW)", SDDL_REVISION_1, &sd,
                nullptr))
        {
            error = last_error("the security of the workspace");
            return false;
        }
        BOOL present = FALSE, defaulted = FALSE;
        PACL dacl = nullptr, sacl = nullptr;
        GetSecurityDescriptorDacl(sd, &present, &dacl, &defaulted);
        GetSecurityDescriptorSacl(sd, &present, &sacl, &defaulted);
        std::wstring path = folder;
        const DWORD rc = SetNamedSecurityInfoW(&path[0], SE_FILE_OBJECT,
            DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION | LABEL_SECURITY_INFORMATION, nullptr,
            nullptr, dacl, sacl);
        LocalFree(sd);
        if (rc != ERROR_SUCCESS)
        {
            error = "the security of the workspace cannot be set (error " + std::to_string(rc) + ")";
            return false;
        }
        return true;
    }
}
}
}
