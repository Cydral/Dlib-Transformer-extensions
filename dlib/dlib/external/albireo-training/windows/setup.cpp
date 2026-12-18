// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    albireo-training-setup: the installer of the component (section 11 of the specification).
        albireo-training-setup                      the wizard, in the language of Windows: what the
                                                    component does, the license, the folders, the
                                                    options, then the installation; over an
                                                    installation in place, its update
        albireo-training-setup /silent [/dir <folder>] [/workspace <folder>]
                                                    installs, or updates an installation in place,
                                                    without a window: the chain of the website and
                                                    the service of the component use this; the folder
                                                    of the programs and the one that holds the
                                                    workspace are those of the installation in place
                                                    when it is one, and the folders of Windows when
                                                    neither is named
        albireo-training-setup /update /silent      the same, as the service starts it for an update
                                                    it staged; every installation puts back what it
                                                    found when the service does not answer in two
                                                    minutes, the previous version or nothing
        albireo-training-setup /uninstall [/silent] purges, then removes the component: the service ends
                                                    the roles, gives their ends a minute to reach
                                                    the relay and purges the data of the component
                                                    before it answers
        albireo-training-setup /lang <code>         the language of the wizard: en, fr, de, it or es,
                                                    in place of the language of Windows
        albireo-training-setup /student <file>      with /silent or the wizard: the installation of a
                                                    student its master prepared (0.14.0), the file the
                                                    window of the master writes, signed by the identity
                                                    of the infrastructure; checked before anything
                                                    changes, it goes in the data folder, where the
                                                    service takes it at its start (the master pinned,
                                                    its relay and the configuration of its students),
                                                    and the computation is turned on
        albireo-training-setup /service start|stop|restart
                                                    controls the service, outside an installation
                                                    under way, for the icon that asks for it with
                                                    the consent of an administrator; the copy without
                                                    payload of the folder of the programs runs it too
        albireo-training-setup /from-temp /parent <pid>
                                                    the uninstaller copied under the temporary files, in a
                                                    folder drawn and given to SYSTEM and the administrators
                                                    alone, which removes the programs of the installation,
                                                    the copy left there among them: the uninstaller of the
                                                    installation starts it and ends, and the copy waits for
                                                    that process before it takes the files away. The copy
                                                    that carries no payload uninstalls and does nothing
                                                    else, whether it is started with /uninstall or without
                                                    options from the list of the installed programs
    The programs travel in the installer as a ZIP resource (PAYLOAD), with the loader of WebView2, the page of
    the window in web\ and the licenses in licenses\ (windows/payload.cmake), which the installer weighs before
    anything changes. Each file is written beside the one it replaces, then the two swap names; the
    service AlbireoTraining (LocalSystem, automatic delayed start) is registered or updated, the icon is
    registered in the Run key of the machine and started at once in the session of the user, with its window
    open where the installation is not silent, and training-files.json lists what was installed, which the
    uninstallation removes and nothing else. An installation or an uninstallation holds the mutex
    Global\AlbireoTraining-setup for its whole run (windows/setup_lock.h): it waits half an hour at most for
    the one under way, and the service installs no update meanwhile. An installation writes where it stands in
    setup-progress.json of the data folder until its end, which the icons of the users show while the service
    is away, and starts the service with --after-setup, a start that installs no update either. A copy of the
    installer without its payload stays in the folder of the programs: it is the uninstaller that the list of
    the installed programs of Windows names. Albireo and Pseudalis are never touched. The folders of the
    programs and of the data are made folders that only SYSTEM and the administrators change (secure_folder())
    before anything is written in them, a folder that another account made being refused, or set aside for the
    data folder, and never taken over (claim_folder()); the libraries the installer loads come from System32
    only, wherever it was started from. Return codes: 0 done, which covers an installation that found a newer
    version in place and did nothing, 1 failure, which covers another installation still under way after half
    an hour, 3 update reverted, 5 elevation missing. A shell does not wait for a program of the windowed
    subsystem: a caller that reads these codes waits for the process itself (Start-Process -Wait, start /wait,
    CreateProcess and WaitForSingleObject). An uninstallation started from the folder of the programs answers
    0 as soon as it has handed the work to its copy, whose own code no caller sees.
    The wizard draws itself on the layer of interface that Albireo and Pseudalis share, which scales its
    sizes to the resolution of the monitor and takes the fonts of the system; windows/ui_language.cpp
    gives that layer the language chosen here. A silent installation opens no window at all, and writes
    its lines to the console of the shell that started it when there is one.
*/
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <aclapi.h>
#include <sddl.h>
#include <shellapi.h>
#include <shlobj.h>
#include <shldisp.h>
#include <exdisp.h>
#include <tlhelp32.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <functional>
#include <map>
#include <set>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <dlib/zip/zip_archive.h>
#include "../../albireo/common/json.h"
#include "../../albireo/common/platform.h"
#include "../../albireo/host/crypto.h"
#include "../../albireo/windows/pe_version.h"
#include "../../albireo/windows/ui.h"
#include "../common/payload.h"
#include "../common/version.h"
#include "../core/channel.h"
#include "../core/identity.h"
#include "../core/journal.h"
#include "../core/keys.h"
#include "admin_only.h"
#include "admin_token.h"
#include "confine.h"
#include "desktop_shell.h"
#include "resource.h"
#include "service_ask.h"
#include "service_pipe.h"
#include "setup_lock.h"

using namespace albireo;
using namespace albireo::training;

// The language the shared layer of interface writes its sizes and its numbers in; windows/ui_language.cpp
// holds it for both programs of the component.
namespace albireo
{
    void set_ui_language(const std::string& code);
}

namespace
{
    const wchar_t* const service_name = L"AlbireoTraining";
    bool silent = false;
    /*
        The file of the installation of a student that /student names (0.14.0), checked by its signature before the
        installation starts: written in the data folder, the service takes it at its start and removes it.
    */
    std::string student_setup_text;
    /*
        The file of this program, opened at the start of wWinMain() without sharing its writing (0.12.0): the
        uninstaller is copied through this handle, so that a file another program puts under the name of the
        installer while it runs never reaches the folder of the programs, where administrators run it later. The
        renames an update makes of a running copy stay possible. A handle that opens another file than the image
        this process runs, swapped before the handle was opened, or that Windows cannot compare with it, is closed,
        and the installer then installs nothing.
    */
    HANDLE own_file = INVALID_HANDLE_VALUE;
    // Whether COM holds the security of wWinMain(), which the installer needs before it asks the desktop anything.
    bool com_hardened = false;
    // With the wizard, what the installation says waits for its last page; without it, every line goes to
    // the console that the shell gave the installer, and an error to a message box.
    bool wizard_shown = false;
    std::mutex report_mutex;
    // Each line with its kind: 0 a step of the installation, 1 an error, 2 a note the user must read.
    std::vector<std::pair<std::string, int>> messages;

    void say(const std::string& text, bool error = false)
    {
        std::fprintf(error ? stderr : stdout, "%s\n", text.c_str());
        std::fflush(error ? stderr : stdout);
        {
            std::lock_guard<std::mutex> lock(report_mutex);
            messages.push_back(std::make_pair(text, error ? 1 : 0));
        }
        if (!wizard_shown && !silent && error)
            MessageBoxW(nullptr, widen(text).c_str(), L"Albireo-Training", MB_ICONERROR);
    }

    // A line the user must read, where say() would leave it in a console that the shell closes with the
    // installer: what to do when the window of the component did not open.
    void tell(const std::string& text)
    {
        std::fprintf(stdout, "%s\n", text.c_str());
        std::fflush(stdout);
        {
            std::lock_guard<std::mutex> lock(report_mutex);
            messages.push_back(std::make_pair(text, 2));
        }
        if (!wizard_shown && !silent)
            MessageBoxW(nullptr, widen(text).c_str(), L"Albireo-Training", MB_ICONINFORMATION);
    }

    /*
        Where the work stands, which the page of the wizard shows: thousandths of the whole and the step
        under way, or, with detail, the file being written. Without a wizard nothing is reported.
    */
    std::function<void(int permille, const std::wstring& text, bool detail)> report;
    // The thousandths of an installation for the progress it writes in the data folder (update_progress).
    std::function<void(int permille)> progress_hook;

    void step(int permille, const std::wstring& text)
    {
        if (report) report(permille, text, false);
        if (progress_hook) progress_hook(permille);
    }

    void detail(int permille, const std::wstring& text)
    {
        if (report) report(permille, text, true);
        if (progress_hook) progress_hook(permille);
    }

    // What an installation puts in place beyond the programs, which the pages of the wizard ask for.
    struct options
    {
        // Where the programs go; empty for the folder of the programs of Windows.
        std::string program_dir;
        // The folder that holds the workspace; empty for the folder of the state of the component.
        std::string workspace;
        // The icon of the component started in every session, by the Run key of the machine.
        bool autostart = true;
        // Albireo-Training in the Start menu, for all the users.
        bool shortcut = true;
        // The computation turned on as soon as the service answers; left off, the component stays idle.
        bool take_part = false;
        // The window of the component open at the end of the installation.
        bool open_window = true;
    };

    bool elevated()
    {
        HANDLE token = nullptr;
        TOKEN_ELEVATION e = {};
        DWORD size = 0;
        const bool ok = OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token) &&
                        GetTokenInformation(token, TokenElevation, &e, sizeof(e), &size) && e.TokenIsElevated;
        if (token) CloseHandle(token);
        return ok;
    }

    // The build of Windows as the system tells it, which no manifest of compatibility changes; 0 when unknown.
    unsigned long windows_build()
    {
        typedef LONG(WINAPI * get_version)(OSVERSIONINFOW*);
        const HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
        const get_version f = ntdll ?
            reinterpret_cast<get_version>(reinterpret_cast<void*>(GetProcAddress(ntdll, "RtlGetVersion"))) : nullptr;
        OSVERSIONINFOW v = {};
        v.dwOSVersionInfoSize = sizeof(v);
        return f && f(&v) == 0 ? v.dwBuildNumber : 0;
    }

    std::string known_folder(REFKNOWNFOLDERID id)
    {
        PWSTR path = nullptr;
        std::string out;
        if (SUCCEEDED(SHGetKnownFolderPath(id, 0, nullptr, &path))) out = narrow(path);
        if (path) CoTaskMemFree(path);
        return out;
    }

    std::string install_dir() { return join_path(known_folder(FOLDERID_ProgramFiles), "Albireo-Training"); }
    std::string data_dir() { return join_path(known_folder(FOLDERID_ProgramData), "Albireo-Training"); }

    /*
        Where an installation stands, for the icons of the users, which show an update while the service is away, and
        for the service, which installs no update while an installer runs (setup-progress.json in the data folder,
        which the users read and SYSTEM and the administrators alone write): the operation, "update" over an
        installation in place, "install" otherwise, the version installed and the version it replaces, the step,
        "stop", "copy" with its thousandths, "configure" or "start", the process of the installer with the time it
        was created, and the time of its last change, which a step that reports its progress writes again every 15 s.
        The file is written and goes only while the data folder is changed by SYSTEM and the administrators alone,
        and it goes at the end of the installation, whatever its result.
    */
    class update_progress
    {
    public:
        explicit update_progress(const std::string& previous) : previous_(previous), started_(now_unix())
        {
            FILETIME c, e, k, u;
            if (GetProcessTimes(GetCurrentProcess(), &c, &e, &k, &u))
                created_ = static_cast<long long>(static_cast<unsigned long long>(c.dwHighDateTime) << 32 |
                    c.dwLowDateTime);
            write("stop", 0);
        }

        ~update_progress()
        {
            end();
        }

        update_progress(const update_progress&) = delete;
        update_progress& operator=(const update_progress&) = delete;

        // Ends the progress before the end of the installation, a failed one that removes the data folder it made.
        void end()
        {
            if (!ended_ && folder_admin_only(data_dir()))
                remove_file(path());
            ended_ = true;
        }

        // Follows the thousandths of install(): the stop of the service, the copy of the programs, the registration
        // of the service, then its start and the registrations that follow.
        void step(int permille)
        {
            const std::string now = permille < 100 ? "stop" : permille < 730 ? "copy" : permille < 760 ? "configure"
                : "start";
            if (now == step_ && (now != "copy" || permille - permille_ < 50) && now_unix() - written_ < 15)
                return;
            write(now, permille);
        }

    private:
        static std::string path() { return join_path(data_dir(), "setup-progress.json"); }

        void write(const std::string& step, int permille)
        {
            step_ = step;
            permille_ = permille;
            written_ = now_unix();
            if (ended_ || !folder_admin_only(data_dir()))
                return;
            json p = json::object();
            p["operation"] = previous_.empty() ? "install" : "update";
            p["version"] = ALBIREO_TRAINING_VERSION;
            p["previous"] = previous_;
            p["started"] = static_cast<long long>(started_);
            p["time"] = static_cast<long long>(written_);
            p["step"] = step;
            p["permille"] = static_cast<long long>(permille);
            p["pid"] = static_cast<long long>(GetCurrentProcessId());
            p["created"] = created_;
            write_file_atomic(path(), p.dump());
        }

        const std::string previous_;
        std::string step_;
        int permille_ = 0;
        long long started_ = 0, written_ = 0, created_ = 0;
        bool ended_ = false;
    };

    // Whether the programs travel in this copy, without reading them: with the runtimes of the devices they weigh a
    // gigabyte.
    bool has_payload()
    {
        return FindResourceW(nullptr, L"PAYLOAD", MAKEINTRESOURCEW(10)) != nullptr;
    }

    std::string payload()
    {
        HRSRC r = FindResourceW(nullptr, L"PAYLOAD", MAKEINTRESOURCEW(10));
        if (!r) return std::string();
        HGLOBAL g = LoadResource(nullptr, r);
        const void* p = g ? LockResource(g) : nullptr;
        return p ? std::string(static_cast<const char*>(p), SizeofResource(nullptr, r)) : std::string();
    }

    /*
        The archive of the programs of this copy, read once from its resource and kept, the reader taking that copy
        (D17): the runtimes of the devices weigh a gigabyte, held once in memory. The limits take a library of 2 GiB
        and 8 GiB in all, the runtime of CUDA holding libraries of several hundred megabytes. Null when the copy holds
        no programs or the archive cannot be read, error then saying why.
    */
    const dlib::zip_archive_reader* payload_reader(std::string& error)
    {
        static std::string why;
        static const std::unique_ptr<dlib::zip_archive_reader> reader = []() {
            std::unique_ptr<dlib::zip_archive_reader> r;
            std::string zip = payload();
            if (zip.empty())
            {
                why = "the installer holds no programs";
                return r;
            }
            dlib::zip_limits limits;
            limits.max_entry_size = 2048ull << 20;
            limits.max_total_size = 8192ull << 20;
            try
            {
                r.reset(new dlib::zip_archive_reader(std::move(zip), limits));
            }
            catch (const std::exception& ex)
            {
                why = std::string("the payload cannot be read: ") + ex.what();
            }
            return r;
        }();
        if (!reader)
            error = why;
        return reader.get();
    }

    // Defined with the texts of the wizard and with the rules of the folders, which come further on.
    std::wstring tr(const std::string& key);
    bool same_text(const std::wstring& a, const std::wstring& b);
    std::wstring full_folder(const std::string& dir);

    struct service_handle
    {
        SC_HANDLE h = nullptr;
        explicit service_handle(SC_HANDLE v) : h(v) {}
        ~service_handle() { if (h) CloseServiceHandle(h); }
    };

    // The service, when it exists, opened with rights; its handle stays empty otherwise.
    struct opened_service
    {
        service_handle scm, s;
        explicit opened_service(DWORD rights, DWORD manager_rights = SC_MANAGER_CONNECT)
            : scm(OpenSCManagerW(nullptr, nullptr, manager_rights)),
              s(scm.h ? OpenServiceW(scm.h, service_name, rights) : nullptr)
        {
        }
    };

    /*
        The restarts after a failure: twice, a minute then five minutes later, then the service stays stopped;
        the count goes back to zero after a day. A stop with an error counts as a failure, as the end of the
        process does. The handle needs SERVICE_START besides SERVICE_CHANGE_CONFIG.
    */
    void set_failure_actions(SC_HANDLE s, bool restart)
    {
        SC_ACTION actions[3] = {{SC_ACTION_RESTART, 60000}, {SC_ACTION_RESTART, 300000}, {SC_ACTION_NONE, 0}};
        SERVICE_FAILURE_ACTIONSW failure = {};
        failure.dwResetPeriod = 86400;
        // No action, with the array given, removes the actions.
        failure.cActions = restart ? 3 : 0;
        failure.lpsaActions = actions;
        ChangeServiceConfig2W(s, SERVICE_CONFIG_FAILURE_ACTIONS, &failure);
        SERVICE_FAILURE_ACTIONS_FLAG flag = {restart ? TRUE : FALSE};
        ChangeServiceConfig2W(s, SERVICE_CONFIG_FAILURE_ACTIONS_FLAG, &flag);
    }

    // While an installation stops the service and replaces its files, no restart of the manager comes between.
    void suspend_recovery()
    {
        opened_service o(SERVICE_CHANGE_CONFIG | SERVICE_START);
        if (o.s.h) set_failure_actions(o.s.h, false);
    }

    void restore_recovery()
    {
        opened_service o(SERVICE_CHANGE_CONFIG | SERVICE_START);
        if (o.s.h) set_failure_actions(o.s.h, true);
    }

    /*
        Whether the restarts after a failure are on, as the installation sets them; true when they cannot be read.
        An administrator may turn them off: a stop that no installation makes puts them back only when they were on.
    */
    bool recovery_on()
    {
        opened_service o(SERVICE_QUERY_CONFIG);
        if (!o.s.h) return true;
        DWORD size = 0;
        QueryServiceConfig2W(o.s.h, SERVICE_CONFIG_FAILURE_ACTIONS, nullptr, 0, &size);
        if (size == 0) return true;
        std::vector<unsigned long long> storage(size / sizeof(unsigned long long) + 1);
        const SERVICE_FAILURE_ACTIONSW* failure = reinterpret_cast<const SERVICE_FAILURE_ACTIONSW*>(storage.data());
        return !QueryServiceConfig2W(o.s.h, SERVICE_CONFIG_FAILURE_ACTIONS, reinterpret_cast<LPBYTE>(storage.data()),
            static_cast<DWORD>(storage.size() * sizeof(storage[0])), &size) || failure->cActions > 0;
    }

    // Whether the service waits for its deletion, which the next start of Windows ends: a change that changes
    // nothing fails then.
    bool service_marked_for_deletion()
    {
        opened_service o(SERVICE_CHANGE_CONFIG);
        return o.s.h && !ChangeServiceConfigW(o.s.h, SERVICE_NO_CHANGE, SERVICE_NO_CHANGE, SERVICE_NO_CHANGE,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr) &&
            GetLastError() == ERROR_SERVICE_MARKED_FOR_DELETE;
    }

    // Whether an administrator disabled the service, which an update leaves so.
    bool service_disabled()
    {
        opened_service o(SERVICE_QUERY_CONFIG);
        if (!o.s.h) return false;
        DWORD size = 0;
        QueryServiceConfigW(o.s.h, nullptr, 0, &size);
        if (size == 0) return false;
        std::vector<unsigned long long> storage(size / sizeof(unsigned long long) + 1);
        QUERY_SERVICE_CONFIGW* config = reinterpret_cast<QUERY_SERVICE_CONFIGW*>(storage.data());
        return QueryServiceConfigW(o.s.h, config, static_cast<DWORD>(storage.size() * sizeof(storage[0])), &size) &&
            config->dwStartType == SERVICE_DISABLED;
    }

    // Enables a privilege the account of this process holds: the right of the administrators to end the processes
    // of the other accounts.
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

    // Ends a process, waiting five seconds for its end; true when it ended.
    bool end_process(DWORD pid)
    {
        enable_privilege(L"SeDebugPrivilege");
        HANDLE p = OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE, FALSE, pid);
        if (!p) return false;
        TerminateProcess(p, 1);
        const bool ended = WaitForSingleObject(p, 5000) == WAIT_OBJECT_0;
        CloseHandle(p);
        return ended;
    }

    /*
        The longest wait for the stop of the service, before its process is ended: the end of a distillation, which
        waits a minute for its answers, then of the runners and of the worker, take more than a minute together.
    */
    const int service_stop_seconds = 180;

    /*
        Stops the service and waits seconds at most for it, then ends its process, so that its files can be
        replaced, and waits ten seconds for the process to end; true when the service ran.
    */
    bool stop_service(int seconds = service_stop_seconds)
    {
        opened_service o(SERVICE_STOP | SERVICE_QUERY_STATUS);
        if (!o.s.h) return false;
        const ULONGLONG deadline = GetTickCount64() + static_cast<ULONGLONG>(seconds) * 1000;
        bool running = false, first = true;
        DWORD pid = 0;
        for (;;)
        {
            SERVICE_STATUS_PROCESS sp = {};
            DWORD needed = 0;
            if (!QueryServiceStatusEx(o.s.h, SC_STATUS_PROCESS_INFO, reinterpret_cast<LPBYTE>(&sp), sizeof(sp),
                    &needed))
                break;
            if (first) running = sp.dwCurrentState != SERVICE_STOPPED;
            first = false;
            if (sp.dwProcessId) pid = sp.dwProcessId;
            if (sp.dwCurrentState == SERVICE_STOPPED) break;
            if (sp.dwCurrentState == SERVICE_RUNNING || sp.dwCurrentState == SERVICE_PAUSED)
            {
                SERVICE_STATUS st = {};
                ControlService(o.s.h, SERVICE_CONTROL_STOP, &st);
            }
            if (GetTickCount64() > deadline)
            {
                // Ended first: the message may be a box that waits for a click.
                if (pid) end_process(pid);
                say("the service did not stop within " + std::to_string(seconds) + " seconds: its process was "
                    "ended", true);
                break;
            }
            Sleep(250);
        }
        // The process ends after it told the manager that the service stopped.
        if (pid)
        {
            HANDLE p = OpenProcess(SYNCHRONIZE, FALSE, pid);
            if (p)
            {
                WaitForSingleObject(p, 10000);
                CloseHandle(p);
            }
        }
        return running;
    }

    // Whether the service runs, or starts or stops, now.
    bool service_running()
    {
        opened_service o(SERVICE_QUERY_STATUS);
        SERVICE_STATUS st = {};
        return o.s.h && QueryServiceStatus(o.s.h, &st) && st.dwCurrentState != SERVICE_STOPPED;
    }

    /*
        Ends the processes of every session whose program is folder\program; true when none is left. The handle
        whose image is checked is the one ended, so that a number given again to another process meanwhile ends
        nothing else.
    */
    bool end_processes(const std::string& folder, const std::string& program)
    {
        const std::wstring file = full_folder(folder) + L"\\" + widen(program);
        bool left = false;
        HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if (snap == INVALID_HANDLE_VALUE) return true;
        enable_privilege(L"SeDebugPrivilege");
        PROCESSENTRY32W e = {};
        e.dwSize = sizeof(e);
        for (BOOL more = Process32FirstW(snap, &e); more; more = Process32NextW(snap, &e))
        {
            if (e.th32ProcessID == 0 || e.th32ProcessID == GetCurrentProcessId() ||
                    _wcsicmp(e.szExeFile, widen(program).c_str()) != 0)
                continue;
            // A process that cannot be ended is still read, and counts as left when it is one of the folder.
            HANDLE p = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_TERMINATE | SYNCHRONIZE, FALSE,
                e.th32ProcessID);
            const bool can_end = p != nullptr;
            if (!p) p = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, e.th32ProcessID);
            if (!p) continue;
            std::wstring image(32768, L'\0');
            DWORD n = static_cast<DWORD>(image.size());
            const bool named = QueryFullProcessImageNameW(p, 0, &image[0], &n) != 0;
            image.resize(named ? n : 0);
            if (named && same_text(image, file))
            {
                const bool ended = can_end && TerminateProcess(p, 1) && WaitForSingleObject(p, 5000) == WAIT_OBJECT_0;
                say("the process " + std::to_string(e.th32ProcessID) + " of " + narrow(file) +
                    (ended ? " is ended" : " could not be ended"), !ended);
                left = left || !ended;
            }
            CloseHandle(p);
        }
        CloseHandle(snap);
        return !left;
    }

    // The argument of a start that an installer makes: the service then installs no update staged, which another
    // installer would copy over the folder this one writes.
    LPCWSTR after_setup[] = {L"--after-setup"};

    // Starts the service as an installer does; why receives the error of a start that failed, read before the
    // handles close.
    bool start_service(DWORD* why = nullptr)
    {
        opened_service o(SERVICE_START);
        DWORD e = o.s.h ? ERROR_SUCCESS : GetLastError();
        bool ok = false;
        if (o.s.h)
        {
            ok = StartServiceW(o.s.h, 1, after_setup) != 0;
            e = ok ? ERROR_SUCCESS : GetLastError();
            ok = ok || e == ERROR_SERVICE_ALREADY_RUNNING;
        }
        if (why) *why = e;
        return ok;
    }

    // A request to the service, answered within seconds (0.10.0): a service that accepts the connection and stops
    // answering holds neither the installation nor the uninstallation (win::within_seconds()).
    bool ask_service(const json& request, json& reply, int seconds = 15)
    {
        return win::within_seconds(seconds, [&] {
            HANDLE pipe = win::open_service_pipe(L"\\\\.\\pipe\\albireo-training", GENERIC_READ | GENERIC_WRITE);
            if (pipe == INVALID_HANDLE_VALUE) return false;
            channel ch = handle_channel(pipe, pipe, 1 << 20);
            std::string frame;
            const bool ok = ch.send(request.dump()) && ch.receive(frame);
            CloseHandle(pipe);
            reply = ok ? json::parse_or_null(frame) : json();
            return ok && reply.is_object();
        });
    }

    bool service_answers(int seconds)
    {
        json request = json::object(), reply;
        request["type"] = "status";
        // Within seconds whatever the service does: each reading waits five seconds at most (0.10.0).
        const ULONGLONG end = GetTickCount64() + static_cast<ULONGLONG>(seconds) * 1000;
        while (GetTickCount64() < end)
        {
            if (ask_service(request, reply, 5) && reply.contains("version")) return true;
            Sleep(1000);
        }
        return false;
    }

    /*
        The rights on the service: SYSTEM and the administrators keep theirs, and the interactive users and the
        logons of the services read its state. No interactive user starts or stops it (0.12.0): a start or a stop
        from the icon goes through the installer, with the consent of an administrator, so that no user stops the
        service to take the names of its pipes, nor starts it with arguments of its own.
    */
    bool allow_service_control(SC_HANDLE s, std::string& error)
    {
        const wchar_t* const sddl = L"D:(A;;CCLCSWRPWPDTLOCRRC;;;SY)(A;;CCDCLCSWRPWPDTLOCRSDRCWDWO;;;BA)"
            L"(A;;CCLCSWLOCRRC;;;IU)(A;;CCLCSWLOCRRC;;;SU)";
        PSECURITY_DESCRIPTOR sd = nullptr;
        if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, SDDL_REVISION_1, &sd, nullptr))
        {
            error = "the permissions of the service cannot be built (error " + std::to_string(GetLastError()) + ")";
            return false;
        }
        const bool ok = SetServiceObjectSecurity(s, DACL_SECURITY_INFORMATION, sd) != 0;
        if (!ok) error = "the permissions of the service cannot be set (error " + std::to_string(GetLastError()) + ")";
        LocalFree(sd);
        return ok;
    }

    /*
        Registers the service, or rewrites its registration in place: an update (keep_start_type) keeps the start
        an administrator chose, automatic, manual or disabled, and its delay; a new registration starts with
        Windows, delayed. The restarts after a failure, the half minute of the preshutdown that the end of a
        session of Windows gives it, and the control of the interactive users are set every time.
    */
    bool register_service(const std::string& dir, bool keep_start_type, std::string& error)
    {
        service_handle scm(OpenSCManagerW(nullptr, nullptr, SC_MANAGER_ALL_ACCESS));
        if (!scm.h)
        {
            error = "the service manager cannot be opened";
            return false;
        }
        const std::wstring path = L"\"" + widen(join_path(dir, "albireo-training-service.exe")) + L"\"";
        service_handle s(OpenServiceW(scm.h, service_name, SERVICE_ALL_ACCESS));
        const bool keep = s.h && keep_start_type;
        if (s.h)
        {
            if (!ChangeServiceConfigW(s.h, SERVICE_WIN32_OWN_PROCESS, keep ? SERVICE_NO_CHANGE : SERVICE_AUTO_START,
                    SERVICE_ERROR_NORMAL, path.c_str(), nullptr, nullptr, nullptr, nullptr, nullptr,
                    L"Albireo-Training"))
            {
                error = GetLastError() == ERROR_SERVICE_MARKED_FOR_DELETE ?
                    "the service waits for its deletion: restart Windows, then run the installation again" :
                    "the service cannot be updated (error " + std::to_string(GetLastError()) + ")";
                return false;
            }
        }
        else
        {
            s.h = CreateServiceW(scm.h, service_name, L"Albireo-Training", SERVICE_ALL_ACCESS,
                SERVICE_WIN32_OWN_PROCESS, SERVICE_AUTO_START, SERVICE_ERROR_NORMAL, path.c_str(), nullptr, nullptr,
                nullptr, nullptr, nullptr);
            if (!s.h)
            {
                error = "the service cannot be registered (error " + std::to_string(GetLastError()) + ")";
                return false;
            }
        }
        if (!keep)
        {
            SERVICE_DELAYED_AUTO_START_INFO delayed = {TRUE};
            ChangeServiceConfig2W(s.h, SERVICE_CONFIG_DELAYED_AUTO_START_INFO, &delayed);
        }
        wchar_t description[] = L"Trains small language models on this computer while it is idle (Albireo-Training).";
        SERVICE_DESCRIPTIONW d = {description};
        ChangeServiceConfig2W(s.h, SERVICE_CONFIG_DESCRIPTION, &d);
        set_failure_actions(s.h, true);
        SERVICE_PRESHUTDOWN_INFO preshutdown = {30000};
        ChangeServiceConfig2W(s.h, SERVICE_CONFIG_PRESHUTDOWN_INFO, &preshutdown);
        std::string why;
        if (!allow_service_control(s.h, why))
            say(why + ": the service keeps the permissions it had, which may let the users start and stop it; run "
                "the installation again", true);
        return true;
    }

    // The last lines of the log of the service, which tell why its start failed; empty without a log.
    std::string service_log_tail()
    {
        std::string text;
        if (!read_file(join_path(data_dir(), "service.log"), text, 64u << 20) || text.empty()) return std::string();
        size_t from = text.size();
        for (int lines = 0; lines < 6 && from > 0; ++lines)
        {
            const size_t at = text.rfind('\n', from > 1 ? from - 2 : 0);
            from = at == std::string::npos ? 0 : at + 1;
            if (at == std::string::npos) break;
        }
        return text.substr(from);
    }

    void say_service_log_tail()
    {
        const std::string tail = service_log_tail();
        if (!tail.empty()) say("the end of the log of the service:\n" + tail, true);
    }

    /*
        Starts the service of the programs just placed and waits until it answers, two minutes at most, or seconds
        (a service that brings the journal of the state to its version as it opens it), the wait cut in seconds that
        the wizard shows. A service an administrator disabled stays stopped and counts as started. A service that a
        user started meanwhile runs the previous programs: it stops first.
    */
    bool start_new_service(std::string& error, int seconds = 120)
    {
        if (service_disabled())
        {
            say("the service is disabled: it is not started");
            return true;
        }
        // A process ended at the end of the wait would count as a failure, which the manager restarts.
        suspend_recovery();
        stop_service();
        restore_recovery();
        DWORD why = ERROR_SUCCESS;
        if (!start_service(&why))
        {
            error = "the service cannot start (error " + std::to_string(why) + ")";
            say_service_log_tail();
            return false;
        }
        for (int second = 0; second < seconds; ++second)
        {
            step(760 + std::min(second, 119), tr("step_wait"));
            if (service_answers(1)) return true;
        }
        // A service that answers late would run roles that a way back discards: it stops before anything is said,
        // its log read first, which tells why it did not answer.
        const std::string tail = service_log_tail();
        suspend_recovery();
        stop_service();
        restore_recovery();
        error = "the service does not answer";
        if (!tail.empty()) say("the end of the log of the service:\n" + tail, true);
        return false;
    }

    /*
        A service that holds its roles for a plan that went since, started while no installer could be seen (another
        account holding the name of the mutex of the installations): it starts again, without the plan.
    */
    void restart_if_held()
    {
        json request = json::object(), reply;
        request["type"] = "status";
        if (!ask_service(request, reply) || reply["update_interrupted"].as_string().empty()) return;
        suspend_recovery();
        stop_service();
        restore_recovery();
        start_service();
    }

    // Stops and deletes the service, no restart of the manager coming between; true when no service is left.
    bool remove_service()
    {
        suspend_recovery();
        stop_service();
        opened_service o(DELETE, SC_MANAGER_ALL_ACCESS);
        return !o.s.h || DeleteService(o.s.h) || GetLastError() == ERROR_SERVICE_MARKED_FOR_DELETE;
    }

    void set_run_key(const std::string& dir, bool on)
    {
        HKEY key = nullptr;
        if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, L"Software\\Microsoft\\Windows\\CurrentVersion\\Run", 0,
                KEY_SET_VALUE | KEY_WOW64_64KEY, &key) != ERROR_SUCCESS)
            return;
        if (on)
        {
            const std::wstring value = L"\"" + widen(join_path(dir, "albireo-training.exe")) + L"\"";
            RegSetValueExW(key, L"Albireo-Training", 0, REG_SZ, reinterpret_cast<const BYTE*>(value.c_str()),
                static_cast<DWORD>((value.size() + 1) * sizeof(wchar_t)));
        }
        else
        {
            RegDeleteValueW(key, L"Albireo-Training");
        }
        RegCloseKey(key);
    }

    /*
        Starts the window of the component in the session of the user, with the rights of the user: the
        desktop of its shell starts the program, so that the window does not inherit the rights of the
        installer. Returns false when no desktop answers, which a session without Explorer does.
    */
    /*
        The security of COM for the whole installer, set before any call: SYSTEM and the administrators alone, at the
        high level of integrity, may call what it gives out; no object that another process hands back loads a
        marshaler of its own, no server starts as this program, and a server may identify it but not act as it.
    */
    bool harden_com()
    {
        PSECURITY_DESCRIPTOR relative = nullptr;
        const wchar_t* const callers = L"O:BAG:BAD:(A;;0x3;;;SY)(A;;0x3;;;BA)S:(ML;;NX;;;HI)";
        if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(callers, SDDL_REVISION_1, &relative, nullptr))
            return false;
        // COM takes a descriptor in its absolute form, which lives as long as the process.
        static std::vector<BYTE> absolute, dacl, sacl, owner, group;
        DWORD sizes[5] = {0, 0, 0, 0, 0};
        MakeAbsoluteSD(relative, nullptr, &sizes[0], nullptr, &sizes[1], nullptr, &sizes[2], nullptr, &sizes[3],
            nullptr, &sizes[4]);
        absolute.assign(sizes[0] + 1, 0);
        dacl.assign(sizes[1] + 1, 0);
        sacl.assign(sizes[2] + 1, 0);
        owner.assign(sizes[3] + 1, 0);
        group.assign(sizes[4] + 1, 0);
        const bool made = MakeAbsoluteSD(relative, absolute.data(), &sizes[0], reinterpret_cast<PACL>(dacl.data()),
            &sizes[1], reinterpret_cast<PACL>(sacl.data()), &sizes[2], owner.data(), &sizes[3], group.data(),
            &sizes[4]) != FALSE;
        LocalFree(relative);
        return made && SUCCEEDED(CoInitializeSecurity(absolute.data(), -1, nullptr, nullptr,
            RPC_C_AUTHN_LEVEL_DEFAULT, RPC_C_IMP_LEVEL_IDENTIFY, nullptr, EOAC_NO_CUSTOM_MARSHAL | EOAC_DISABLE_AAA,
            nullptr));
    }

    bool open_window_for_user(const std::string& program, const std::string& args)
    {
        // The apartment comes from wmain(), which holds it for the whole installation, with its security.
        return com_hardened && win::open_as_user(widen(program), widen(args));
    }

    /*
        Ends the icon of the session before the new one starts, so that an update in place leaves no icon
        running the files it replaced: its loop of messages reads WM_QUIT, whatever version it runs, which
        a message of its window would not reach in a version that does not know it. The installer, elevated,
        posts to a window of its own session at a lower level of integrity, which Windows allows.
    */
    void end_window_of_user()
    {
        for (int wait = 0; wait < 50; ++wait)
        {
            // At the top level, or among the windows of messages alone, where the first builds of the icon made it.
            HWND running = FindWindowW(L"AlbireoTrainingTray", nullptr);
            if (running == nullptr)
                running = FindWindowExW(HWND_MESSAGE, nullptr, L"AlbireoTrainingTray", nullptr);
            if (running == nullptr)
                return;
            DWORD process = 0;
            const DWORD thread = GetWindowThreadProcessId(running, &process);
            if (thread == 0)
                return;
            PostThreadMessageW(thread, WM_QUIT, 0, 0);
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }

    // ------------------------------------------------------------------------------------------
    // Texts of the wizard: en, fr, de, it, es.

    int ui_language = 0;

    // The language Windows shows its own interface in, among the five this wizard writes.
    int language_of_windows()
    {
        switch (PRIMARYLANGID(GetUserDefaultUILanguage()))
        {
            case LANG_FRENCH: return 1;
            case LANG_GERMAN: return 2;
            case LANG_ITALIAN: return 3;
            case LANG_SPANISH: return 4;
            default: return 0;
        }
    }

    const char* const language_codes[] = {"en", "fr", "de", "it", "es"};

    void choose_language(int which)
    {
        ui_language = which < 0 || which > 4 ? 0 : which;
        albireo::set_ui_language(language_codes[ui_language]);
    }

    std::wstring tr(const std::string& key)
    {
        static const std::map<std::string, std::array<const char*, 5>> texts = {
            {"setup_title", {"Albireo-Training setup", "Installation d'Albireo-Training",
                             "Albireo-Training einrichten", "Installazione di Albireo-Training",
                             "Instalaci\xC3\xB3n de Albireo-Training"}},
            {"update_title", {"Albireo-Training update", "Mise \xC3\xA0 jour d'Albireo-Training",
                              "Albireo-Training aktualisieren", "Aggiornamento di Albireo-Training",
                              "Actualizaci\xC3\xB3n de Albireo-Training"}},
            {"uninstall_title", {"Removing Albireo-Training", "Suppression d'Albireo-Training",
                                 "Albireo-Training entfernen", "Rimozione di Albireo-Training",
                                 "Eliminaci\xC3\xB3n de Albireo-Training"}},
            {"welcome_title", {"Albireo-Training", "Albireo-Training", "Albireo-Training", "Albireo-Training",
                               "Albireo-Training"}},
            {"welcome_text", {"This computer trains small language models with the others of a session, and keeps "
                              "what it learns to itself: the texts never leave it, only the updates of the model "
                              "travel.\n\nThe service computes while the computer is idle, and stops as soon as it is "
                              "used again.\n\nVersion {v} goes in {d}.",
                              "Ce poste entra\xC3\xAEne de petits mod\xC3\xA8les de langue avec les autres "
                              "d'une session, et garde pour lui ce qu'il apprend : les textes ne le quittent jamais, "
                              "seules les mises \xC3\xA0 jour du mod\xC3\xA8le circulent.\n\nLe service calcule "
                              "pendant que le poste est inoccup\xC3\xA9, et s'arr\xC3\xAAte d\xC3\xA8s qu'il "
                              "ressert.\n\nLa version {v} s'installe dans {d}.",
                              "Dieser Rechner trainiert kleine Sprachmodelle zusammen mit den anderen einer Sitzung "
                              "und beh\xC3\xA4lt das Gelernte f\xC3\xBCr sich: die Texte verlassen ihn nie, nur die "
                              "Aktualisierungen des Modells wandern.\n\nDer Dienst rechnet, solange der Rechner "
                              "unbenutzt ist, und h\xC3\xA4lt an, sobald er wieder gebraucht wird.\n\nVersion {v} "
                              "wird in {d} eingerichtet.",
                              "Questo computer addestra piccoli modelli di lingua con gli altri di una sessione e "
                              "tiene per s\xC3\xA9 quello che impara: i testi non lo lasciano mai, viaggiano solo gli "
                              "aggiornamenti del modello.\n\nIl servizio calcola mentre il computer \xC3\xA8 inattivo "
                              "e si ferma appena torna in uso.\n\nLa versione {v} si installa in {d}.",
                              "Este equipo entrena peque\xC3\xB1os modelos de lengua con los dem\xC3\xA1s de una "
                              "sesi\xC3\xB3n y guarda para s\xC3\xAD lo que aprende: los textos nunca lo abandonan, "
                              "solo viajan las actualizaciones del modelo.\n\nEl servicio calcula mientras el "
                              "equipo est\xC3\xA1 inactivo y se detiene en cuanto vuelve a usarse.\n\nLa "
                              "versi\xC3\xB3n {v} se instala en {d}."}},
            {"update_text", {"Albireo-Training {o} is installed in {d}.\n\nThis update replaces its programs with "
                             "those of version {v} and keeps everything else: the settings, the workspace, the roles "
                             "of this computer and its place in the sessions it joined.\n\nThe service stops for the "
                             "time of the copy; when it does not answer again, the previous version comes back.",
                             "Albireo-Training {o} est install\xC3\xA9 dans {d}.\n\nCette mise \xC3\xA0 jour remplace "
                             "ses programmes par ceux de la version {v} et conserve tout le reste : les "
                             "r\xC3\xA9glages, l'espace de travail, les r\xC3\xB4les de ce poste et sa place "
                             "dans les sessions qu'il a rejointes.\n\nLe service s'arr\xC3\xAAte le temps de la copie "
                             "; s'il ne r\xC3\xA9pond plus, la version pr\xC3\xA9" "c\xC3\xA9" "dente revient.",
                             "Albireo-Training {o} ist in {d} eingerichtet.\n\nDiese Aktualisierung ersetzt die "
                             "Programme durch die der Version {v} und beh\xC3\xA4lt alles andere: die Einstellungen, "
                             "den Arbeitsbereich, die Rollen dieses Rechners und seinen Platz in den Sitzungen, denen "
                             "er beigetreten ist.\n\nDer Dienst h\xC3\xA4lt f\xC3\xBCr die Dauer der Kopie an; "
                             "antwortet er nicht mehr, kommt die vorherige Version zur\xC3\xBC" "ck.",
                             "Albireo-Training {o} \xC3\xA8 installato in {d}.\n\nQuesto aggiornamento sostituisce i "
                             "programmi con quelli della versione {v} e conserva tutto il resto: le impostazioni, lo "
                             "spazio di lavoro, i ruoli di questo computer e il suo posto nelle sessioni a cui ha "
                             "aderito.\n\nIl servizio si ferma per il tempo della copia; se non risponde pi\xC3\xB9, "
                             "la versione precedente torna al suo posto.",
                             "Albireo-Training {o} est\xC3\xA1 instalado en {d}.\n\nEsta actualizaci\xC3\xB3n "
                             "sustituye sus programas por los de la versi\xC3\xB3n {v} y conserva todo lo "
                             "dem\xC3\xA1s: los ajustes, el espacio de trabajo, los roles de este equipo y su "
                             "lugar en las sesiones a las que se uni\xC3\xB3.\n\nEl servicio se detiene durante la "
                             "copia; si deja de responder, la versi\xC3\xB3n anterior vuelve."}},
            {"newer_installed", {"Version {o}, which is installed in {d}, is newer than the version {v} of this "
                                 "installer: nothing is changed.",
                                 "La version {o}, install\xC3\xA9" "e dans {d}, est plus r\xC3\xA9" "cente que la "
                                 "version {v} de cet installeur : rien n'est modifi\xC3\xA9.",
                                 "Die in {d} eingerichtete Version {o} ist neuer als die Version {v} dieses "
                                 "Installationsprogramms: es wird nichts ge\xC3\xA4ndert.",
                                 "La versione {o}, installata in {d}, \xC3\xA8 pi\xC3\xB9 recente della versione {v} "
                                 "di questo installatore: non viene cambiato nulla.",
                                 "La versi\xC3\xB3n {o}, instalada en {d}, es m\xC3\xA1s reciente que la "
                                 "versi\xC3\xB3n {v} de este instalador: no se cambia nada."}},
            {"newer_student", {"Version {o}, which is installed in {d}, is newer than the version {v} of this "
                               "installer: Next gives its service the installation of the student this installer "
                               "carries and turns the computation on, and changes nothing else.",
                               "La version {o}, install\xC3\xA9" "e dans {d}, est plus r\xC3\xA9" "cente que la "
                               "version {v} de cet installeur : Suivant transmet \xC3\xA0 son service l'installation "
                               "de l'\xC3\xA9l\xC3\xA8ve que porte cet installeur et active le calcul, sans rien "
                               "modifier d'autre.",
                               "Die in {d} eingerichtete Version {o} ist neuer als die Version {v} dieses "
                               "Installationsprogramms: Weiter \xC3\xBC" "bergibt ihrem Dienst die Installation des "
                               "Sch\xC3\xBClers, die dieses Installationsprogramm mitbringt, schaltet das Rechnen ein "
                               "und \xC3\xA4ndert sonst nichts.",
                               "La versione {o}, installata in {d}, \xC3\xA8 pi\xC3\xB9 recente della versione {v} di "
                               "questo installatore: Avanti consegna al suo servizio l'installazione dell'allievo che "
                               "questo installatore porta e attiva il calcolo, senza cambiare altro.",
                               "La versi\xC3\xB3n {o}, instalada en {d}, es m\xC3\xA1s reciente que la "
                               "versi\xC3\xB3n {v} de este instalador: Siguiente entrega a su servicio la "
                               "instalaci\xC3\xB3n del alumno que lleva este instalador y activa el c\xC3\xA1lculo, "
                               "sin cambiar nada m\xC3\xA1s."}},
            {"lbl_language", {"Language", "Langue", "Sprache", "Lingua", "Idioma"}},
            {"license_title", {"License", "Licence", "Lizenz", "Licenza", "Licencia"}},
            {"license_accept", {"I accept the terms of this license", "J'accepte les termes de cette licence",
                                "Ich nehme die Bedingungen dieser Lizenz an", "Accetto i termini di questa licenza",
                                "Acepto los t\xC3\xA9rminos de esta licencia"}},
            {"folder_title", {"Folders", "Dossiers", "Ordner", "Cartelle", "Carpetas"}},
            {"folder_programs", {"Programs", "Programmes", "Programme", "Programmi", "Programas"}},
            {"folder_data", {"State and settings", "\xC3\x89tat et r\xC3\xA9glages", "Status und Einstellungen",
                             "Stato e impostazioni", "Estado y ajustes"}},
            {"folder_note", {"The folder of the state and of the settings is fixed. The workspace holds the models "
                             "and the corpora of a session, in a subfolder of its own, and can go on another drive. "
                             "Only SYSTEM and the administrators write in these folders.",
                             "Le dossier de l'\xC3\xA9tat et des r\xC3\xA9glages est fixe. L'espace de travail porte "
                             "les mod\xC3\xA8les et les corpus d'une session, dans un sous-dossier qui lui "
                             "appartient, et peut aller sur un autre disque. Seuls SYSTEM et les administrateurs "
                             "\xC3\xA9" "crivent dans ces dossiers.",
                             "Der Ordner f\xC3\xBCr Status und Einstellungen liegt fest. Der Arbeitsbereich "
                             "h\xC3\xA4lt die Modelle und die Korpora einer Sitzung in einem eigenen Unterordner und "
                             "darf auf einem anderen Laufwerk liegen. Nur SYSTEM und die Administratoren schreiben in "
                             "diese Ordner.",
                             "La cartella dello stato e delle impostazioni \xC3\xA8 fissa. Lo spazio di lavoro porta "
                             "i modelli e i corpora di una sessione, in una sottocartella propria, e pu\xC3\xB2 stare "
                             "su un altro disco. Soltanto SYSTEM e gli amministratori scrivono in queste cartelle.",
                             "La carpeta del estado y de los ajustes es fija. El espacio de trabajo lleva los modelos "
                             "y los corpus de una sesi\xC3\xB3n, en una subcarpeta propia, y puede ir en otro disco. "
                             "Solo SYSTEM y los administradores escriben en estas carpetas."}},
            {"folder_workspace", {"Workspace", "Espace de travail", "Arbeitsbereich", "Spazio di lavoro",
                                  "Espacio de trabajo"}},
            {"browse", {"Browse", "Parcourir", "Durchsuchen", "Sfoglia", "Examinar"}},
            {"folder_letter", {"{d} is not a folder of a local drive named by its letter (C:\\...).",
                               "{d} n'est pas un dossier d'un disque local nomm\xC3\xA9 par sa lettre (C:\\...).",
                               "{d} ist kein Ordner eines lokalen Laufwerks mit Laufwerksbuchstaben (C:\\...).",
                               "{d} non \xC3\xA8 una cartella di un disco locale indicato dalla sua lettera "
                               "(C:\\...).",
                               "{d} no es una carpeta de un disco local nombrado por su letra (C:\\...)."}},
            {"folder_fixed", {"{d} is not on a fixed drive.", "{d} n'est pas sur un disque fixe.",
                              "{d} liegt nicht auf einem festen Laufwerk.", "{d} non si trova su un disco fisso.",
                              "{d} no est\xC3\xA1 en un disco fijo."}},
            {"folder_permissions", {"The drive of {d} keeps no permissions: another account could read what the "
                                    "component writes there.",
                                    "Le disque de {d} ne garde pas les permissions : un autre compte pourrait lire ce "
                                    "que le composant y \xC3\xA9" "crit.",
                                    "Das Laufwerk von {d} beh\xC3\xA4lt keine Berechtigungen: ein anderes Konto "
                                    "k\xC3\xB6nnte lesen, was die Komponente dort schreibt.",
                                    "Il disco di {d} non conserva i permessi: un altro account potrebbe leggere "
                                    "quello che il componente vi scrive.",
                                    "El disco de {d} no conserva los permisos: otra cuenta podr\xC3\xAD" "a leer lo "
                                    "que el componente escribe all\xC3\xAD."}},
            {"folder_system", {"{d} is the root of a drive, a folder of Windows or of the users, or holds one: "
                               "choose a folder of its own on a fixed drive.",
                               "{d} est la racine d'un disque, un dossier de Windows ou des utilisateurs, ou en "
                               "contient un : choisissez un dossier qui lui soit propre sur un disque fixe.",
                               "{d} ist der Stamm eines Laufwerks, ein Ordner von Windows oder der Benutzer oder "
                               "enth\xC3\xA4lt einen solchen: w\xC3\xA4hlen Sie einen eigenen Ordner auf einem "
                               "festen Laufwerk.",
                               "{d} \xC3\xA8 la radice di un disco, una cartella di Windows o degli utenti, oppure "
                               "ne contiene una: scegliere una cartella dedicata su un disco fisso.",
                               "{d} es la ra\xC3\xADz de un disco, una carpeta de Windows o de los usuarios, o "
                               "contiene una: elija una carpeta propia en un disco fijo."}},
            {"folder_overlap", {"{d} holds, or lies in, another folder of the component (its programs, its workspace "
                                "or its data folder): each takes a folder of its own.",
                                "{d} contient un autre dossier du composant (ses programmes, son espace de travail "
                                "ou son dossier de donn\xC3\xA9" "es), ou se trouve dans l'un d'eux : chacun prend "
                                "un dossier distinct.",
                                "{d} enth\xC3\xA4lt einen anderen Ordner der Komponente (ihre Programme, ihren "
                                "Arbeitsbereich oder ihren Datenordner) oder liegt in einem davon: jeder braucht "
                                "einen eigenen Ordner.",
                                "{d} contiene un'altra cartella del componente (i programmi, lo spazio di lavoro o "
                                "la cartella dei dati), oppure si trova in una di esse: ognuna richiede una cartella "
                                "distinta.",
                                "{d} contiene otra carpeta del componente (sus programas, su espacio de trabajo o su "
                                "carpeta de datos), o est\xC3\xA1 dentro de una de ellas: cada una necesita una "
                                "carpeta propia."}},
            {"folder_foreign", {"{d}, or a link on its path, belongs to another account than SYSTEM and the "
                                "administrators: choose another folder.",
                                "{d}, ou un lien sur son chemin, appartient \xC3\xA0 un autre compte que SYSTEM et "
                                "les administrateurs : choisissez un autre dossier.",
                                "{d} oder ein symbolischer Link auf seinem Pfad geh\xC3\xB6rt einem anderen Konto "
                                "als SYSTEM und den Administratoren: w\xC3\xA4hlen Sie einen anderen Ordner.",
                                "{d}, o un collegamento simbolico sul suo percorso, appartiene a un account diverso "
                                "da SYSTEM e dagli amministratori: scegliere un'altra cartella.",
                                "{d}, o un v\xC3\xADnculo de su ruta, pertenece a una cuenta distinta de SYSTEM y de "
                                "los administradores: elija otra carpeta."}},
            {"folder_link", {"The path of {d} goes through a link or a junction: choose a folder whose path has none.",
                             "Le chemin de {d} passe par un lien ou une jonction : choisissez un dossier dont le "
                             "chemin n'en contient aucun.",
                             "Der Pfad von {d} f\xC3\xBChrt \xC3\xBC" "ber einen Link oder eine Verbindung: "
                             "W\xC3\xA4hlen Sie einen Ordner, dessen Pfad keine enth\xC3\xA4lt.",
                             "Il percorso di {d} passa per un collegamento o una giunzione: scegliere una cartella "
                             "il cui percorso non ne contenga.",
                             "La ruta de {d} pasa por un v\xC3\xADnculo o una uni\xC3\xB3n: elija una carpeta cuya "
                             "ruta no contenga ninguno."}},
            {"folder_busy", {"{d} is in use by a program and cannot be made anew: close that program, or choose "
                             "another folder.",
                             "{d} est utilis\xC3\xA9 par un programme et ne peut pas \xC3\xAAtre refait : fermez ce "
                             "programme, ou choisissez un autre dossier.",
                             "{d} wird von einem Programm verwendet und kann nicht neu angelegt werden: "
                             "Schlie\xC3\x9F" "en Sie dieses Programm, oder w\xC3\xA4hlen Sie einen anderen Ordner.",
                             "{d} \xC3\xA8 in uso da parte di un programma e non pu\xC3\xB2 essere ricreata: chiudere "
                             "il programma, oppure scegliere un'altra cartella.",
                             "{d} est\xC3\xA1 en uso por un programa y no puede crearse de nuevo: cierre ese programa, "
                             "o elija otra carpeta."}},
            {"folder_open", {"Other accounts than SYSTEM and the administrators could change {d} before the "
                             "installation: delete it, or choose another folder.",
                             "D'autres comptes que SYSTEM et les administrateurs pouvaient modifier {d} avant "
                             "l'installation : supprimez-le, ou choisissez un autre dossier.",
                             "Andere Konten als SYSTEM und die Administratoren konnten {d} vor der Installation "
                             "\xC3\xA4ndern: L\xC3\xB6schen Sie den Ordner, oder w\xC3\xA4hlen Sie einen anderen.",
                             "Account diversi da SYSTEM e dagli amministratori potevano modificare {d} prima "
                             "dell'installazione: eliminarla, oppure scegliere un'altra cartella.",
                             "Otras cuentas distintas de SYSTEM y de los administradores pod\xC3\xAD" "an "
                             "modificar {d} antes de la instalaci\xC3\xB3n: elim\xC3\xADnela o elija otra carpeta."}},
            {"folder_long", {"{d} is too long a path: the files of the component would go beyond the length Windows "
                             "takes. Choose a shorter path.",
                             "{d} est un chemin trop long : les fichiers du composant d\xC3\xA9passeraient la "
                             "longueur que Windows accepte. Choisissez un chemin plus court.",
                             "{d} ist ein zu langer Pfad: die Dateien der Komponente w\xC3\xBCrden die L\xC3\xA4nge "
                             "\xC3\xBC" "berschreiten, die Windows annimmt. W\xC3\xA4hlen Sie einen k\xC3\xBCrzeren "
                             "Pfad.",
                             "{d} \xC3\xA8 un percorso troppo lungo: i file del componente supererebbero la "
                             "lunghezza che Windows accetta. Scegliere un percorso pi\xC3\xB9 breve.",
                             "{d} es una ruta demasiado larga: los archivos del componente superar\xC3\xAD" "an la "
                             "longitud que Windows admite. Elija una ruta m\xC3\xA1s corta."}},
            {"folder_parent_unsafe", {"Another account can rename a folder on the path of {d} and put a folder of "
                                      "its own in its place: choose a folder whose parents only the administrators "
                                      "can change.",
                                      "Un autre compte peut renommer un dossier sur le chemin de {d} et mettre "
                                      "\xC3\xA0 sa place un dossier \xC3\xA0 lui : choisissez un dossier dont seuls "
                                      "les administrateurs peuvent modifier les dossiers parents.",
                                      "Ein anderes Konto kann einen Ordner auf dem Pfad von {d} umbenennen und einen "
                                      "eigenen an seine Stelle setzen: w\xC3\xA4hlen Sie einen Ordner, dessen "
                                      "\xC3\xBC" "bergeordnete Ordner nur die Administratoren \xC3\xA4ndern "
                                      "k\xC3\xB6nnen.",
                                      "Un altro account pu\xC3\xB2 rinominare una cartella sul percorso di {d} e "
                                      "mettere al suo posto una cartella propria: scegliere una cartella le cui "
                                      "cartelle superiori possono essere modificate solo dagli amministratori.",
                                      "Otra cuenta puede cambiar el nombre de una carpeta de la ruta de {d} y poner "
                                      "una suya en su lugar: elija una carpeta cuyas carpetas superiores solo pueden "
                                      "cambiar los administradores."}},
            {"folder_not_empty", {"{d} already holds files that are not those of Albireo-Training: choose an empty "
                                  "folder or a new one.",
                                  "{d} contient d\xC3\xA9j\xC3\xA0 des fichiers qui ne sont pas ceux "
                                  "d'Albireo-Training : choisissez un dossier vide ou un nouveau dossier.",
                                  "{d} enth\xC3\xA4lt bereits Dateien, die nicht zu Albireo-Training geh\xC3\xB6ren: "
                                  "w\xC3\xA4hlen Sie einen leeren oder einen neuen Ordner.",
                                  "{d} contiene gi\xC3\xA0 file che non appartengono ad Albireo-Training: scegliere "
                                  "una cartella vuota o una nuova cartella.",
                                  "{d} ya contiene archivos que no son de Albireo-Training: elija una carpeta "
                                  "vac\xC3\xAD" "a o una nueva."}},
            {"folder_moved", {"The programs of the installation in place stay in {d}: an update does not move them.",
                              "Les programmes de l'installation en place restent dans {d} : une mise \xC3\xA0 jour ne "
                              "les d\xC3\xA9place pas.",
                              "Die Programme der vorhandenen Installation bleiben in {d}: eine Aktualisierung "
                              "verschiebt sie nicht.",
                              "I programmi dell'installazione in corso restano in {d}: un aggiornamento non li "
                              "sposta.", "Los programas de la instalaci\xC3\xB3n existente se quedan en {d}: una "
                              "actualizaci\xC3\xB3n no los mueve."}},
            {"space_required", {"Space the programs take: {s}", "Place que prennent les programmes : {s}",
                                "Platz der Programme: {s}", "Spazio occupato dai programmi: {s}",
                                "Espacio que ocupan los programas: {s}"}},
            {"space_available", {"Space free on the drive: {s}", "Place libre sur le disque : {s}",
                                 "Freier Platz auf dem Laufwerk: {s}", "Spazio libero sul disco: {s}",
                                 "Espacio libre en el disco: {s}"}},
            {"space_short", {"The drive has too little room for this installation.",
                             "Le disque n'a pas assez de place pour cette installation.",
                             "Das Laufwerk hat zu wenig Platz f\xC3\xBCr diese Installation.",
                             "Il disco non ha spazio sufficiente per questa installazione.",
                             "El disco no tiene espacio suficiente para esta instalaci\xC3\xB3n."}},
            {"options_title", {"Options", "Options", "Optionen", "Opzioni", "Opciones"}},
            {"opt_autostart", {"Show the icon of the component when a session opens",
                               "Afficher l'ic\xC3\xB4ne du composant \xC3\xA0 l'ouverture d'une session",
                               "Das Symbol der Komponente beim Anmelden anzeigen",
                               "Mostrare l'icona del componente all'apertura di una sessione",
                               "Mostrar el icono del componente al abrir una sesi\xC3\xB3n"}},
            {"opt_shortcut", {"Add Albireo-Training to the Start menu",
                              "Ajouter Albireo-Training au menu D\xC3\xA9marrer",
                              "Albireo-Training zum Startmen\xC3\xBC hinzuf\xC3\xBCgen",
                              "Aggiungere Albireo-Training al menu Start",
                              "A\xC3\xB1" "adir Albireo-Training al men\xC3\xBA Inicio"}},
            {"opt_take_part", {"Take part in the computation as soon as the service answers",
                               "Participer au calcul d\xC3\xA8s que le service r\xC3\xA9pond",
                               "Am Rechnen teilnehmen, sobald der Dienst antwortet",
                               "Partecipare al calcolo appena il servizio risponde",
                               "Participar en el c\xC3\xA1lculo en cuanto el servicio responda"}},
            {"opt_note", {"Left unticked, the component stays idle: the computation is turned on later, in its "
                          "window, by an administrator.",
                          "Sans cette case, le composant reste au repos : le calcul s'active plus tard, dans sa "
                          "fen\xC3\xAAtre, par un administrateur.",
                          "Ohne dieses H\xC3\xA4kchen bleibt die Komponente in Ruhe: das Rechnen wird sp\xC3\xA4ter "
                          "im Fenster von einem Administrator eingeschaltet.",
                          "Senza questa casella il componente resta in pausa: il calcolo si attiva pi\xC3\xB9 tardi, "
                          "nella sua finestra, da un amministratore.",
                          "Sin esta casilla el componente queda en reposo: el c\xC3\xA1lculo se activa m\xC3\xA1s "
                          "tarde, en su ventana, por un administrador."}},
            {"progress_title", {"Installation", "Installation", "Installation", "Installazione",
                                "Instalaci\xC3\xB3n"}},
            {"update_progress", {"Update", "Mise \xC3\xA0 jour", "Aktualisierung", "Aggiornamento",
                                 "Actualizaci\xC3\xB3n"}},
            {"uninstall_progress", {"Removal", "Suppression", "Entfernung", "Rimozione", "Eliminaci\xC3\xB3n"}},
            {"step_other_setup", {"Waiting for the end of another installation of Albireo-Training",
                                  "Attente de la fin d'une autre installation d'Albireo-Training",
                                  "Warten auf das Ende einer anderen Installation von Albireo-Training",
                                  "Attesa della fine di un'altra installazione di Albireo-Training",
                                  "Espera del final de otra instalaci\xC3\xB3n de Albireo-Training"}},
            {"step_folders", {"Preparing the folders", "Pr\xC3\xA9paration des dossiers",
                              "Die Ordner werden vorbereitet", "Preparazione delle cartelle",
                              "Preparaci\xC3\xB3n de las carpetas"}},
            {"step_stop", {"Stopping the service", "Arr\xC3\xAAt du service", "Der Dienst wird angehalten",
                           "Arresto del servizio", "Parada del servicio"}},
            {"step_copy", {"Writing the programs", "\xC3\x89" "criture des programmes",
                           "Die Programme werden geschrieben", "Scrittura dei programmi",
                           "Escritura de los programas"}},
            {"step_service", {"Registering the service", "Enregistrement du service", "Der Dienst wird eingetragen",
                              "Registrazione del servizio", "Registro del servicio"}},
            {"step_migrate", {"Bringing the local data to this version", "Mise \xC3\xA0 niveau des donn\xC3\xA9" "es "
                              "locales", "Die lokalen Daten werden angepasst", "Aggiornamento dei dati locali",
                              "Actualizaci\xC3\xB3n de los datos locales"}},
            {"step_wait", {"Waiting for the service to answer", "Attente de la r\xC3\xA9ponse du service",
                           "Warten auf die Antwort des Dienstes", "Attesa della risposta del servizio",
                           "Espera de la respuesta del servicio"}},
            {"step_register", {"Registering the component", "Enregistrement du composant",
                               "Die Komponente wird eingetragen", "Registrazione del componente",
                               "Registro del componente"}},
            {"step_roles", {"Ending the roles and purging the data",
                            "Fin des r\xC3\xB4les et purge des donn\xC3\xA9" "es",
                            "Die Rollen enden, die Daten werden gel\xC3\xB6scht",
                            "Fine dei ruoli e cancellazione dei dati", "Fin de los roles y purga de los datos"}},
            {"step_remove", {"Removing the programs", "Suppression des programmes", "Die Programme werden entfernt",
                             "Rimozione dei programmi", "Eliminaci\xC3\xB3n de los programas"}},
            {"finish_title", {"Albireo-Training is installed", "Albireo-Training est install\xC3\xA9",
                              "Albireo-Training ist eingerichtet", "Albireo-Training \xC3\xA8 installato",
                              "Albireo-Training est\xC3\xA1 instalado"}},
            {"update_done_title", {"Albireo-Training is up to date", "Albireo-Training est \xC3\xA0 jour",
                                   "Albireo-Training ist aktuell", "Albireo-Training \xC3\xA8 aggiornato",
                                   "Albireo-Training est\xC3\xA1 actualizado"}},
            {"student_given_title", {"The installation of the student is given",
                                     "L'installation de l'\xC3\xA9l\xC3\xA8ve est transmise",
                                     "Die Installation des Sch\xC3\xBClers ist \xC3\xBC" "bergeben",
                                     "L'installazione dell'allievo \xC3\xA8 consegnata",
                                     "La instalaci\xC3\xB3n del alumno est\xC3\xA1 entregada"}},
            {"student_given_text", {"The service of version {o} takes the installation of the student within a "
                                    "minute, with the computation on; the rest of the installation in place stays as "
                                    "it was.",
                                    "Le service de la version {o} prend l'installation de l'\xC3\xA9l\xC3\xA8ve dans "
                                    "la minute, le calcul activ\xC3\xA9 ; le reste de l'installation en place reste "
                                    "tel qu'il \xC3\xA9tait.",
                                    "Der Dienst der Version {o} \xC3\xBC" "bernimmt die Installation des "
                                    "Sch\xC3\xBClers innerhalb einer Minute, mit eingeschaltetem Rechnen; der Rest "
                                    "der vorhandenen Installation bleibt, wie er war.",
                                    "Il servizio della versione {o} prende l'installazione dell'allievo entro un "
                                    "minuto, con il calcolo attivo; il resto dell'installazione presente resta "
                                    "com'era.",
                                    "El servicio de la versi\xC3\xB3n {o} toma la instalaci\xC3\xB3n del alumno en "
                                    "un minuto, con el c\xC3\xA1lculo activado; el resto de la instalaci\xC3\xB3n "
                                    "presente queda como estaba."}},
            {"error_title", {"The installation did not end",
                             "L'installation n'est pas all\xC3\xA9" "e \xC3\xA0 son terme",
                             "Die Installation ist nicht zu Ende gekommen",
                             "L'installazione non \xC3\xA8 giunta al termine",
                             "La instalaci\xC3\xB3n no ha llegado a su fin"}},
            {"finish_text", {"The service is registered and answers. Its icon sits in the notification area, and its "
                             "window shows the state of the two roles, the data shared, the sessions and the "
                             "settings.",
                             "Le service est enregistr\xC3\xA9 et r\xC3\xA9pond. Son ic\xC3\xB4ne se trouve dans la "
                             "zone de notification et sa fen\xC3\xAAtre montre l'\xC3\xA9tat des deux r\xC3\xB4les, "
                             "les donn\xC3\xA9" "es partag\xC3\xA9" "es, les sessions et les r\xC3\xA9glages.",
                             "Der Dienst ist eingetragen und antwortet. Sein Symbol liegt im Infobereich, und sein "
                             "Fenster zeigt den Status der beiden Rollen, die geteilten Daten, die Sitzungen und die "
                             "Einstellungen.",
                             "Il servizio \xC3\xA8 registrato e risponde. La sua icona si trova nell'area di notifica "
                             "e la sua finestra mostra lo stato dei due ruoli, i dati condivisi, le sessioni e le "
                             "impostazioni.",
                             "El servicio est\xC3\xA1 registrado y responde. Su icono est\xC3\xA1 en el \xC3\xA1rea "
                             "de notificaci\xC3\xB3n y su ventana muestra el estado de los dos roles, los datos "
                             "compartidos, las sesiones y los ajustes."}},
            {"update_done_text", {"The programs go from {o} to {v}. The settings, the workspace and the roles of this "
                                  "computer are kept.",
                                  "Les programmes passent de {o} \xC3\xA0 {v}. Les r\xC3\xA9glages, l'espace de "
                                  "travail et les r\xC3\xB4les de ce poste sont conserv\xC3\xA9s.",
                                  "Die Programme gehen von {o} auf {v}. Die Einstellungen, der Arbeitsbereich und die "
                                  "Rollen dieses Rechners bleiben erhalten.",
                                  "I programmi passano da {o} a {v}. Le impostazioni, lo spazio di lavoro e i ruoli "
                                  "di questo computer sono conservati.",
                                  "Los programas pasan de {o} a {v}. Los ajustes, el espacio de trabajo y los roles "
                                  "de este equipo se conservan."}},
            {"error_text", {"The installation stopped: {e}", "L'installation s'est arr\xC3\xAAt\xC3\xA9" "e : {e}",
                            "Die Installation hat angehalten: {e}", "L'installazione si \xC3\xA8 fermata: {e}",
                            "La instalaci\xC3\xB3n se ha detenido: {e}"}},
            {"reverted", {"The previous version is back in place and its service runs again.",
                          "La version pr\xC3\xA9" "c\xC3\xA9" "dente est revenue en place et son service fonctionne "
                          "de nouveau.",
                          "Die vorherige Version ist wieder an ihrem Platz und ihr Dienst l\xC3\xA4uft erneut.",
                          "La versione precedente \xC3\xA8 tornata al suo posto e il suo servizio funziona di nuovo.",
                          "La versi\xC3\xB3n anterior ha vuelto a su sitio y su servicio funciona de nuevo."}},
            {"notices", {"What to know:", "\xC3\x80 savoir :", "Zu beachten:", "Da sapere:", "Para saber:"}},
            {"opt_launch", {"Open the window of the component", "Ouvrir la fen\xC3\xAAtre du composant",
                            "Das Fenster der Komponente \xC3\xB6" "ffnen", "Aprire la finestra del componente",
                            "Abrir la ventana del componente"}},
            {"uninstall_text", {"The removal ends the roles of this computer: the session of the master is dissolved "
                                "and the subscription of the student is left, the relay is told, then the service "
                                "purges the data of the component before its programs go.\n\nThe models and the "
                                "corpora of the workspace go with them. This takes a minute or two.",
                                "La suppression met fin aux r\xC3\xB4les de ce poste : la session du "
                                "ma\xC3\xAEtre est dissoute et l'abonnement de l'\xC3\xA9l\xC3\xA8ve est "
                                "quitt\xC3\xA9, le relais en est inform\xC3\xA9, puis le service purge les "
                                "donn\xC3\xA9" "es du composant avant le d\xC3\xA9part de ses programmes.\n\nLes "
                                "mod\xC3\xA8les et les corpus de l'espace de travail partent avec eux. Cela prend une "
                                "ou deux minutes.",
                                "Die Entfernung beendet die Rollen dieses Rechners: die Sitzung des Meisters wird "
                                "aufgel\xC3\xB6st und das Abonnement des Sch\xC3\xBClers verlassen, das Relais wird "
                                "benachrichtigt, dann l\xC3\xB6scht der Dienst die Daten der Komponente, bevor ihre "
                                "Programme gehen.\n\nDie Modelle und die Korpora des Arbeitsbereichs gehen mit. Das "
                                "dauert ein bis zwei Minuten.",
                                "La rimozione mette fine ai ruoli di questo computer: la sessione del maestro "
                                "\xC3\xA8 sciolta e l'abbonamento dell'allievo \xC3\xA8 lasciato, il rel\xC3\xA8 ne "
                                "\xC3\xA8 informato, poi il servizio cancella i dati del componente prima che i suoi "
                                "programmi se ne vadano.\n\nI modelli e i corpora dello spazio di lavoro se ne vanno "
                                "con loro. Ci vogliono uno o due minuti.",
                                "La eliminaci\xC3\xB3n pone fin a los roles de este equipo: la sesi\xC3\xB3n del "
                                "maestro se disuelve y la suscripci\xC3\xB3n del alumno se abandona, el rel\xC3\xA9 "
                                "queda informado y luego el servicio purga los datos del componente antes de que sus "
                                "programas se vayan.\n\nLos modelos y los corpus del espacio de trabajo se van con "
                                "ellos. Esto lleva uno o dos minutos."}},
            {"uninstall_done", {"Albireo-Training is removed.", "Albireo-Training est supprim\xC3\xA9.",
                                "Albireo-Training ist entfernt.", "Albireo-Training \xC3\xA8 rimosso.",
                                "Albireo-Training est\xC3\xA1 eliminado."}},
            {"uninstall_failed", {"The removal did not end.",
                                  "La suppression n'est pas all\xC3\xA9" "e \xC3\xA0 son terme.",
                                  "Die Entfernung ist nicht zu Ende gekommen.",
                                  "La rimozione non \xC3\xA8 giunta al termine.",
                                  "La eliminaci\xC3\xB3n no ha llegado a su fin."}},
            {"not_installed", {"Albireo-Training is not installed on this computer.",
                               "Albireo-Training n'est pas install\xC3\xA9 sur ce poste.",
                               "Albireo-Training ist auf diesem Rechner nicht eingerichtet.",
                               "Albireo-Training non \xC3\xA8 installato su questo computer.",
                               "Albireo-Training no est\xC3\xA1 instalado en este equipo."}},
            {"need_windows", {"Albireo-Training needs Windows 10 version 1903 or later, or Windows 11.",
                              "Albireo-Training demande Windows 10 version 1903 ou ult\xC3\xA9rieure, ou Windows 11.",
                              "Albireo-Training braucht Windows 10 Version 1903 oder neuer, oder Windows 11.",
                              "Albireo-Training richiede Windows 10 versione 1903 o successiva, oppure Windows 11.",
                              "Albireo-Training necesita Windows 10 versi\xC3\xB3n 1903 o posterior, o Windows 11."}},
            {"need_admin", {"The installation needs the rights of an administrator.",
                            "L'installation demande les droits d'un administrateur.",
                            "Die Installation braucht die Rechte eines Administrators.",
                            "L'installazione richiede i diritti di un amministratore.",
                            "La instalaci\xC3\xB3n necesita los derechos de un administrador."}},
            {"btn_back", {"Back", "Pr\xC3\xA9" "c\xC3\xA9" "dent", "Zur\xC3\xBC" "ck", "Indietro", "Atr\xC3\xA1s"}},
            {"btn_next", {"Next", "Suivant", "Weiter", "Avanti", "Siguiente"}},
            {"btn_install", {"Install", "Installer", "Einrichten", "Installa", "Instalar"}},
            {"btn_update", {"Update", "Mettre \xC3\xA0 jour", "Aktualisieren", "Aggiorna", "Actualizar"}},
            {"btn_uninstall", {"Remove", "Supprimer", "Entfernen", "Rimuovi", "Eliminar"}},
            {"btn_finish", {"Close", "Fermer", "Schlie\xC3\x9F" "en", "Chiudi", "Cerrar"}},
            {"btn_cancel", {"Cancel", "Annuler", "Abbrechen", "Annulla", "Cancelar"}},
            {"cancel_confirm", {"Leave the installer?", "Quitter l'installeur ?",
                                "Das Installationsprogramm verlassen?", "Uscire dall'installatore?",
                                "\xC2\xBFSalir del instalador?"}},
        };
        const auto it = texts.find(key);
        if (it == texts.end()) return widen(key);
        return widen(it->second[static_cast<size_t>(ui_language)]);
    }

    /*
        A text with its values in place: {v} the version of this installer, {o} the version installed,
        {d} a folder, {s} a size, {e} an error.
    */
    std::wstring fill(std::wstring text, const std::vector<std::pair<std::wstring, std::wstring>>& values)
    {
        for (const auto& v : values)
        {
            const std::wstring mark = L"{" + v.first + L"}";
            size_t at = text.find(mark);
            while (at != std::wstring::npos)
            {
                text.replace(at, mark.size(), v.second);
                at = text.find(mark, at + v.second.size());
            }
        }
        return text;
    }

    // ------------------------------------------------------------------------------------------
    // The drive, the registry, the shortcut and the list of the installed programs of Windows.

    std::wstring registry_text(const wchar_t* key, const wchar_t* name)
    {
        wchar_t value[1024];
        DWORD size = sizeof(value);
        if (RegGetValueW(HKEY_LOCAL_MACHINE, key, name, RRF_RT_REG_SZ | RRF_SUBKEY_WOW6464KEY, nullptr, value,
                &size) != ERROR_SUCCESS)
            return std::wstring();
        return value;
    }

    // Negative when a is older than b, positive when it is newer, zero when they are the same version.
    int compare_versions(const std::string& a, const std::string& b)
    {
        int x[3] = {0, 0, 0}, y[3] = {0, 0, 0};
        std::sscanf(a.c_str(), "%d.%d.%d", &x[0], &x[1], &x[2]);
        std::sscanf(b.c_str(), "%d.%d.%d", &y[0], &y[1], &y[2]);
        for (int i = 0; i < 3; ++i)
            if (x[i] != y[i]) return x[i] < y[i] ? -1 : 1;
        return 0;
    }

    // The space left on the drive that holds a folder, or the nearest of its parents that exists.
    unsigned long long free_space(const std::string& folder)
    {
        std::string dir = folder;
        while (!dir.empty() && !dir_exists(dir))
        {
            const std::string up = parent_path(dir);
            if (up == dir) break;
            dir = up;
        }
        ULARGE_INTEGER free = {};
        if (dir.empty() || !GetDiskFreeSpaceExW(widen(dir).c_str(), &free, nullptr, nullptr)) return 0;
        return free.QuadPart;
    }

    // The bytes the programs of the payload take once written.
    unsigned long long payload_size()
    {
        std::string error;
        const dlib::zip_archive_reader* reader = payload_reader(error);
        if (!reader) return 0;
        unsigned long long total = 0;
        for (const auto& e : reader->entries()) total += e.uncompressed_size;
        return total;
    }

    // The programs that this installer builds, which carry its version, the engines of the worker included; the loader
    // of WebView2 carries its own.
    const char* const component_programs[] = {"albireo-training-service.exe", "albireo-training-worker.exe",
        "albireo-training-engine-cpu.dll", "albireo-training-engine-cpu-avx2.dll", "albireo-training-collector.exe",
        "albireo-training.exe"};
    // The engines of the devices, which the payload carries when its build took them (D17): of this version as well.
    const char* const device_engines[] = {"engines/cuda/albireo-training-engine-cuda.dll",
        "engines/openvino/albireo-training-engine-openvino.dll"};
    // What the window needs beside the icon: the loader of WebView2 and its page.
    const char* const window_members[] = {"webview2loader.dll", "web/index.html", "web/js/app.js",
        "web/js/icons.js", "web/js/backdrop.js", "web/css/app.css", "web/img/mark.svg"};

    /*
        What makes the payload unfit, weighed before anything stops or changes: a member whose name is not one of a
        payload (common/payload.h), two members that Windows would write to one file, a file the installer writes
        itself, one of the four programs or of the two engines of the worker, the loader of WebView2 or a file of the
        page of the window missing, or a program or an engine of the component that carries another version than
        this installer.
        Empty when the payload can be copied.
    */
    std::string payload_problem()
    {
        std::string error;
        const dlib::zip_archive_reader* archive = payload_reader(error);
        if (!archive) return error;
        const dlib::zip_archive_reader& reader = *archive;
        try
        {
            std::vector<std::string> names;
            for (const auto& e : reader.entries())
            {
                std::string name = e.name;
                const bool folder = !name.empty() && name[name.size() - 1] == '/';
                if (folder) name.erase(name.size() - 1);
                if (!payload_name(name)) return "unexpected member " + e.name;
                if (folder) continue;
                std::string lower = name;
                std::transform(lower.begin(), lower.end(), lower.begin(),
                    [](char c) { return static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c); });
                if (std::find(names.begin(), names.end(), lower) != names.end()) return "member twice: " + e.name;
                // The installer writes these two files itself: the uninstaller and the list of the files.
                if (lower == "albireo-training-setup.exe" || lower == "training-files.json")
                    return "member the installer writes itself: " + e.name;
                names.push_back(lower);
                bool versioned = false;
                for (const char* program : component_programs)
                    versioned = versioned || _stricmp(name.c_str(), program) == 0;
                for (const char* engine : device_engines)
                    versioned = versioned || _stricmp(name.c_str(), engine) == 0;
                if (versioned)
                {
                    const std::string version = pe_file_version(reader.read(e.name));
                    if (compare_versions(version, ALBIREO_TRAINING_VERSION) != 0)
                        return e.name + " carries the version " + (version.empty() ? "none" : version) +
                            ", not " + ALBIREO_TRAINING_VERSION;
                }
            }
            for (const char* program : component_programs)
                if (std::find(names.begin(), names.end(), std::string(program)) == names.end())
                    return std::string("the payload lacks ") + program;
            for (const char* member : window_members)
                if (std::find(names.begin(), names.end(), std::string(member)) == names.end())
                    return std::string("the payload lacks ") + member;
        }
        catch (const std::exception& ex)
        {
            return std::string("the payload cannot be read: ") + ex.what();
        }
        return std::string();
    }

    // The length of the longest member of the payload this installer carries, 0 for the copy without payload.
    size_t longest_payload_name()
    {
        static const size_t longest = []() {
            size_t n = 0;
            std::string error;
            const dlib::zip_archive_reader* reader = payload_reader(error);
            if (reader)
                for (const auto& e : reader->entries()) n = std::max(n, e.name.size());
            return n;
        }();
        return longest;
    }

    /*
        Removes a file, or, while a program holds it, renames it under a name of its own beside it and leaves that
        name to the next start of Windows, so that its own name is free at once for a file to come; false when
        neither could be done.
    */
    bool remove_or_defer(const std::string& path)
    {
        if (remove_file(path) || !file_exists(path)) return true;
        const std::string aside = path + ".del-" + to_hex(random_bytes(4));
        const std::string held = MoveFileExW(widen(path).c_str(), widen(aside).c_str(), 0) ? aside : path;
        return MoveFileExW(widen(held).c_str(), nullptr, MOVEFILE_DELAY_UNTIL_REBOOT) != 0;
    }

    /*
        Removes what a migration of the journal of the state that ended before its report left (its program stopped at
        the end of its wait, or failed): its folder in migration and the new file, which hold copies of the rows of the
        journal that the previous version, which knows no migration, would keep.
    */
    void remove_unfinished_migrations(const std::string& state)
    {
        const std::string root = join_path(state, "migration");
        for (const std::string& name : list_dir(root))
        {
            const std::string folder = join_path(root, name);
            if (dir_exists(folder) && !file_exists(join_path(folder, "report.json")))
                remove_tree(folder);
        }
        for (const char* suffix : {".new", ".new-journal"})
            remove_or_defer(join_path(state, std::string("training.db") + suffix));
    }

    /*
        Removes the folders of a member of the payload that its removal left empty, from the deepest; a folder that
        holds anything else stays, and the folder of the programs is not among them.
    */
    void remove_emptied_folders(const std::string& dir, const std::string& name)
    {
        for (size_t at = name.rfind('/'); at != std::string::npos && at > 0; at = name.rfind('/', at - 1))
            if (!RemoveDirectoryW(widen(join_path(dir, payload_windows_path(name.substr(0, at)))).c_str()))
                return;
    }

    // Deletes the entry of h, which goes once h closes at the latest; a file marked read-only loses that mark first.
    bool delete_held(HANDLE h)
    {
        /*
            With the semantics of POSIX where Windows has them (version 1709 on), the name goes at once, a file that a
            program still holds included, and the folder that held it empties: FILE_DISPOSITION_INFO_EX, of the class
            21 (FileDispositionInfoEx), with its flags DELETE, POSIX_SEMANTICS and IGNORE_READONLY_ATTRIBUTE, which
            the headers give for those versions alone.
        */
        struct { DWORD flags; } posix = {0x1 | 0x2 | 0x10};
        if (SetFileInformationByHandle(h, static_cast<FILE_INFO_BY_HANDLE_CLASS>(21), &posix, sizeof(posix)))
            return true;
        FILE_DISPOSITION_INFO gone = {TRUE};
        if (SetFileInformationByHandle(h, FileDispositionInfo, &gone, sizeof(gone))) return true;
        if (GetLastError() != ERROR_ACCESS_DENIED) return false;
        FILE_BASIC_INFO basic = {};
        if (!GetFileInformationByHandleEx(h, FileBasicInfo, &basic, sizeof(basic)) ||
            !(basic.FileAttributes & FILE_ATTRIBUTE_READONLY))
            return false;
        basic.FileAttributes &= ~static_cast<DWORD>(FILE_ATTRIBUTE_READONLY);
        if (basic.FileAttributes == 0) basic.FileAttributes = FILE_ATTRIBUTE_NORMAL;
        // Times of zero leave the times of the entry as they are.
        basic.CreationTime.QuadPart = basic.LastAccessTime.QuadPart = basic.LastWriteTime.QuadPart =
            basic.ChangeTime.QuadPart = 0;
        return SetFileInformationByHandle(h, FileBasicInfo, &basic, sizeof(basic)) &&
            SetFileInformationByHandle(h, FileDispositionInfo, &gone, sizeof(gone));
    }

    bool remove_held(const std::wstring& path, int depth);

    // Removes what the folder of h (at path) holds, its names read first through h.
    bool remove_held_entries(HANDLE h, const std::wstring& path, int depth)
    {
        std::vector<std::wstring> names;
        std::vector<unsigned char> block(64 * 1024);
        FILE_INFO_BY_HANDLE_CLASS kind = FileIdBothDirectoryRestartInfo;
        for (;;)
        {
            if (!GetFileInformationByHandleEx(h, kind, block.data(), static_cast<DWORD>(block.size())))
            {
                if (GetLastError() != ERROR_NO_MORE_FILES) return false;
                break;
            }
            kind = FileIdBothDirectoryInfo;
            for (size_t offset = 0;;)
            {
                const FILE_ID_BOTH_DIR_INFO* e = reinterpret_cast<const FILE_ID_BOTH_DIR_INFO*>(block.data() + offset);
                const std::wstring name(e->FileName, e->FileNameLength / sizeof(wchar_t));
                if (name != L"." && name != L"..") names.push_back(name);
                if (e->NextEntryOffset == 0) break;
                offset += e->NextEntryOffset;
            }
        }
        bool ok = true;
        for (const std::wstring& name : names) ok = remove_held(path + L"\\" + name, depth + 1) && ok;
        return ok;
    }

    /*
        Removes path and what it holds through handles: each folder is held open, its renaming and its deletion
        denied to the other handles, while what it holds goes, so that no folder on the way can be replaced meanwhile;
        each entry is opened as itself, a link without what it leads to, and a link goes as a link, its target
        untouched. path is a full path with the prefix "\\?\". True when nothing is left, nothing there included.
    */
    bool remove_held(const std::wstring& path, int depth)
    {
        const HANDLE h = CreateFileW(path.c_str(), DELETE | FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES |
            FILE_WRITE_ATTRIBUTES | SYNCHRONIZE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        if (h == INVALID_HANDLE_VALUE)
        {
            const DWORD e = GetLastError();
            return e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND;
        }
        FILE_ATTRIBUTE_TAG_INFO tag = {};
        bool ok = GetFileInformationByHandleEx(h, FileAttributeTagInfo, &tag, sizeof(tag)) != FALSE;
        if (ok && (tag.FileAttributes & FILE_ATTRIBUTE_DIRECTORY) &&
            !(tag.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT))
            ok = depth < 64 && remove_held_entries(h, path, depth);
        ok = ok && delete_held(h);
        CloseHandle(h);
        return ok;
    }

    std::string known_folder_or(REFKNOWNFOLDERID id, const char* fallback)
    {
        const std::string path = known_folder(id);
        return path.empty() ? std::string(fallback) : path;
    }

    // Compares two paths as the file systems of Windows do, letters in either case.
    bool same_text(const std::wstring& a, const std::wstring& b)
    {
        return CompareStringOrdinal(a.c_str(), static_cast<int>(a.size()), b.c_str(), static_cast<int>(b.size()),
            TRUE) == CSTR_EQUAL;
    }

    // Whether path is folder or lies under it, both full paths without "\" at their end.
    bool same_or_inside(const std::wstring& path, const std::wstring& folder)
    {
        return path.size() >= folder.size() && same_text(path.substr(0, folder.size()), folder) &&
            (path.size() == folder.size() || path[folder.size()] == L'\\');
    }

    /*
        The full path of a folder, without "\" at its end, the short names of the part that exists written out in
        full (C:\PROGRA~2 is C:\ProgramData), so that two folders compare by their names.
    */
    std::wstring full_folder(const std::string& dir)
    {
        std::wstring full(32768, L'\0');
        const DWORD n = GetFullPathNameW(widen(dir).c_str(), static_cast<DWORD>(full.size()), &full[0], nullptr);
        full.resize(n > 0 && n < full.size() ? n : 0);
        if (full.empty()) full = widen(dir);
        while (full.size() > 3 && (full.back() == L'\\' || full.back() == L'/')) full.pop_back();
        for (size_t end = full.size(); end > 3;)
        {
            std::wstring longer(32768, L'\0');
            const DWORD m = GetLongPathNameW(full.substr(0, end).c_str(), &longer[0],
                static_cast<DWORD>(longer.size()));
            if (m > 0 && m < longer.size())
            {
                longer.resize(m);
                return longer + full.substr(end);
            }
            const size_t cut = full.find_last_of(L'\\', end - 1);
            if (cut == std::wstring::npos || cut < 3) break;
            end = cut;
        }
        return full;
    }

    // The folders of Windows and of the users, which no folder of the component may be or hold.
    std::vector<std::string> system_folders()
    {
        static const KNOWNFOLDERID* const ids[] = {&FOLDERID_Windows, &FOLDERID_ProgramFiles,
            &FOLDERID_ProgramFilesX86, &FOLDERID_ProgramFilesCommon, &FOLDERID_ProgramData, &FOLDERID_UserProfiles,
            &FOLDERID_Public, &FOLDERID_Profile, &FOLDERID_Desktop, &FOLDERID_Documents, &FOLDERID_Downloads,
            &FOLDERID_LocalAppData, &FOLDERID_RoamingAppData};
        std::vector<std::string> folders;
        for (const KNOWNFOLDERID* id : ids) folders.push_back(known_folder(*id));
        return folders;
    }

    // Whether folder (a full path) is a drive root, or is or holds a folder of Windows or of the users.
    bool system_or_root(const std::wstring& folder)
    {
        if (folder.size() <= 3) return true;
        for (const std::string& f : system_folders())
            if (!f.empty() && same_or_inside(full_folder(f), folder)) return true;
        return false;
    }

    // Whether folder (a full path) lies in the folder of Windows or in the folders of the users.
    bool inside_windows_or_users(const std::wstring& folder)
    {
        for (const KNOWNFOLDERID* id : {&FOLDERID_Windows, &FOLDERID_UserProfiles, &FOLDERID_Profile})
        {
            const std::string f = known_folder(*id);
            if (!f.empty() && same_or_inside(folder, full_folder(f))) return true;
        }
        return false;
    }

    // The accounts and the folders that SYSTEM and the administrators alone change (windows/admin_only.h).
    using win::trusted_account;

    /*
        Whether another account than those of trusted_account() may rename folder (a full path), or what it
        holds, and put a folder of its own in its place: as its owner, or through a right over its permissions,
        its deletion or the deletion of what it holds; a drive root, which nobody renames, counts its owner and the
        rights over its permissions and over what it holds.
    */
    bool movable_by_others(const std::wstring& folder)
    {
        const bool root = folder.size() <= 3;
        PSID owner = nullptr;
        PACL dacl = nullptr;
        PSECURITY_DESCRIPTOR sd = nullptr;
        if (GetNamedSecurityInfoW(folder.c_str(), SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION |
                DACL_SECURITY_INFORMATION, &owner, nullptr, &dacl, nullptr, &sd) != ERROR_SUCCESS)
            return true;
        // A missing list of permissions gives every right to every account.
        bool others = !dacl || !trusted_account(owner);
        const ACCESS_MASK moves = (root ? 0 : DELETE) | FILE_DELETE_CHILD | WRITE_DAC | WRITE_OWNER | GENERIC_ALL;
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
            const bool denial = h->AceType == ACCESS_DENIED_ACE_TYPE || h->AceType == ACCESS_DENIED_OBJECT_ACE_TYPE ||
                h->AceType == ACCESS_DENIED_CALLBACK_ACE_TYPE || h->AceType == ACCESS_DENIED_CALLBACK_OBJECT_ACE_TYPE;
            if (denial || (h->AceFlags & INHERIT_ONLY_ACE)) continue;
            // Every entry gives its rights after its header; the account of the entries of objects is not read,
            // and such an entry that moves the folder counts for another account.
            const ACCESS_MASK mask = reinterpret_cast<const ACCESS_ALLOWED_ACE*>(ace)->Mask;
            const bool plain = h->AceType == ACCESS_ALLOWED_ACE_TYPE || h->AceType == ACCESS_ALLOWED_CALLBACK_ACE_TYPE;
            others = (mask & moves) != 0 &&
                (!plain || !trusted_account(&reinterpret_cast<ACCESS_ALLOWED_ACE*>(ace)->SidStart));
        }
        LocalFree(sd);
        return others;
    }

    // The owner and the permissions of the folders the installation makes, as secure_folder() gives them: the
    // administrators own them whatever the policy of the owners of new objects says.
    const wchar_t* const made_folder_sddl = L"O:BAD:PAI(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;0x1200a9;;;BU)";

    // Whether the owner of an entry is one of trusted_account(); false when it cannot be read.
    bool owner_trusted(const std::string& path)
    {
        PSID owner = nullptr;
        PSECURITY_DESCRIPTOR sd = nullptr;
        if (GetNamedSecurityInfoW(widen(path).c_str(), SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION, &owner, nullptr,
                nullptr, nullptr, &sd) != ERROR_SUCCESS)
            return false;
        const bool trusted = trusted_account(owner);
        LocalFree(sd);
        return trusted;
    }

    // Whether the entry path itself, a link not followed, is a link or a junction; false when it does not exist.
    bool link_entry(const std::wstring& path)
    {
        const HANDLE h = CreateFileW(path.c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE |
            FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
            nullptr);
        if (h == INVALID_HANDLE_VALUE) return false;
        FILE_ATTRIBUTE_TAG_INFO tag = {};
        const bool link = GetFileInformationByHandleEx(h, FileAttributeTagInfo, &tag, sizeof(tag)) &&
            (tag.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT);
        CloseHandle(h);
        return link;
    }

    /*
        The first folder of the path of folder (a full path) after its drive root that is a link or a junction, the
        folder itself included; empty when none is. The folders of the component take no link on their way, whoever
        made it: a link that its owner, or the permissions it inherited, let another account point elsewhere would
        lead the installation, and the service it registers, to a folder of that account.
    */
    std::wstring link_on_path(const std::wstring& full)
    {
        for (size_t at = 3; at <= full.size(); ++at)
        {
            if (at < full.size() && full[at] != L'\\') continue;
            const std::wstring prefix = full.substr(0, at);
            if (link_entry(prefix)) return prefix;
        }
        return std::wstring();
    }

    bool claim_folder(const std::string& path, bool aside, std::string& error, std::vector<std::string>* made);

    using win::admin_only_handle;
    using win::open_entry_itself;
    using win::admin_only_entry;

    /*
        The folders of the installation held open from their check to its end, the folder itself and never a link,
        without sharing their renaming or their deletion: the folder checked is the one the installation writes in
        and the service is registered in. Released before a folder made goes again.
    */
    struct folder_holds
    {
        std::vector<HANDLE> held;
        ~folder_holds() { release(); }
        void release()
        {
            for (HANDLE h : held) CloseHandle(h);
            held.clear();
        }
        // Holds path, which must be a folder that SYSTEM and the administrators alone change (admin_only_handle()).
        bool hold(const std::string& path, std::string& error)
        {
            // The handle counts in the shares that Windows weighs: no other handle may then rename it or delete it.
            const HANDLE h = win::hold_admin_only_folder(path);
            if (h == INVALID_HANDLE_VALUE)
            {
                error = narrow(fill(tr("folder_open"), {{L"d", widen(path)}}));
                return false;
            }
            held.push_back(h);
            return true;
        }
    };

    /*
        For a new installation, a folder of the programs, of the data or of the workspace that was there before it,
        which a handle opened while other accounts could change it would keep their rights over: an empty one goes,
        through a handle of its own, so that claim_folder() makes it anew with its permissions; one that holds
        anything is taken only when SYSTEM and the administrators alone change it, the files of an earlier
        installation of the component. With aside, a folder another account makes there in the meantime is set aside
        as claim_folder() does: under ProgramData, any account may make one. True when the folder is new, made anew
        or taken.
    */
    bool made_anew_if_open(const std::string& path, bool aside, std::string& error, std::vector<std::string>* made)
    {
        if (!dir_exists(path) || (made && std::find(made->begin(), made->end(), path) != made->end())) return true;
        if (!list_dir(path).empty())
        {
            if (admin_only_entry(path)) return true;
            error = narrow(fill(tr("folder_open"), {{L"d", widen(path)}}));
            return false;
        }
        const HANDLE h = CreateFileW(widen(path).c_str(), DELETE | FILE_READ_ATTRIBUTES | SYNCHRONIZE,
            FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS |
            FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        // A program that keeps it open, as its current folder for one, keeps it there: a text of its own says so.
        const bool busy = h == INVALID_HANDLE_VALUE && GetLastError() == ERROR_SHARING_VIOLATION;
        bool gone = false;
        if (h != INVALID_HANDLE_VALUE)
        {
            FILE_ATTRIBUTE_TAG_INFO tag = {};
            gone = GetFileInformationByHandleEx(h, FileAttributeTagInfo, &tag, sizeof(tag)) &&
                (tag.FileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) ==
                    FILE_ATTRIBUTE_DIRECTORY && delete_held(h);
            CloseHandle(h);
        }
        if (!gone || dir_exists(path))
        {
            error = narrow(fill(tr(busy ? "folder_busy" : "folder_open"), {{L"d", widen(path)}}));
            return false;
        }
        return claim_folder(path, aside, error, made);
    }

    /*
        The owner of the folder path itself, a link not followed: 1 SYSTEM or the administrators, given to the
        administrators on the same handle when TrustedInstaller owns it, 0 another account or no folder, -1 an owner
        that could not be given.
    */
    int owner_of_folder(const std::string& path)
    {
        const HANDLE h = CreateFileW(widen(path).c_str(), READ_CONTROL | FILE_READ_ATTRIBUTES,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        if (h == INVALID_HANDLE_VALUE) return 0;
        FILE_ATTRIBUTE_TAG_INFO tag = {};
        PSID owner = nullptr;
        PSECURITY_DESCRIPTOR sd = nullptr;
        int answer = 0;
        if (GetFileInformationByHandleEx(h, FileAttributeTagInfo, &tag, sizeof(tag)) &&
            (tag.FileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) ==
                FILE_ATTRIBUTE_DIRECTORY &&
            GetSecurityInfo(h, SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION, &owner, nullptr, nullptr, nullptr, &sd) ==
                ERROR_SUCCESS && trusted_account(owner))
        {
            answer = 1;
            if (!IsWellKnownSid(owner, WinLocalSystemSid) && !IsWellKnownSid(owner, WinBuiltinAdministratorsSid))
            {
                // The same folder opened again by its handle, with the right to change its owner.
                const HANDLE w = ReOpenFile(h, READ_CONTROL | WRITE_OWNER | FILE_READ_ATTRIBUTES, FILE_SHARE_READ |
                    FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT);
                BYTE sid[SECURITY_MAX_SID_SIZE];
                DWORD size = sizeof(sid);
                answer = w != INVALID_HANDLE_VALUE &&
                    CreateWellKnownSid(WinBuiltinAdministratorsSid, nullptr, sid, &size) &&
                    SetSecurityInfo(w, SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION, sid, nullptr, nullptr, nullptr) ==
                        ERROR_SUCCESS ? 1 : -1;
                if (w != INVALID_HANDLE_VALUE) CloseHandle(w);
            }
        }
        if (sd) LocalFree(sd);
        CloseHandle(h);
        return answer;
    }

    /*
        Makes a folder that the installation writes in, or takes one already there that a trusted account owns, a
        link never: a folder that another account made is never taken over, since a handle its maker opened
        beforehand would keep its rights over it.
        Made by this elevated program, a new folder belongs to the administrators and has the permissions of
        secure_folder() from its creation; one the account that installs owns is given to the administrators. A
        folder, link or file of another account at that path is refused, or, with aside, renamed itself with the
        suffix ".untrusted-<random>" so that a new folder takes its place: the data folder of a new installation,
        which any user may make under ProgramData before it. Adds a folder it made to made. False, with error,
        when the folder cannot be had.
    */
    bool claim_folder(const std::string& path, bool aside, std::string& error, std::vector<std::string>* made)
    {
        for (int attempt = 0; attempt < 4; ++attempt)
        {
            const bool link = link_entry(widen(path)), folder = dir_exists(path);
            const bool present = link || folder || file_exists(path);
            const int owner = !link && folder ? owner_of_folder(path) : 0;
            if (owner == 1) return true;
            if (owner < 0)
            {
                error = "the owner of " + path + " cannot be given to the administrators";
                return false;
            }
            if (present)
            {
                if (!aside)
                {
                    error = link ? narrow(fill(tr("folder_link"), {{L"d", widen(path)}})) :
                        folder ? narrow(fill(tr("folder_foreign"), {{L"d", widen(path)}})) :
                        path + " is not a folder";
                    return false;
                }
                // The entry itself is renamed, a link without what it leads to.
                const std::string moved = path + ".untrusted-" + to_hex(random_bytes(4));
                if (!MoveFileExW(widen(path).c_str(), widen(moved).c_str(), 0))
                {
                    error = path + " belongs to another account and cannot be set aside (error " +
                        std::to_string(GetLastError()) + ")";
                    return false;
                }
                say(path + " belonged to another account: it is set aside as " + moved, true);
                continue;
            }
            PSECURITY_DESCRIPTOR sd = nullptr;
            if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(made_folder_sddl, SDDL_REVISION_1, &sd, nullptr))
            {
                error = "cannot create " + path;
                return false;
            }
            SECURITY_ATTRIBUTES sa = {sizeof(sa), sd, FALSE};
            const bool created = CreateDirectoryW(widen(path).c_str(), &sa) != 0;
            const DWORD e = GetLastError();
            LocalFree(sd);
            if (created)
            {
                if (made) made->push_back(path);
                return true;
            }
            // Made meanwhile: weighed again as a folder already there.
            if (e != ERROR_ALREADY_EXISTS)
            {
                error = "cannot create " + path + " (error " + std::to_string(e) + ")";
                return false;
            }
        }
        error = path + " is made again by another account";
        return false;
    }

    /*
        Whether a folder that exists on the path of folder (a full path), its drive root included, lets another
        account put a folder of its own in the place of the next one. The folders to come are made as
        secure_parents() makes them.
    */
    bool movable_parents(const std::wstring& folder)
    {
        if (movable_by_others(folder.substr(0, 3))) return true;
        for (size_t at = 3; at < folder.size(); ++at)
        {
            if (folder[at] != L'\\') continue;
            const std::wstring parent = folder.substr(0, at);
            if (!dir_exists(narrow(parent))) break;
            if (movable_by_others(parent)) return true;
        }
        return false;
    }

    /*
        Makes the missing parents of dir folders that only SYSTEM and the administrators change, never taking over
        one that another account made meanwhile (claim_folder()), and adds those it made to made, from the highest,
        so that an installation that fails removes them.
    */
    bool secure_parents(const std::string& dir, std::string& error, std::vector<std::string>* made = nullptr)
    {
        const std::wstring full = full_folder(dir);
        for (size_t at = 3; at < full.size(); ++at)
        {
            if (full[at] != L'\\') continue;
            const std::string parent = narrow(full.substr(0, at));
            if (dir_exists(parent)) continue;
            if (!claim_folder(parent, false, error, made)) return false;
        }
        return true;
    }

    /*
        Whether a folder can hold the programs, or the workspace when programs is false, other being the folder of
        the other kind (empty when it is the default one): a folder of a local drive named by its letter, fixed,
        whose file system keeps permissions; neither a drive root nor a folder of Windows or of the users, nor
        one that holds them; apart from the other folder and from the data folder of the component, the workspace
        alone may be the data folder itself, its default place; reached through no link nor junction;
        on a path whose folders no other account may rename to put its own in their place; and new, empty,
        or one that the component already used, owned by SYSTEM or the administrators. The service applies its
        own rule to the workspace it is given, and falls back to its data folder when it cannot.
    */
    std::wstring folder_problem(const std::string& folder, bool programs, const std::string& other)
    {
        const std::vector<std::pair<std::wstring, std::wstring>> named = {{L"d", widen(folder)}};
        const std::wstring w = widen(folder);
        if (w.size() < 3 || !iswalpha(w[0]) || w[1] != L':' || (w[2] != L'\\' && w[2] != L'/'))
            return fill(tr("folder_letter"), named);
        const std::wstring root = w.substr(0, 3);
        if (GetDriveTypeW(root.c_str()) != DRIVE_FIXED) return fill(tr("folder_fixed"), named);
        std::string file_system;
        if (!drive_keeps_permissions(folder, file_system)) return fill(tr("folder_permissions"), named);
        const std::wstring full = full_folder(folder);
        if (system_or_root(full) || inside_windows_or_users(full)) return fill(tr("folder_system"), named);
        const std::wstring data = full_folder(data_dir());
        if (programs || !same_text(full, data))
        {
            std::vector<std::wstring> apart = {data};
            if (!other.empty()) apart.push_back(full_folder(other));
            for (const std::wstring& a : apart)
                if (same_or_inside(full, a) || same_or_inside(a, full)) return fill(tr("folder_overlap"), named);
        }
        if (!link_on_path(full).empty()) return fill(tr("folder_link"), named);
        if (movable_parents(full)) return fill(tr("folder_parent_unsafe"), named);
        // The files of the payload under the folder of the programs, with the suffixes of their writing (".new" and a
        // temporary name, ".old" and a deferred one, 17 characters) and a margin, stay within the paths Windows
        // takes without the long paths that few computers allow.
        if (programs && full.size() + 1 + longest_payload_name() + 24 >= MAX_PATH)
            return fill(tr("folder_long"), named);
        const std::string path = narrow(full);
        if (!dir_exists(path)) return file_exists(path) ? fill(tr("folder_not_empty"), named) : std::wstring();
        // A folder another account made, empty or not, is never taken over (claim_folder()); the data folder, which a
        // new installation sets aside when another account made it, is weighed by the installation itself.
        const bool data_folder = !programs && same_text(full, data);
        if (!data_folder && !owner_trusted(path)) return fill(tr("folder_foreign"), named);
        if (list_dir(path).empty()) return std::wstring();
        // An installation of the component or what one left, the workspace of one, or the data folder.
        const bool ours = programs ? file_exists(join_path(path, "albireo-training-service.exe")) ||
                file_exists(join_path(path, "training-files.json"))
            : dir_exists(join_path(path, "workspace")) || same_text(full, data);
        if (!ours) return fill(tr("folder_not_empty"), named);
        if (!data_folder && !owned_by_system(final_path(path))) return fill(tr("folder_foreign"), named);
        return std::wstring();
    }

    // Whether the workspace an installation names is weighed: a new installation's, or one an update changes.
    bool workspace_to_check(const std::string& workspace, bool update)
    {
        if (workspace.empty()) return false;
        if (!update) return true;
        std::string text, kept;
        if (read_file(join_path(data_dir(), "settings.json"), text, 1 << 20))
        {
            const json settings = json::parse_or_null(text);
            if (settings.is_object() && settings["workspace"].is_string()) kept = settings["workspace"].as_string();
        }
        return kept.empty() || !same_text(full_folder(workspace), full_folder(kept));
    }

    // The shortcut of the Start menu, which every user of the computer sees.
    std::string start_menu_link()
    {
        return join_path(known_folder_or(FOLDERID_CommonPrograms,
            "C:\\ProgramData\\Microsoft\\Windows\\Start Menu\\Programs"), "Albireo-Training.lnk");
    }

    bool create_link(const std::string& link, const std::string& target, const std::wstring& args)
    {
        IShellLinkW* sl = nullptr;
        if (FAILED(CoCreateInstance(CLSID_ShellLink, nullptr, CLSCTX_INPROC_SERVER, IID_IShellLinkW,
                reinterpret_cast<void**>(&sl))))
            return false;
        const std::wstring path = widen(target);
        sl->SetPath(path.c_str());
        sl->SetArguments(args.c_str());
        sl->SetDescription(L"Albireo-Training");
        sl->SetIconLocation(path.c_str(), 0);
        const std::wstring dir = widen(parent_path(target));
        sl->SetWorkingDirectory(dir.c_str());
        IPersistFile* pf = nullptr;
        bool ok = false;
        if (SUCCEEDED(sl->QueryInterface(IID_IPersistFile, reinterpret_cast<void**>(&pf))))
        {
            ok = SUCCEEDED(pf->Save(widen(link).c_str(), TRUE));
            pf->Release();
        }
        sl->Release();
        return ok;
    }

    /*
        The entry of the list of the installed programs of Windows, which starts the uninstaller left in
        the folder of the programs. Without that copy no entry is written: an entry whose uninstaller is
        missing cannot be removed from that list by the user.
    */
    void register_uninstall(const std::string& dir, unsigned long long bytes,
        const std::string& version = ALBIREO_TRAINING_VERSION)
    {
        const std::string uninstaller = join_path(dir, "albireo-training-setup.exe");
        if (!file_exists(uninstaller)) return;
        HKEY key = nullptr;
        if (RegCreateKeyExW(HKEY_LOCAL_MACHINE,
                L"Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\Albireo-Training", 0, nullptr, 0,
                KEY_SET_VALUE | KEY_WOW64_64KEY, nullptr, &key, nullptr) != ERROR_SUCCESS)
            return;
        const auto text = [&](const wchar_t* name, const std::wstring& value) {
            RegSetValueExW(key, name, 0, REG_SZ, reinterpret_cast<const BYTE*>(value.c_str()),
                static_cast<DWORD>((value.size() + 1) * sizeof(wchar_t)));
        };
        const auto number = [&](const wchar_t* name, DWORD value) {
            RegSetValueExW(key, name, 0, REG_DWORD, reinterpret_cast<const BYTE*>(&value), sizeof(value));
        };
        const std::wstring quoted = L"\"" + widen(uninstaller) + L"\"";
        text(L"DisplayName", L"Albireo-Training");
        text(L"DisplayVersion", widen(version));
        text(L"DisplayIcon", widen(join_path(dir, "albireo-training.exe")) + L",0");
        text(L"InstallLocation", widen(dir));
        text(L"UninstallString", quoted + L" /uninstall");
        text(L"QuietUninstallString", quoted + L" /uninstall /silent");
        text(L"URLInfoAbout", widen(ALBIREO_TRAINING_DISTRIBUTION_URL));
        text(L"Comments", L"Trains small language models with other computers, based on the open source "
            L"Dlib-Transformer-extensions library");
        SYSTEMTIME now = {};
        GetSystemTime(&now);
        wchar_t date[16] = L"";
        swprintf(date, 16, L"%04u%02u%02u", static_cast<unsigned>(now.wYear),
            static_cast<unsigned>(now.wMonth), static_cast<unsigned>(now.wDay));
        text(L"InstallDate", date);
        number(L"EstimatedSize", static_cast<DWORD>(bytes / 1024));
        number(L"NoModify", 1);
        number(L"NoRepair", 1);
        unsigned major = 0, minor = 0;
        if (std::sscanf(version.c_str(), "%u.%u", &major, &minor) == 2)
        {
            number(L"VersionMajor", major);
            number(L"VersionMinor", minor);
        }
        RegCloseKey(key);
    }

    // The folder the registry records for the installation in place.
    std::string folder_in_place()
    {
        return narrow(registry_text(L"Software\\Albireo-Training", L"InstallDir"));
    }

    /*
        The version of the installation in place, empty when the component is not installed: the registry
        names it and its programs must be where it says, a registration left by a removal that could not
        empty its folders naming nothing.
    */
    std::string version_in_place()
    {
        const std::string version = narrow(registry_text(L"Software\\Albireo-Training", L"Version"));
        const std::string folder = folder_in_place();
        if (version.empty() || folder.empty() ||
            !file_exists(join_path(folder, "albireo-training-service.exe")))
            return std::string();
        return version;
    }

    /*
        The options an installation in place already has, which an update keeps: the icon of the sessions
        and the shortcut of the Start menu are read where they are written, nothing else being recorded.
    */
    options installed_options()
    {
        options current;
        current.program_dir = folder_in_place();
        std::string text;
        if (read_file(join_path(data_dir(), "settings.json"), text, 1 << 20))
        {
            const json settings = json::parse_or_null(text);
            if (settings.is_object() && settings["workspace"].is_string())
                current.workspace = settings["workspace"].as_string();
        }
        current.autostart = !registry_text(L"Software\\Microsoft\\Windows\\CurrentVersion\\Run",
            L"Albireo-Training").empty();
        current.shortcut = file_exists(start_menu_link());
        current.take_part = false;
        current.open_window = false;
        return current;
    }

    /*
        The workspace written in the settings of the component, the rest of them kept as it is: the service
        reads them when it starts, so an installation that names another folder is followed at once.  A
        settings file that cannot be read is replaced, since the service would read none either.
    */
    void write_workspace(const std::string& folder, bool take_part)
    {
        const std::string path = join_path(data_dir(), "settings.json");
        json settings = json::object();
        std::string text;
        if (read_file(path, text, 1 << 20))
        {
            const json kept = json::parse_or_null(text);
            if (kept.is_object()) settings = kept;
        }
        if (!settings.contains("enabled")) settings["enabled"] = take_part;
        settings["workspace"] = folder;
        if (!write_file_restricted(path, settings.dump()))
            say("the workspace could not be written in the settings: the component holds it in " +
                data_dir(), true);
    }

    void unregister_uninstall()
    {
        RegDeleteKeyExW(HKEY_LOCAL_MACHINE,
            L"Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\Albireo-Training", KEY_WOW64_64KEY, 0);
    }

    /*
        Whether h opens the file of the image this process runs: NtAreMappedFilesTheSame() compares the image with a
        view of h mapped as data. 1 for the same file, -1 for another one, 0 when Windows cannot tell.
    */
    int opens_running_image(HANDLE h)
    {
        typedef LONG(NTAPI * same_files_fn)(PVOID, PVOID);
        const HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
        const auto same_files = ntdll ? reinterpret_cast<same_files_fn>(reinterpret_cast<void*>(
            GetProcAddress(ntdll, "NtAreMappedFilesTheSame"))) : nullptr;
        if (!same_files)
            return 0;
        const HANDLE section = CreateFileMappingW(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!section)
            return 0;
        void* view = MapViewOfFile(section, FILE_MAP_READ, 0, 0, 0);
        CloseHandle(section);
        if (!view)
            return 0;
        const LONG status = same_files(GetModuleHandleW(nullptr), view);
        UnmapViewOfFile(view);
        if (status == 0)
            return 1;
        // STATUS_NOT_SAME_DEVICE: two different files.
        return static_cast<unsigned long>(status) == 0xC00000D4ul ? -1 : 0;
    }

    // Copies the file of this program, read through own_file, to target, which it creates or replaces.
    bool copy_own_file(const std::wstring& target, std::string& error)
    {
        if (own_file == INVALID_HANDLE_VALUE)
        {
            error = "the file of the installer is not the one that runs, or cannot be read: run the installer again "
                "from the file you downloaded";
            return false;
        }
        const HANDLE out = CreateFileW(target.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL,
            nullptr);
        if (out == INVALID_HANDLE_VALUE)
        {
            error = "cannot create the copy of the installer (error " + std::to_string(GetLastError()) + ")";
            return false;
        }
        LARGE_INTEGER start = {};
        bool done = SetFilePointerEx(own_file, start, nullptr, FILE_BEGIN) != FALSE;
        std::vector<char> buffer(1 << 20);
        while (done)
        {
            DWORD read = 0;
            if (!ReadFile(own_file, buffer.data(), static_cast<DWORD>(buffer.size()), &read, nullptr))
            {
                done = false;
                break;
            }
            if (read == 0)
                break;
            DWORD written = 0;
            done = WriteFile(out, buffer.data(), read, &written, nullptr) && written == read;
        }
        const DWORD why = done ? ERROR_SUCCESS : GetLastError();
        CloseHandle(out);
        if (!done)
        {
            DeleteFileW(target.c_str());
            error = "cannot copy the installer (error " + std::to_string(why) + ")";
            return false;
        }
        return true;
    }

    /*
        The copy of the installer that stays in the folder of the programs, without the payload it carries:
        the uninstaller. Written as the programs are, beside the file it replaces; the caller swaps the
        names. When the payload cannot be removed from the copy, the uninstaller is simply larger.
    */
    bool write_uninstaller(const std::string& target, std::string& error)
    {
        const std::wstring beside = widen(target + ".new");
        if (!copy_own_file(beside, error))
            return false;
        bool stripped = false;
        HANDLE update = BeginUpdateResourceW(beside.c_str(), FALSE);
        if (update != nullptr)
        {
            if (!UpdateResourceW(update, MAKEINTRESOURCEW(10), L"PAYLOAD",
                    MAKELANGID(LANG_NEUTRAL, SUBLANG_NEUTRAL), nullptr, 0))
                EndUpdateResourceW(update, TRUE);
            else
                stripped = EndUpdateResourceW(update, FALSE) != FALSE;
        }
        if (!stripped)
            tell("the uninstaller keeps the programs it carries: it takes the room of an installer in the "
                "folder of the programs");
        // On the disk before its rename, as every file the copy places (write_file_atomic()).
        const HANDLE h = CreateFileW(beside.c_str(), GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
            nullptr);
        const bool flushed = h != INVALID_HANDLE_VALUE && FlushFileBuffers(h);
        const DWORD why = flushed ? ERROR_SUCCESS : GetLastError();
        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
        if (!flushed)
        {
            error = "cannot write the uninstaller to the disk (error " + std::to_string(why) + ")";
            return false;
        }
        return true;
    }

    /*
        The version of the journal of the state, read in the header of its file (the user version of SQLite, four
        bytes at byte 60, big-endian): the installer opens no database. -1 when the file cannot be read.
    */
    int journal_version_of(const std::string& path)
    {
        const HANDLE h = CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) return -1;
        unsigned char head[100] = {};
        DWORD n = 0;
        const bool read = ReadFile(h, head, sizeof(head), &n, nullptr) && n == sizeof(head);
        CloseHandle(h);
        if (!read || std::memcmp(head, "SQLite format 3", 16) != 0) return -1;
        return static_cast<int>(static_cast<unsigned>(head[60]) << 24 | static_cast<unsigned>(head[61]) << 16 |
            static_cast<unsigned>(head[62]) << 8 | static_cast<unsigned>(head[63]));
    }

    /*
        The report of the migration that brought the journal of the state from the version before to the one it
        carries now, which a migration writes before it replaces the journal (migrate_journal()): its program may end
        before its last line, stopped at the end of its wait, the journal replaced. Only the folders that the migration
        made count, those named in earlier being there before it. Null when the version before is unknown, when the
        journal still carries it, or when no report says the versions.
    */
    json migration_that_replaced(const std::string& journal_path, int before, const std::set<std::string>& earlier)
    {
        const int now_version = journal_version_of(journal_path);
        if (before < 0 || now_version < 0 || now_version == before) return json();
        // A journal written before the versions carries version 0, which a migration reads as version 1.
        const long long from = before == 0 ? 1 : before;
        const std::string root = join_path(parent_path(journal_path), "migration");
        std::vector<std::string> names = list_dir(root);
        // The names of the folders sort as their times: the latest first, among those this migration made.
        std::sort(names.rbegin(), names.rend());
        for (const std::string& name : names)
        {
            std::string text;
            if (earlier.count(name) || !read_file(join_path(join_path(root, name), "report.json"), text, 1 << 20))
                continue;
            const json r = json::parse_or_null(text);
            if (r.is_object() && r["to"].as_int(-1) == now_version && r["from"].as_int(-1) == from) return r;
        }
        return json();
    }

    /*
        Puts the copy of a journal back in its place in one rename, once whole on the disk: a stop at any moment leaves
        the journal as it was or the copy whole in its place, never a file cut short. The temporary name is one that
        the service sweeps when it starts. The logs of the journal go first, which SQLite would read with the copy.
    */
    bool put_journal_back(const std::string& copy, const std::string& journal)
    {
        const std::string temp = journal + ".tmp-" + to_hex(random_bytes(4));
        bool whole = copy_file(copy, temp);
        if (whole)
        {
            // Written now, so that a service started meanwhile sweeps no copy under way (windows/leftovers.h).
            const HANDLE h = CreateFileW(widen(temp).c_str(), GENERIC_WRITE, 0, nullptr, OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL, nullptr);
            FILETIME now = {};
            GetSystemTimeAsFileTime(&now);
            whole = h != INVALID_HANDLE_VALUE && SetFileTime(h, nullptr, nullptr, &now) && FlushFileBuffers(h);
            if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
        }
        // A log of the journal that cannot go would be read with the copy: nothing is put back then.
        if (whole)
        {
            remove_file(journal + "-wal");
            remove_file(journal + "-shm");
            whole = !file_exists(journal + "-wal") && !file_exists(journal + "-shm") &&
                MoveFileExW(widen(temp).c_str(), widen(journal).c_str(),
                    MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
        }
        if (!whole)
        {
            remove_file(temp);
            return false;
        }
        // The name reaches the disk with the record of the file, written through the log of the volume.
        const HANDLE h = CreateFileW(widen(journal).c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h != INVALID_HANDLE_VALUE)
        {
            FlushFileBuffers(h);
            CloseHandle(h);
        }
        return true;
    }

    /*
        Puts back the file that an update set aside as <target>.old: a new file that a program still runs from goes
        aside first, removed at the next start of Windows. Says which file could not be put back.
    */
    bool put_back(const std::string& t)
    {
        const DWORD flags = MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH;
        if (MoveFileExW(widen(t + ".old").c_str(), widen(t).c_str(), flags)) return true;
        const std::string held = t + ".failed-" + to_hex(random_bytes(4));
        const bool aside = MoveFileExW(widen(t).c_str(), widen(held).c_str(), 0) != 0;
        if (aside && MoveFileExW(widen(t + ".old").c_str(), widen(t).c_str(), flags))
        {
            MoveFileExW(widen(held).c_str(), nullptr, MOVEFILE_DELAY_UNTIL_REBOOT);
            return true;
        }
        if (aside) MoveFileExW(widen(held).c_str(), widen(t).c_str(), 0);
        say("cannot put back " + t, true);
        return false;
    }

    /*
        Removes the files of the previous version that the files of the new one do not carry (the lists of
        training-files.json), then the folders they leave empty.
    */
    void remove_uncarried(const std::string& dir, const std::string& previous_manifest, const json& files)
    {
        const json previous = json::parse_or_null(previous_manifest);
        for (const json& old : previous["files"].elements())
        {
            const std::string name = old["name"].as_string();
            bool carried = false;
            for (const json& f : files.elements())
                carried = carried || _stricmp(f["name"].as_string().c_str(), name.c_str()) == 0;
            if (carried || !payload_name(name)) continue;
            const std::string path = join_path(dir, payload_windows_path(name));
            if (remove_file(path) || !file_exists(path)) remove_emptied_folders(dir, name);
            else remove_or_defer(path);
        }
    }

    /*
        The plan of an update in place (update-plan.json in the data folder, which SYSTEM and the administrators alone
        write), on the disk before each step it names starts, so that an update that a stop of Windows or a power loss
        cuts is settled by the next installer, whatever it installs or removes (settle_interrupted_update()), and that
        the service never runs the programs of two versions (host/service.cpp):
          - "version", "previous" and "dir": the versions and the folder of the programs;
          - "step": "stop" while the service stops, "copy" while the programs are replaced, "migrate" once they all
            are, "start" once the journal of the state came to the new version, "done" once the new service answered,
            while what the previous version left goes, and "restore" while the previous version comes back after a
            failure, with "journal_backup", the copy of the former journal, once the migration made one, and
            "journal_before" and "migrations_before", the version of the journal and the folders of the migrations
            before it, and "journal_target", the version of the journal that the new programs write;
          - "targets": the files the copy replaces or adds, in the order of the copy, the uninstaller first and the
            service last, and "existing", those of them in place before it, each one the copy replaces set aside as
            <file>.old until the update holds;
          - "folders": the folders the copy may make, the parents first;
          - "manifest": the list of the files of the previous version (training-files.json), or null;
          - "running": whether the service ran.
    */
    std::string update_plan_path() { return join_path(data_dir(), "update-plan.json"); }

    bool write_update_plan(const json& plan)
    {
        return folder_admin_only(data_dir()) && write_file_restricted(update_plan_path(), plan.dump());
    }

    // The plan goes once the update holds or the previous version came back; a plan that comes back after a power
    // loss settles again what is settled already. True when no plan is left.
    bool remove_update_plan() { return remove_file(update_plan_path()) || !file_exists(update_plan_path()); }

    // Whether path names a file or a folder below dir by plain names, without ".", "..", a stream or another separator.
    bool plain_path_under(const std::string& path, const std::string& dir)
    {
        const std::wstring w = widen(path), d = widen(dir);
        if (w.size() <= d.size() + 1 || !same_text(w.substr(0, d.size()), d) || w[d.size()] != L'\\' ||
                w.find_first_of(L"/:", d.size()) != std::wstring::npos)
            return false;
        for (size_t at = d.size() + 1; at <= w.size();)
        {
            const size_t end = std::min(w.find(L'\\', at), w.size());
            const std::wstring part = w.substr(at, end - at);
            if (part.empty() || part == L"." || part == L"..") return false;
            at = end + 1;
        }
        return true;
    }

    // Whether backup is the former journal that a migration kept, in a folder of a migration beside the journal,
    // named as migrate_journal() names it.
    bool migration_backup(const std::string& backup, const std::string& journal_path)
    {
        const std::string stamp = file_name(parent_path(backup));
        return parent_path(parent_path(backup)) == join_path(parent_path(journal_path), "migration") &&
            !stamp.empty() && stamp.find_first_not_of("0123456789abcdef-") == std::string::npos &&
            file_name(backup).compare(0, 13, "training.db.v") == 0;
    }

    // A folder without a separator at its end, as join_path() writes the paths under it (D:\Albireo for D:\Albireo\).
    std::string without_end_separator(std::string dir)
    {
        while (dir.size() > 3 && (dir.back() == '\\' || dir.back() == '/')) dir.pop_back();
        return dir;
    }

    /*
        Removes what a copy cut before its end left beside the files of the programs: <file>.new, and the
        <file>.new.tmp-<8 hexadecimal digits> that write_file_atomic() left when the cut came within it. The caller
        holds the lock of the installations, so that no copy writes them meanwhile.
    */
    void remove_unplaced(const std::vector<std::string>& targets)
    {
        std::map<std::wstring, std::vector<std::wstring>> by_folder;
        for (const std::string& t : targets)
        {
            remove_or_defer(t + ".new");
            by_folder[widen(parent_path(t))].push_back(widen(file_name(t)));
        }
        const std::wstring suffix = L".new.tmp-";
        for (const auto& folder : by_folder)
            for (const std::string& entry : list_dir(narrow(folder.first)))
            {
                const std::wstring name = widen(entry);
                if (name.size() <= suffix.size() + 8) continue;
                const size_t at = name.size() - suffix.size() - 8;
                if (!same_text(name.substr(at, suffix.size()), suffix) ||
                        name.find_first_not_of(L"0123456789abcdef", at + suffix.size()) != std::wstring::npos)
                    continue;
                const std::wstring base = name.substr(0, at);
                for (const std::wstring& f : folder.second)
                    if (same_text(base, f))
                    {
                        remove_or_defer(join_path(narrow(folder.first), entry));
                        break;
                    }
            }
    }

    /*
        Whether the installer may settle a plan in the folder of the programs, elevated: SYSTEM and the administrators
        alone change the folder, and no folder on the way to a file or a folder of the plan is a link, which would
        lead a removal or a rename elsewhere.
    */
    bool settling_folder_sound(const std::string& dir, const json& plan)
    {
        if (!folder_admin_only(dir)) return false;
        for (const char* list : {"targets", "existing", "folders"})
            for (const json& t : plan[list].elements())
            {
                const std::string path = t.as_string();
                for (size_t at = path.find('\\', dir.size() + 1); at != std::string::npos;
                        at = path.find('\\', at + 1))
                    if (is_link(path.substr(0, at))) return false;
                if (dir_exists(path) && is_link(path)) return false;
            }
        return true;
    }

    /*
        What ends an update whose new service answered: the files the previous version carried and this one does not,
        and the files the copy set aside, go; the version and the entry of the uninstallation are those of the new
        version. The step "done" is on the disk before, so that a cut in the middle ends it the same way.
    */
    void finish_update(const std::string& dir, const json& plan)
    {
        for (const json& t : plan["targets"].elements())
            remove_or_defer(t.as_string() + ".old");
        std::string current;
        const json manifest = read_file(join_path(dir, "training-files.json"), current, 16 << 20) ?
            json::parse_or_null(current) : json();
        if (plan["manifest"].is_string() && manifest["files"].is_array())
            remove_uncarried(dir, plan["manifest"].as_string(), manifest["files"]);
        const std::string version = plan["version"].as_string();
        HKEY key = nullptr;
        if (RegCreateKeyExW(HKEY_LOCAL_MACHINE, L"Software\\Albireo-Training", 0, nullptr, 0,
                KEY_SET_VALUE | KEY_WOW64_64KEY, nullptr, &key, nullptr) == ERROR_SUCCESS)
        {
            const std::wstring v = widen(version);
            RegSetValueExW(key, L"Version", 0, REG_SZ, reinterpret_cast<const BYTE*>(v.c_str()),
                static_cast<DWORD>((v.size() + 1) * sizeof(wchar_t)));
            RegCloseKey(key);
        }
        unsigned long long bytes = 0;
        for (const json& f : manifest["files"].elements())
            bytes += static_cast<unsigned long long>(f["size"].as_int(0));
        register_uninstall(dir, bytes, version);
    }

    /*
        Settles an update in place that a stop of Windows or a power loss cut, before this installer does anything
        else. Cut before its programs were all replaced, or while the previous version came back ("stop", "copy",
        "restore"), the previous version comes back, as install() brings it back, with the journal of the state when
        the plan names its copy. Cut once they were all replaced ("migrate", "start"), the new service starts, as the
        update would have started it, ten minutes at most while the journal waits for its migration, and its programs
        stay once it answers with its journal at the version they write; a service that does not brings the previous
        version back, with the journal the migration kept (0.9.0), the new programs staying when that copy is gone,
        which a new installation of their version repairs. Cut while the new version was kept ("done"), the update
        ends. Each decision is written before its first change ("done", "restore"), so that a cut of it is settled the
        same way again; the plan goes before the service of the previous version starts, which would hold its roles
        while it is there. Nothing is settled in a folder of the programs that other accounts could change. False when
        a file could not be put back or the plan cannot go: the plan stays for the next installer, after a restart of
        Windows frees the files held.
    */
    bool settle_interrupted_update()
    {
        if (!file_exists(update_plan_path())) return true;
        // A plan in a data folder that other accounts could change is no plan of an installer.
        std::string text;
        json plan = folder_admin_only(data_dir()) && read_file(update_plan_path(), text, 16 << 20) ?
            json::parse_or_null(text) : json();
        const json& p = plan;
        const std::string step_name = p["step"].as_string(), dir = without_end_separator(p["dir"].as_string());
        const std::string version = p["version"].as_string(), previous = p["previous"].as_string();
        std::string backup = p["journal_backup"].as_string();
        const std::string journal_path = join_path(join_path(data_dir(), "state"), "training.db");
        // A plan out of its form, or one of another folder than the installation in place, settles nothing.
        bool valid = p.is_object() && !dir.empty() && p["targets"].is_array() &&
            same_text(full_folder(dir), full_folder(folder_in_place())) &&
            (backup.empty() || migration_backup(backup, journal_path));
        for (const char* list : {"targets", "existing", "folders"})
            for (const json& t : p[list].elements())
                valid = valid && plain_path_under(t.as_string(), dir);
        if (!valid)
        {
            say("the plan of an interrupted update cannot be followed: " + update_plan_path() + " is removed", true);
            remove_update_plan();
            return true;
        }
        // A folder of the programs that went since holds nothing to settle: the journal stays as it is.
        if (!dir_exists(dir))
        {
            say("the update to version " + version + " was interrupted, and the folder of the programs " + dir +
                " is gone: its plan is removed" + (backup.empty() ? std::string() : ", the journal of version " +
                previous + " staying in " + backup), true);
            remove_update_plan();
            return true;
        }
        if (!settling_folder_sound(dir, p))
        {
            say("the update to version " + version + " was interrupted, and the folder of the programs " + dir +
                " can be changed by other accounts than the administrators, or leads elsewhere through a link: "
                "nothing is settled there; restore its permissions, then run the installation again (the plan of the "
                "update stays in " + update_plan_path() + ")", true);
            return false;
        }
        const bool start_again = p["running"].as_bool(true);
        std::vector<std::string> targets;
        for (const json& t : p["targets"].elements())
            targets.push_back(t.as_string());
        // The copy of the journal that a migration cut short kept, which its report names (migration_that_replaced()).
        const auto look_for_backup = [&]() {
            if (!backup.empty() || !p["journal_before"].is_number()) return;
            std::set<std::string> earlier;
            for (const json& e : p["migrations_before"].elements())
                earlier.insert(e.as_string());
            const json replaced = migration_that_replaced(journal_path,
                static_cast<int>(p["journal_before"].as_int()), earlier);
            if (replaced.is_object() && migration_backup(replaced["backup"].as_string(), journal_path))
                backup = replaced["backup"].as_string();
        };
        if (step_name == "done")
        {
            say("the update to version " + version + " was interrupted once its service answered: it ends");
            finish_update(dir, p);
            if (!remove_update_plan())
            {
                say("the plan of the update cannot be removed from " + data_dir() + ": restart Windows, then run the "
                    "installation again", true);
                return false;
            }
            return true;
        }
        if (step_name == "migrate" || step_name == "start")
        {
            if (step_name == "migrate") look_for_backup();
            /*
                A journal still under the version the new programs write is brought to it by the service as it opens
                it, which may take long; a service that answers with its journal under that version did not bring it
                there (a plan that names neither version checks nothing).
            */
            const int target = static_cast<int>(p["journal_target"].as_int(0));
            const int journal_now = journal_version_of(journal_path);
            // A plan that names no target version holds that the migration is due while the journal keeps the
            // version it had before it.
            const bool due_before = target == 0 && step_name == "migrate" && backup.empty() &&
                p["journal_before"].is_number() && journal_now == static_cast<int>(p["journal_before"].as_int()) &&
                journal_now < journal_version;
            const bool migrating = (target > 0 && journal_now < target) || due_before;
            say("the update to version " + version + " was interrupted once its programs were in place: its service "
                "starts, and version " + previous + " comes back if it does not answer");
            std::string error;
            bool answered = register_service(dir, true, error) && start_new_service(error, migrating ? 600 : 120);
            const int journal_then = journal_version_of(journal_path);
            if (answered && !service_disabled() && ((target > 0 && journal_then < target) ||
                    (due_before && journal_then == journal_now)))
            {
                // Its log tells why, read before it stops.
                const std::string tail = service_log_tail();
                suspend_recovery();
                stop_service();
                restore_recovery();
                answered = false;
                error = "the journal of the state did not come to the version of its programs";
                if (!tail.empty()) say("the end of the log of the service:\n" + tail, true);
            }
            if (answered)
            {
                plan["step"] = "done";
                if (!write_update_plan(plan))
                {
                    // The new service runs no roles while the plan can still bring the former journal back.
                    suspend_recovery();
                    stop_service();
                    restore_recovery();
                    say("the plan of the update cannot be written in " + data_dir() + ": restart Windows, then run the "
                        "installation again", true);
                    return false;
                }
                finish_update(dir, p);
                // A service that did not run before the update stops again once it answered.
                if (!start_again) stop_service();
                if (!remove_update_plan())
                {
                    say("the plan of the update cannot be removed from " + data_dir() + ": restart Windows, then run "
                        "the installation again", true);
                    return false;
                }
                if (start_again) restart_if_held();
                return true;
            }
            say("the service of version " + version + " does not answer (" + error + "): version " + previous +
                " comes back", true);
        }
        else
        {
            say("the update to version " + version + " was interrupted before its programs were all in place: "
                "version " + previous + " comes back first");
        }
        // Nothing of the component runs while its programs change.
        suspend_recovery();
        stop_service();
        for (const char* program : {"albireo-training-worker.exe", "albireo-training-collector.exe"})
            end_processes(dir, program);
        // A migration that the stopped service made as it opened the journal names its copy now.
        look_for_backup();
        /*
            Once the programs were all in place, the way back needs the copy of the former journal that the plan
            names: gone, the journal of the new version stays with its programs, and the update ends, its service
            stopped, which a new installation of that version repairs; a plan left in place would hold every later
            command.
        */
        if ((step_name == "migrate" || step_name == "start") && !backup.empty() && !file_exists(backup))
        {
            restore_recovery();
            plan["step"] = "done";
            if (!write_update_plan(plan))
            {
                say("the plan of the update cannot be written in " + data_dir() + ": restart Windows, then run the "
                    "installation again", true);
                return false;
            }
            finish_update(dir, p);
            say("the copy of the journal of version " + previous + " that the way back needs is gone (" + backup +
                "): the programs of version " + version + " stay, and their service, which did not answer, is "
                "repaired by a new installation of that version", true);
            if (!remove_update_plan())
            {
                say("the plan of the update cannot be removed from " + data_dir() + ": restart Windows, then run the "
                    "installation again", true);
                return false;
            }
            return true;
        }
        // The way back is written before it starts, with the copy of the journal it puts back.
        if (step_name != "restore" || backup != p["journal_backup"].as_string())
        {
            plan["step"] = "restore";
            if (!backup.empty()) plan["journal_backup"] = backup;
            if (!write_update_plan(plan))
            {
                restore_recovery();
                say("the plan of the update cannot be written in " + data_dir() + ": restart Windows, then run the "
                    "installation again", true);
                return false;
            }
        }
        std::set<std::string> existing;
        for (const json& e : p["existing"].elements())
            existing.insert(e.as_string());
        remove_unplaced(targets);
        bool all = true;
        // The service, placed last, comes back first: a cut of the way back leaves the service of the previous version.
        for (size_t k = targets.size(); k > 0; --k)
        {
            const std::string& target = targets[k - 1];
            if (file_exists(target + ".old"))
                all = put_back(target) && all;
            else if (!existing.count(target) && file_exists(target))
                all = remove_or_defer(target) && all;
        }
        const json& folders = p["folders"];
        for (size_t k = folders.size(); k > 0; --k)
            RemoveDirectoryW(widen(folders[k - 1].as_string()).c_str());
        const std::string manifest_path = join_path(dir, "training-files.json");
        if (p["manifest"].is_string()) write_file_atomic(manifest_path, p["manifest"].as_string());
        else remove_file(manifest_path);
        /*
            The journal of the previous version, which the migration kept, comes back with it; the plan forgets the
            copy, and the copy goes, before any service starts, so that no later settling puts it back over a journal
            that the previous version wrote since.
        */
        if (!backup.empty() && file_exists(backup))
        {
            if (put_journal_back(backup, journal_path))
            {
                plan.erase("journal_backup");
                write_update_plan(plan);
                remove_or_defer(backup);
                remove_or_defer(join_path(parent_path(backup), "export.json"));
            }
            else
            {
                say("the journal of the previous version cannot come back: copy " + backup + " to " + journal_path,
                    true);
                all = false;
            }
        }
        else if (backup.empty())
            remove_unfinished_migrations(parent_path(journal_path));
        restore_recovery();
        if (!all || !remove_update_plan())
        {
            say("the previous version could not come back whole: restart Windows, then run the installation again",
                true);
            return false;
        }
        if (start_again && !service_disabled()) start_service();
        return true;
    }

    /*
        One installation at a time: another wizard, the update that the service starts, an uninstallation. This one
        waits half an hour at most for the one under way, before it reads the version in place, which that one
        may change.
    */
    bool wait_other_setups(win::setup_lock& lock)
    {
        if (lock.acquire(0))
            return true;
        // The wizard shows the step; a silent installation says it on its console.
        step(5, tr("step_other_setup"));
        if (!report)
            say("another installation of Albireo-Training is under way: this one waits for its end, half an hour at "
                "most");
        if (lock.acquire(30 * 60 * 1000))
            return true;
        say("another installation of Albireo-Training is under way: run this one again once it ended", true);
        return false;
    }

    /*
        The file of the installation of a student, in the data folder, which only SYSTEM and the administrators change,
        and whose path takes no link: the installer, elevated, writes nowhere another account could lead it.
    */
    bool write_student_setup_file()
    {
        return dir_exists(data_dir()) && folder_admin_only(data_dir()) &&
            link_on_path(full_folder(data_dir())).empty() &&
            write_file_restricted(join_path(data_dir(), "albireo-training-student.json"), student_setup_text);
    }

    // The computation turned on, through the service, as the installation of a student asks; false when it is not.
    bool turn_computation_on()
    {
        json request = json::object(), reply;
        request["type"] = "enable";
        request["on"] = true;
        return ask_service(request, reply) && reply["ok"].as_bool(false);
    }

    int install(const options& chosen)
    {
        if (!has_payload())
        {
            say("the installer holds no programs", true);
            return 1;
        }
        // The uninstaller is copied from the file that runs (own_file): without it, nothing changes on the computer.
        if (own_file == INVALID_HANDLE_VALUE)
        {
            say("the file of the installer is not the one that runs, or cannot be read: run the installer again from "
                "the file you downloaded", true);
            return 1;
        }
        const std::string unfit = payload_problem();
        if (!unfit.empty())
        {
            say("installation: " + unfit, true);
            return 1;
        }
        win::setup_lock lock;
        if (!wait_other_setups(lock))
            return 1;
        // An update that a stop of Windows or a power loss cut is settled first: the version in place depends on it.
        if (!settle_interrupted_update())
            return 1;
        // A newer version in place is left as it is, the wizard and the silent installation alike.
        const std::string in_place = version_in_place();
        if (!in_place.empty() && compare_versions(in_place, ALBIREO_TRAINING_VERSION) > 0)
        {
            /*
                The installation its master prepared goes to the service of that version, which takes it in a minute
                once the computation is on, as an installation of a student turns it on.
            */
            if (!student_setup_text.empty())
            {
                if (!write_student_setup_file())
                {
                    say("Albireo-Training " + in_place + " is newer than this installer, and the file of the "
                        "installation of the student cannot be written in " + data_dir(), true);
                    return 1;
                }
                if (!turn_computation_on())
                {
                    say("Albireo-Training " + in_place + " is newer than this installer: its service takes the "
                        "installation of the student once the computation is on, which it could not turn on now: "
                        "turn it on in the window of the component", true);
                    return 1;
                }
                say("Albireo-Training " + in_place + " is newer than this installer: its service takes the "
                    "installation of the student");
                return 0;
            }
            say("Albireo-Training " + in_place + " is newer than this installer: nothing is done");
            return 0;
        }
        // An update keeps the folder of the installation in place, whatever the options carry.
        const std::string dir = without_end_separator(!in_place.empty() ? folder_in_place()
            : chosen.program_dir.empty() ? install_dir() : chosen.program_dir);
        /*
            The folders are weighed before anything stops or changes: the programs of a new installation, and a
            workspace the options name, which an update checks only when it changes it, the folders in place having
            served the installation it replaces.
        */
        std::wstring problem = in_place.empty() ? folder_problem(dir, true, chosen.workspace) : std::wstring();
        if (problem.empty() && workspace_to_check(chosen.workspace, !in_place.empty()))
            problem = folder_problem(chosen.workspace, false, dir);
        if (!problem.empty())
        {
            say("installation: " + narrow(problem), true);
            return 1;
        }
        // A service that waits for its deletion would refuse its new registration once the files are copied.
        if (service_marked_for_deletion())
        {
            say("installation: the service AlbireoTraining waits for its deletion, which the next start of Windows "
                "ends: restart Windows, then run the installation again", true);
            return 1;
        }
        // The new files stay beside those they replace until the service answers: room for both, and a margin.
        const unsigned long long needed = payload_size() + (64ull << 20);
        const unsigned long long available = free_space(dir);
        if (available < needed)
        {
            say("installation: " + std::to_string(needed >> 20) + " MB are needed on the drive of " + dir + ", " +
                std::to_string(available >> 20) + " MB are free", true);
            return 1;
        }
        std::string error;
        step(20, tr("step_folders"));
        /*
            The folders the installation makes, which it removes again when it fails, the latest first: the folder
            of the programs and its parents, the data folder with the settings and the logs it writes there, the
            folder of a workspace it names and its parents; a folder that the service filled meanwhile stays. A
            folder that another account made beforehand is refused, the data folder set aside (claim_folder()).
        */
        std::vector<std::string> folders_made;
        folder_holds holds;
        const auto remove_new_folders = [&]() {
            holds.release();
            for (auto f = folders_made.rbegin(); f != folders_made.rend(); ++f)
            {
                if (same_text(full_folder(*f), full_folder(data_dir())))
                    for (const char* name : {"settings.json", "service.log", "service.log.1"})
                        remove_file(join_path(data_dir(), name));
                RemoveDirectoryW(widen(*f).c_str());
            }
        };
        /*
            The data folder of an installation in place holds its state: a folder of another account there is refused.
            For a new installation, a folder of the programs, of the data or of the workspace there before it is made
            anew when empty, and taken when it holds anything only if SYSTEM and the administrators alone change it
            (made_anew_if_open()), the data folder set aside otherwise. Each folder is held from its check to the end
            of the installation (folder_holds).
        */
        const bool fresh = in_place.empty();
        const auto data_ready = [&]() {
            if (!claim_folder(data_dir(), fresh, error, &folders_made)) return false;
            if (fresh && !admin_only_entry(data_dir()))
            {
                const std::string moved = data_dir() + ".untrusted-" + to_hex(random_bytes(4));
                if (!MoveFileExW(widen(data_dir()).c_str(), widen(moved).c_str(), 0))
                {
                    error = narrow(fill(tr("folder_open"), {{L"d", widen(data_dir())}}));
                    return false;
                }
                say(data_dir() + " could be changed by other accounts: it is set aside as " + moved, true);
                if (!claim_folder(data_dir(), false, error, &folders_made)) return false;
            }
            if (fresh && !made_anew_if_open(data_dir(), true, error, &folders_made)) return false;
            return holds.hold(data_dir(), error) && secure_folder(data_dir(), error, true);
        };
        if (!secure_parents(dir, error, &folders_made) || !claim_folder(dir, false, error, &folders_made) ||
            (fresh && !made_anew_if_open(dir, false, error, &folders_made)) || !holds.hold(dir, error) ||
            !secure_folder(dir, error, true) || !data_ready())
        {
            say("installation: " + error, true);
            remove_new_folders();
            return 1;
        }
        // The service is registered by the path of the programs and reads the data folder: neither takes a link on
        // its way, which another account could point elsewhere afterwards.
        for (const std::string& folder : {dir, data_dir()})
            if (!link_on_path(full_folder(folder)).empty())
            {
                say("installation: " + narrow(fill(tr("folder_link"), {{L"d", widen(folder)}})), true);
                remove_new_folders();
                return 1;
            }
        // Where the installation stands, for the icons of the users and for the service, until its end.
        update_progress progress(in_place);
        progress_hook = [&progress](int permille) { progress.step(permille); };
        struct unhook
        {
            ~unhook() { progress_hook = nullptr; }
        } unhooked;
        /*
            The workspace the installation names, written before the service starts: it holds the models and
            the corpora of a session, in a subfolder of its own, and the service makes it when it opens.
        */
        const auto workspace_ready = [&]() {
            if (chosen.workspace.empty()) return true;
            if (!secure_parents(chosen.workspace, error, &folders_made) ||
                    !claim_folder(chosen.workspace, false, error, &folders_made) ||
                    (fresh && !made_anew_if_open(chosen.workspace, false, error, &folders_made)) ||
                    !holds.hold(chosen.workspace, error) || !secure_folder(chosen.workspace, error, true))
                return false;
            // The service writes in it: no link on its way, as for the folders of the programs and of the data.
            if (link_on_path(full_folder(chosen.workspace)).empty()) return true;
            error = narrow(fill(tr("folder_link"), {{L"d", widen(chosen.workspace)}}));
            return false;
        };
        if (!workspace_ready())
        {
            say("installation: " + error, true);
            progress.end();
            remove_new_folders();
            return 1;
        }
        write_workspace(chosen.workspace, chosen.take_part);
        const std::string manifest_path = join_path(dir, "training-files.json");
        std::string previous_manifest;
        const bool had_manifest = read_file(manifest_path, previous_manifest, 16 << 20);
        /*
            The members of the payload in the order of their copy, the service last: while the copy runs, the service
            in place is the previous one, which keeps the installer of an update it staged, since it is newer, so that
            the menu of the icon still offers it, and which holds its roles before the programs of two versions from
            0.9.0 on (host/service.cpp), the service of 0.8.0 knowing no plan; an update that a power loss cuts is
            settled by the installer that runs next.
        */
        std::string unreadable;
        const dlib::zip_archive_reader* archive = payload_reader(unreadable);
        std::vector<std::string> members;
        if (archive)
        {
            for (int last = 0; last < 2; ++last)
                for (const auto& e : archive->entries())
                    if ((e.name == "albireo-training-service.exe") == (last == 1)) members.push_back(e.name);
        }
        if (!archive)
        {
            say("installation: " + unreadable, true);
            progress.end();
            remove_new_folders();
            return 1;
        }
        // The uninstaller: this installer without its payload, unless this copy runs from that folder already.
        const std::string uninstaller = join_path(dir, "albireo-training-setup.exe");
        const bool write_own_uninstaller = _wcsicmp(widen(executable_path()).c_str(), widen(uninstaller).c_str()) != 0;
        /*
            The plan of an update in place, on the disk before the service stops (update-plan.json): the files the copy
            replaces or adds, those in place before it, and the folders it may make. A file that an earlier update set
            aside and that a program held until now goes first: each <file>.old the copy finds is then one it made.
        */
        json plan;
        // The files the copy writes, in its order: the uninstaller first, the service last.
        std::vector<std::string> copy_targets;
        if (write_own_uninstaller) copy_targets.push_back(uninstaller);
        for (const std::string& name : members)
            if (name.empty() || name[name.size() - 1] != '/')
                copy_targets.push_back(join_path(dir, payload_windows_path(name)));
        if (!in_place.empty())
        {
            json targets = json::array(), existing = json::array(), folders = json::array();
            std::set<std::string> seen;
            const auto add = [&](const std::string& target) {
                targets.push_back(target);
                if (file_exists(target)) existing.push_back(target);
            };
            if (write_own_uninstaller) add(uninstaller);
            for (const std::string& name : members)
            {
                const bool folder = !name.empty() && name[name.size() - 1] == '/';
                const std::string file = folder ? name.substr(0, name.size() - 1) : name;
                for (size_t at = file.find('/'); at != std::string::npos; at = file.find('/', at + 1))
                {
                    const std::string f = join_path(dir, payload_windows_path(file.substr(0, at)));
                    if (seen.insert(f).second && !dir_exists(f)) folders.push_back(f);
                }
                if (folder)
                {
                    const std::string f = join_path(dir, payload_windows_path(file));
                    if (seen.insert(f).second && !dir_exists(f)) folders.push_back(f);
                    continue;
                }
                add(join_path(dir, payload_windows_path(name)));
            }
            // What a copy cut before its end left goes first (the lock of the installations is held).
            remove_unplaced(copy_targets);
            for (const json& t : targets.elements())
            {
                const std::string old = t.as_string() + ".old";
                if (file_exists(old) && (!remove_or_defer(old) || file_exists(old)))
                {
                    say("installation: " + old + ", which an earlier update set aside, is still held: restart "
                        "Windows, then run the installation again", true);
                    progress.end();
                    remove_new_folders();
                    return 1;
                }
            }
            plan["version"] = ALBIREO_TRAINING_VERSION;
            plan["previous"] = in_place;
            plan["dir"] = dir;
            plan["step"] = "stop";
            plan["targets"] = targets;
            plan["existing"] = existing;
            plan["folders"] = folders;
            plan["manifest"] = had_manifest ? json(previous_manifest) : json();
            plan["running"] = service_running();
            if (!write_update_plan(plan))
            {
                say("installation: the plan of the update cannot be written in " + data_dir(), true);
                progress.end();
                remove_new_folders();
                return 1;
            }
        }
        step(60, tr("step_stop"));
        // No restart of the service manager comes in the middle of the copy; the registration sets them again.
        suspend_recovery();
        const bool was_running = stop_service();
        // The worker and the collector end with the service: one that outlived it goes now. The icons and the
        // windows of the sessions run on: each file they hold is written beside the one it replaces, and the window
        // of a program an update replaced gives its place to the new one once the service of that version answers.
        for (const char* program : {"albireo-training-worker.exe", "albireo-training-collector.exe"})
            end_processes(dir, program);
        /*
            The plan steps forward on the disk before what its step names starts. The copy and the migration wait for
            their step: written over a plan left at the step before, they would be settled the wrong way.
        */
        const auto plan_step = [&](const char* name) {
            if (!plan.is_object()) return true;
            plan["step"] = name;
            if (write_update_plan(plan)) return true;
            say("the plan of the update cannot be written in " + data_dir(), true);
            return false;
        };
        /*
            A way back whose step the plan cannot take is left to the next installer, which settles the plan at the step
            it names (settle_interrupted_update()): undone without it, a cut of the way back would be settled as the
            step before it says.
        */
        const auto left_to_next_installer = [&]() {
            say("nothing is undone now: restart Windows, then run the installation again, which settles the update",
                true);
            progress.end();
            restore_recovery();
            return 1;
        };
        if (plan.is_object()) plan["running"] = was_running;
        if (!plan_step("copy"))
        {
            progress.end();
            remove_new_folders();
            restore_recovery();
            remove_update_plan();
            if (was_running) start_service();
            return 1;
        }
        std::vector<std::string> written, kept, made;
        json files = json::array();
        /*
            Puts back the files set aside, removes the new ones and the folders the copy made, and the list of the
            files with them; says which could not be put back. A new file that a program still runs from goes aside
            first, removed at the next start of Windows. The service, placed last, comes back first: a cut of the way
            back leaves the service of the previous version, which holds its roles before the programs of two
            versions until an installer settles the plan.
        */
        const auto restore = [&]() {
            bool all = true;
            for (auto t = kept.rbegin(); t != kept.rend(); ++t)
                all = put_back(*t) && all;
            for (auto t = written.rbegin(); t != written.rend(); ++t)
                if (std::find(kept.begin(), kept.end(), *t) == kept.end())
                    remove_or_defer(*t);
            remove_unplaced(copy_targets);
            for (auto f = made.rbegin(); f != made.rend(); ++f)
                RemoveDirectoryW(widen(*f).c_str());
            if (had_manifest) write_file_atomic(manifest_path, previous_manifest);
            else remove_file(manifest_path);
            return all;
        };
        // Puts a file in place beside the one it replaces, which stays aside until the end.
        const auto place = [&](const std::string& target) {
            if (file_exists(target))
            {
                // A file an earlier update set aside, which a program of another session may still hold.
                remove_or_defer(target + ".old");
                if (!MoveFileExW(widen(target).c_str(), widen(target + ".old").c_str(),
                        MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
                    throw std::runtime_error("cannot set aside " + target);
                kept.push_back(target);
            }
            if (!MoveFileExW(widen(target + ".new").c_str(), widen(target).c_str(),
                    MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
                throw std::runtime_error("cannot install " + target);
            written.push_back(target);
        };
        step(100, tr("step_copy"));
        try
        {
            /*
                The uninstaller first: this installer without its payload, which the list of the installed programs of
                Windows starts, and whose writing takes long; the service of the previous version stays in place
                meanwhile. The copy that already uninstalls from that folder writes nothing over itself.
            */
            const std::string target = uninstaller;
            if (write_own_uninstaller)
            {
                detail(100, widen(file_name(target)));
                std::string why;
                if (!write_uninstaller(target, why)) throw std::runtime_error(why);
                place(target);
            }
            const dlib::zip_archive_reader& reader = *archive;
            const size_t count = members.size();
            size_t done = 0;
            for (const std::string& name : members)
            {
                ++done;
                // A folder of the payload is made with the first file it holds.
                if (!name.empty() && name[name.size() - 1] == '/' && payload_name(name.substr(0, name.size() - 1)))
                    continue;
                if (!payload_name(name))
                    throw std::runtime_error("unexpected member " + name);
                detail(100 + static_cast<int>(600 * done / (count ? count : 1)), widen(name));
                const std::string data = reader.read(name);
                const std::string target = join_path(dir, payload_windows_path(name));
                // The subfolders inherit the permissions of the folder of the programs; one reached through a link
                // takes no file.
                for (size_t at = name.find('/'); at != std::string::npos; at = name.find('/', at + 1))
                {
                    const std::string folder = join_path(dir, payload_windows_path(name.substr(0, at)));
                    if (is_link(folder))
                        throw std::runtime_error(folder + " is a link");
                    if (dir_exists(folder)) continue;
                    if (!CreateDirectoryW(widen(folder).c_str(), nullptr))
                        throw std::runtime_error("cannot create " + folder);
                    made.push_back(folder);
                }
                if (!write_file_atomic(target + ".new", data))
                    throw std::runtime_error("cannot write " + target);
                place(target);
                json f = json::object();
                f["name"] = name;
                f["size"] = static_cast<unsigned long long>(data.size());
                f["sha256"] = sha256_hex(data);
                files.push_back(f);
            }
            // The uninstaller listed in every case, the copy that runs from that folder too, which stays one.
            std::string copy;
            json f = json::object();
            f["name"] = std::string("albireo-training-setup.exe");
            f["size"] = static_cast<unsigned long long>(read_file(target, copy, 256 << 20) ? copy.size() : 0);
            f["sha256"] = sha256_hex(copy);
            files.push_back(f);
        }
        catch (const std::exception& ex)
        {
            say(std::string("installation: ") + ex.what(), true);
            if (!plan_step("restore")) return left_to_next_installer();
            const bool restored = restore();
            progress.end();
            remove_new_folders();
            restore_recovery();
            // The plan goes before the service starts, which would hold its roles while it is there.
            if (restored) remove_update_plan();
            if (was_running) start_service();
            return 1;
        }
        json manifest = json::object();
        manifest["version"] = ALBIREO_TRAINING_VERSION;
        manifest["files"] = files;
        write_file_atomic(manifest_path, manifest.dump());
        /*
            The programs are all in place: a cut from now on starts their service, once the plan says so, and keeps
            them if it answers. The plan holds the version of the journal and the folders of the migrations before the
            migration, from which a settling finds the copy of the journal that a migration cut short kept.
        */
        const std::string journal_path = join_path(join_path(data_dir(), "state"), "training.db");
        const bool migrates = !in_place.empty() && file_exists(journal_path);
        const int journal_before = migrates ? journal_version_of(journal_path) : 0;
        std::set<std::string> earlier;
        if (migrates)
            for (const std::string& name : list_dir(join_path(parent_path(journal_path), "migration")))
                earlier.insert(name);
        if (plan.is_object() && migrates)
        {
            plan["journal_before"] = static_cast<long long>(journal_before);
            plan["journal_target"] = static_cast<long long>(journal_version);
            json listed = json::array();
            for (const std::string& name : earlier)
                listed.push_back(name);
            plan["migrations_before"] = listed;
        }
        if (!plan_step("migrate"))
        {
            if (!plan_step("restore")) return left_to_next_installer();
            const bool restored = restore();
            progress.end();
            remove_new_folders();
            restore_recovery();
            if (restored) remove_update_plan();
            if (was_running) start_service();
            return 1;
        }
        /*
            An update brings the journal of the state to the version of the new service before it starts, through that
            service (--migrate-state, migrate_journal()): the export of the former journal, the former file and the
            report stay in the folder migration of the state. A migration that fails leaves the former journal as it
            was, and the previous version comes back; one whose service then does not answer gives the former journal
            back with the previous version.
        */
        std::string journal_backup;
        if (migrates)
        {
            step(720, tr("step_migrate"));
            std::string output;
            const int code = run_process(join_path(dir, "albireo-training-service.exe"), {"--migrate-state"}, &output,
                600000);
            // The report is the last line the service wrote.
            std::string last;
            for (size_t at = 0; at < output.size();)
            {
                const size_t end = std::min(output.find('\n', at), output.size());
                std::string l = output.substr(at, end - at);
                if (!l.empty() && l.back() == '\r') l.pop_back();
                if (!l.empty()) last = l;
                at = end + 1;
            }
            json migrated = json::parse_or_null(last);
            if (code != 0 || !migrated.is_object() || migrated.contains("error"))
            {
                /*
                    A migration that replaced the journal before its program ended wrote its report first: the journal
                    carries the version of the new service, whose report the folder of the migration keeps.
                */
                const json replaced = migration_that_replaced(journal_path, journal_before, earlier);
                if (replaced.is_object())
                {
                    say("the migration of the local data ended without its last line: the journal carries version " +
                        std::to_string(replaced["to"].as_int()) + ", as the report in " +
                        replaced["folder"].as_string() + " says", true);
                    migrated = replaced;
                }
                else
                {
                    say("the local data cannot come to this version (" + (migrated["error"].as_string().empty() ?
                        std::string("the migration did not end") : migrated["error"].as_string()) + "): the previous "
                        "version comes back", true);
                    if (!plan_step("restore")) return left_to_next_installer();
                    remove_unfinished_migrations(parent_path(journal_path));
                    const bool restored = restore();
                    progress.end();
                    remove_new_folders();
                    restore_recovery();
                    if (restored) remove_update_plan();
                    if (was_running) start_service();
                    return 1;
                }
            }
            if (migrated["from"].as_int() != migrated["to"].as_int())
            {
                long long written = 0, refused = 0;
                for (const auto& t : migrated["tables"].items())
                {
                    written += t.second["written"].as_int();
                    refused += t.second["refused"].as_int();
                }
                // The former file the migration kept, which the previous version takes back if the new service does
                // not answer: in a folder of a migration beside the journal, named as migrate_journal() names it.
                const std::string backup = migrated["backup"].as_string();
                if (migration_backup(backup, journal_path))
                    journal_backup = backup;
                say("the local data came from version " + std::to_string(migrated["from"].as_int()) + " to version " +
                    std::to_string(migrated["to"].as_int()) + ": " + std::to_string(written) + " rows kept, " +
                    std::to_string(refused) + " refused; the export and its report stay in " +
                    migrated["folder"].as_string(), refused > 0 || !migrated["notes"].empty());
                if (migrated["partial"].as_bool(false))
                    say("rows of the local data could not be read: what remained readable is kept, as the report in " +
                        migrated["folder"].as_string() + " says", true);
                size_t said = 0;
                for (const json& n : migrated["notes"].elements())
                    if (said++ < 5)
                        say("not kept: " + n.as_string(), true);
            }
        }
        if (plan.is_object() && !journal_backup.empty()) plan["journal_backup"] = journal_backup;
        plan_step("start");
        step(730, tr("step_service"));
        const bool started = register_service(dir, !in_place.empty(), error) && start_new_service(error);
        if (!started)
        {
            say("the service does not answer: " + error, true);
            suspend_recovery();
            stop_service();
            if (!plan_step("restore")) return left_to_next_installer();
            bool restored = restore();
            /*
                The journal of the previous version comes back with it, as the migration kept it, in one rename once
                whole; the copies of its rows go then, since the previous version would keep them past its purges.
            */
            if (!journal_backup.empty())
            {
                if (!put_journal_back(journal_backup, journal_path))
                {
                    say("the journal of the previous version cannot come back: copy " + journal_backup + " to " +
                        journal_path, true);
                    restored = false;
                }
                else
                {
                    // The plan forgets the copy, and the copy goes, before any service starts (as the settling does).
                    if (plan.is_object())
                    {
                        plan.erase("journal_backup");
                        write_update_plan(plan);
                    }
                    remove_or_defer(journal_backup);
                    remove_or_defer(join_path(parent_path(journal_backup), "export.json"));
                }
            }
            if (!in_place.empty())
            {
                // The previous version comes back, its service as it was, once the plan went.
                say("the previous version comes back", true);
                std::string again;
                register_service(dir, true, again);
                if (restored) remove_update_plan();
                if (was_running) start_service();
                return restored ? 3 : 1;
            }
            // A new installation leaves nothing: its service and the folders it made go.
            remove_service();
            progress.end();
            remove_new_folders();
            return 1;
        }
        /*
            The new service answers: the update holds from now on, which the plan says before anything of the previous
            version goes, so that a cut from here ends it (settle_interrupted_update()). A plan that cannot say it
            keeps what the previous version left, for the next installer.
        */
        if (!plan_step("done"))
        {
            // The new service runs no roles while the plan can still bring the former journal back.
            suspend_recovery();
            stop_service();
            restore_recovery();
            progress.end();
            say("the update holds, and its end waits for the next installation: restart Windows, then run the "
                "installation again", true);
            return 1;
        }
        // The files of the previous version that this one does not carry go, then the folders they leave empty.
        if (had_manifest) remove_uncarried(dir, previous_manifest, files);
        step(900, tr("step_register"));
        for (const auto& t : kept) remove_or_defer(t + ".old");
        set_run_key(dir, chosen.autostart);
        if (chosen.shortcut)
            create_link(start_menu_link(), join_path(dir, "albireo-training.exe"), L"--open");
        else
            remove_file(start_menu_link());
        HKEY key = nullptr;
        if (RegCreateKeyExW(HKEY_LOCAL_MACHINE, L"Software\\Albireo-Training", 0, nullptr, 0,
                KEY_SET_VALUE | KEY_WOW64_64KEY, nullptr, &key, nullptr) == ERROR_SUCCESS)
        {
            const std::wstring v = widen(ALBIREO_TRAINING_VERSION), d = widen(dir);
            RegSetValueExW(key, L"Version", 0, REG_SZ, reinterpret_cast<const BYTE*>(v.c_str()),
                static_cast<DWORD>((v.size() + 1) * sizeof(wchar_t)));
            RegSetValueExW(key, L"InstallDir", 0, REG_SZ, reinterpret_cast<const BYTE*>(d.c_str()),
                static_cast<DWORD>((d.size() + 1) * sizeof(wchar_t)));
            RegCloseKey(key);
        }
        register_uninstall(dir, payload_size());
        /*
            The installation its master prepared (0.14.0), written once the installation succeeded, so that no
            failure or rollback leaves it behind: the service takes it within a minute. A file that cannot be written
            is said, the steps that end the installation taken all the same, and the installer ends on a failure.
        */
        int code = 0;
        if (!student_setup_text.empty() && !write_student_setup_file())
        {
            say("installation: Albireo-Training is installed, but the file of the installation of the student cannot "
                "be written in " + data_dir() + ": run the installer again with /student", true);
            code = 1;
        }
        // The computation left to the choice of the installation; without it the component stays idle. A student its
        // master prepared whose computation stays off ends the installer on a failure, as beside a newer version.
        if (chosen.take_part && !turn_computation_on())
        {
            say("the computation could not be turned on: turn it on in the window of the component", true);
            if (!student_setup_text.empty())
                code = 1;
        }
        say(std::string("Albireo-Training ") + ALBIREO_TRAINING_VERSION + " is installed in " + dir);
        /*
            The window, which the Run key of the machine would open at the next session of the user alone:
            it opens now too, so that the component is reached without a logon. A silent installation starts
            the icon without its window.
        */
        const std::string window = join_path(dir, "albireo-training.exe");
        end_window_of_user();
        // The file set aside that the icon of the former version ran from goes now, or at the next start of Windows.
        for (const auto& t : kept)
            remove_or_defer(t + ".old");
        // The update holds: its plan goes, and a service that held its roles for it starts again without it.
        remove_update_plan();
        if (!in_place.empty()) restart_if_held();
        if (!open_window_for_user(window, chosen.open_window ? "--open" : ""))
            tell("the window of the component opens at your next logon, or now by starting " + window);
        step(1000, tr("finish_title"));
        return code;
    }

    /*
        The service that the uninstallation asks to end its roles and purge the data: when it does not answer, an
        installed service that is not disabled starts again, a stop under way waited for, as an installer starts it
        (--after-setup: no update staged installs), and answers within a minute. True when it answers; started
        receives whether this start made it run.
    */
    bool service_for_uninstall(bool& started)
    {
        started = false;
        if (service_answers(1)) return true;
        if (service_disabled()) return false;
        {
            opened_service o(SERVICE_QUERY_STATUS);
            if (!o.s.h) return false;
            for (int i = 0; i < 120; ++i)
            {
                SERVICE_STATUS st = {};
                if (!QueryServiceStatus(o.s.h, &st) || st.dwCurrentState != SERVICE_STOP_PENDING) break;
                Sleep(250);
            }
        }
        DWORD why = ERROR_SUCCESS;
        started = start_service(&why) && why != ERROR_SERVICE_ALREADY_RUNNING;
        if (!started && why != ERROR_SERVICE_ALREADY_RUNNING)
        {
            say("the service cannot start (error " + std::to_string(why) + ")", true);
            say_service_log_tail();
            return false;
        }
        return service_answers(60);
    }

    // The service that this uninstallation started, stopped again when nothing is removed: it stays as it was.
    void stop_service_started(bool started)
    {
        if (!started) return;
        const bool recovery = recovery_on();
        suspend_recovery();
        stop_service();
        if (recovery) restore_recovery();
    }

    int uninstall()
    {
        win::setup_lock lock;
        if (!wait_other_setups(lock))
            return 1;
        // An update that a stop of Windows or a power loss cut is settled first, so that the service answers.
        if (!settle_interrupted_update())
            return 1;
        // The folder the installation recorded, which is not the default one when it was chosen.
        const std::string recorded = folder_in_place();
        const std::string dir = recorded.empty() ? install_dir() : recorded;
        json request = json::object(), reply;
        request["type"] = "uninstall";
        // A service stopped before the uninstallation, from the icon or from the services of Windows, starts again.
        step(10, tr("step_wait"));
        bool started = false;
        const bool answers = service_for_uninstall(started);
        step(30, tr("step_roles"));
        bool incomplete = false, purged = false;
        // What Albireo keeps of what the generations of dialogues changed in it, told whatever came of the purge.
        const auto albireo_kept = [&] {
            if (reply["albireo_general_not_restored"].as_bool(false))
                say("Albireo did not take back the general model that a generation of dialogues replaced: choose "
                    "the general model again in Albireo", true);
            std::string roles;
            for (const json& role : reply["albireo_roles_left"].elements())
                roles += (roles.empty() ? "" : ", ") + role.as_string();
            if (!roles.empty())
                say("Albireo did not give back to the model its users chose for them the functions " + roles + ", "
                    "which a generation of dialogues moved: choose their model again in Albireo", true);
            /*
                The teachers that stay for the functions of its users, those named above or chosen in Albireo, apart
                from those Albireo kept when it was asked to remove them (0.10.0).
            */
            const long long serving = reply["albireo_teachers_chosen"].as_int(0);
            if (serving == 1)
                say("1 model that Albireo downloaded for the dialogues of a distillation stays in Albireo for a "
                    "function of its users, named above or chosen in Albireo: keep it, or remove it from its list of "
                    "models once that function has another model", true);
            else if (serving > 1)
                say(std::to_string(serving) + " models that Albireo downloaded for the dialogues of a distillation "
                    "stay in Albireo for functions of its users, named above or chosen in Albireo: keep them, or "
                    "remove them from its list of models once those functions have other models", true);
            const long long left = reply["albireo_teachers_left"].as_int(0);
            if (left == 1)
                say("1 model that Albireo downloaded for the dialogues of a distillation stays in Albireo: remove it "
                    "from its list of models", true);
            else if (left > 1)
                say(std::to_string(left) + " models that Albireo downloaded for the dialogues of a distillation stay "
                    "in Albireo: remove them from its list of models", true);
        };
        // The service answers once the roles ended and the data purged: what did not reach the relay is told. Its
        // waits end within 25 minutes (uninstall_purge()); half an hour without an answer leaves the data in place.
        if (!answers || !ask_service(request, reply, 1800))
        {
            say(service_disabled() ? "the service is disabled: its data stays in " + data_dir() :
                "the service did not answer: its data stays in " + data_dir(), true);
            incomplete = true;
        }
        else if (reply["busy"].as_bool(false))
        {
            say("another uninstallation is under way: run this one again once it ended", true);
            stop_service_started(started);
            return 1;
        }
        else if (reply.contains("error"))
        {
            albireo_kept();
            // The roles did not stop, and the service purged nothing: the service and the programs stay, so that the
            // uninstallation can run again once the roles are free.
            say("the service could not end its roles (" + reply["error"].as_string() + "): nothing is removed; run "
                "the uninstallation again", true);
            stop_service_started(started);
            return 1;
        }
        else
        {
            albireo_kept();
            const json& roles = reply["roles"];
            if (roles.is_object() && !roles["master_told"].as_bool(true))
                say("the end of the session of the master did not reach the relay: it closes at its retention", true);
            if (roles.is_object() && !roles["student_told"].as_bool(true))
                say("the end of the subscription did not reach the relay: the master removes the member after 7 "
                    "days", true);
            if (reply["pseudalis_left"].as_int(0) > 0)
            {
                say(std::to_string(reply["pseudalis_left"].as_int(0)) + " corpus of Pseudalis could not be deleted: "
                    "delete them in Pseudalis", true);
                incomplete = true;
            }
            // The errors of the roles and of the purge: the removal goes on, and says what may remain.
            if (reply.contains("roles_error"))
            {
                say("the roles ended with an error (" + reply["roles_error"].as_string() + "): the relay may not "
                    "know that they ended", true);
                incomplete = true;
            }
            if (reply.contains("purge_error"))
            {
                say("the purge of the data of the component did not end (" + reply["purge_error"].as_string() +
                    "): its state and its settings stay, and files of its workspace " +
                    reply["workspace"].as_string() + " may remain", true);
                incomplete = true;
            }
            else
                purged = true;
        }
        step(500, tr("step_stop"));
        // The icons and the windows of the sessions hold the programs they run: they end before the files go.
        end_window_of_user();
        end_processes(dir, "albireo-training.exe");
        if (!remove_service())
        {
            say("the service could not be deleted: delete the service AlbireoTraining in an elevated console with "
                "sc delete AlbireoTraining", true);
            incomplete = true;
        }
        for (const char* program : {"albireo-training-worker.exe", "albireo-training-collector.exe"})
            end_processes(dir, program);
        std::string error;
        for (const char* name : {"albireo-training-worker.exe", "albireo-training-collector.exe"})
            win::unblock_network(widen(join_path(dir, name)), error);
        win::remove_sublayer(error);
        /*
            Only folders that SYSTEM and the administrators alone change are emptied.  The registrations stay
            where the folders are left in place: the component keeps its entry in the list of the installed
            programs of Windows, so that the removal can be run again once the folders answer to SYSTEM.
        */
        if (!folder_admin_only(dir) || !folder_admin_only(data_dir()))
        {
            say("the folders of Albireo-Training can be changed by other accounts: they are left as they are", true);
            return 1;
        }
        set_run_key(dir, false);
        remove_file(start_menu_link());
        unregister_uninstall();
        step(700, tr("step_remove"));
        std::string text;
        const json manifest = read_file(join_path(dir, "training-files.json"), text, 16 << 20)
            ? json::parse_or_null(text) : json();
        // The files the installation recorded, or the programs alone when the list cannot be read.
        std::vector<std::string> names;
        for (const json& f : manifest["files"].elements()) names.push_back(f["name"].as_string());
        const bool listed = !names.empty();
        if (!listed)
        {
            names.assign(std::begin(component_programs), std::end(component_programs));
            names.push_back("albireo-training-setup.exe");
        }
        // A file still in use goes at the next start of Windows, under a name of its own, and its folders after it.
        std::vector<std::string> held;
        for (const std::string& name : names)
        {
            if (!payload_name(name)) continue;
            const std::string path = join_path(dir, payload_windows_path(name));
            if (remove_file(path) || !file_exists(path))
                remove_emptied_folders(dir, name);
            else if (remove_or_defer(path))
                held.push_back(name);
        }
        remove_file(join_path(dir, "training-files.json"));
        for (const std::string& name : held)
            for (size_t at = name.rfind('/'); at != std::string::npos && at > 0; at = name.rfind('/', at - 1))
            {
                const std::string folder = join_path(dir, payload_windows_path(name.substr(0, at)));
                if (dir_exists(folder)) MoveFileExW(widen(folder).c_str(), nullptr, MOVEFILE_DELAY_UNTIL_REBOOT);
            }
        if (!RemoveDirectoryW(widen(dir).c_str()) && !held.empty())
            MoveFileExW(widen(dir).c_str(), nullptr, MOVEFILE_DELAY_UNTIL_REBOOT);
        if (!listed && dir_exists(dir))
        {
            say("the list of the files of the installation cannot be read: " + dir + " keeps the files of the window "
                "and the licenses, which can be deleted", true);
            incomplete = true;
        }
        // The settings name the workspace of the component, which may lie outside its data folder, and the log
        // tells why the purge did not end: they stay while the data was not purged.
        if (purged)
        {
            for (const char* name : {"settings.json", "service.log", "service.log.1", "albireo-training-student.json",
                    "albireo-training-student.taking.json", "albireo-training-student.taken.json",
                    "albireo-training-student.refused.json"})
                remove_file(join_path(data_dir(), name));
            // The merged model of an export that a stop of the service cut (0.12.0), and its folder.
            const std::string exported = join_path(data_dir(), "export");
            for (const char* name : {"export-model.gguf", "export-model.gguf.part"})
                remove_file(join_path(exported, name));
            RemoveDirectoryW(widen(exported).c_str());
            /*
                The profiles of WebView2 of the windows of the administrators of the deliveries before D20, with what a
                window set aside, removed through handles without following a link (remove_held()).
            */
            std::vector<std::string> profiles = {join_path(data_dir(), "webview2")};
            for (const std::string& name : list_dir(data_dir()))
                if (name.compare(0, 15, "webview2.aside-") == 0) profiles.push_back(join_path(data_dir(), name));
            for (const std::string& profile : profiles)
            {
                std::wstring held = widen(profile);
                std::replace(held.begin(), held.end(), L'/', L'\\');
                if (!remove_held(L"\\\\?\\" + held, 0))
                {
                    say("the profiles of the window of the administrators could not be deleted: " + profile, true);
                    incomplete = true;
                }
            }
            if (file_exists(join_path(data_dir(), "settings.json")))
            {
                say("the settings could not be deleted: " + join_path(data_dir(), "settings.json"), true);
                incomplete = true;
            }
        }
        else if (!list_dir(data_dir()).empty())
            say("the state and the log stay in " + data_dir() + ", with the settings if they were saved: install "
                "Albireo-Training again and uninstall it to end the purge", true);
        RemoveDirectoryW(widen(data_dir()).c_str());
        RegDeleteKeyExW(HKEY_LOCAL_MACHINE, L"Software\\Albireo-Training", KEY_WOW64_64KEY, 0);
        step(1000, tr("uninstall_done"));
        say(incomplete ? "Albireo-Training is removed; the messages above say what may remain" :
            "Albireo-Training is removed");
        return incomplete ? 1 : 0;
    }

    /*
        The control of the service that the icon asks for with the consent of an administrator, when the
        permissions of the service do not give it to the user, as a registration made before they were set:
        /service start, stop or restart. The copy without payload that stays in the folder of the programs runs
        it too. An installation under way keeps the service as it needs it.
    */
    int control_service_command(const std::string& action)
    {
        if (action != "start" && action != "stop" && action != "restart")
        {
            say("/service takes start, stop or restart", true);
            return 1;
        }
        win::setup_lock lock;
        if (!lock.acquire(0))
        {
            say("an installation of Albireo-Training is under way: the service is left as it is", true);
            return 1;
        }
        // An update that a stop of Windows or a power loss cut is settled first: the service runs whole programs.
        if (!settle_interrupted_update())
            return 1;
        if (!opened_service(SERVICE_QUERY_STATUS).s.h)
        {
            say("the service AlbireoTraining is not installed", true);
            return 1;
        }
        if (action != "start")
        {
            // A process ended at the end of the wait would count as a failure, which the manager restarts.
            const bool recovery = recovery_on();
            suspend_recovery();
            stop_service();
            if (recovery) restore_recovery();
            for (const char* program : {"albireo-training-worker.exe", "albireo-training-collector.exe"})
                end_processes(folder_in_place(), program);
        }
        if (action == "stop") return 0;
        if (service_disabled())
        {
            say("the service is disabled: an administrator enables it in the services of Windows", true);
            return 1;
        }
        // A service that starts while an installer holds the mutex waits for its end: the mutex goes first.
        lock.release();
        opened_service o(SERVICE_START);
        if (!o.s.h || (!StartServiceW(o.s.h, 0, nullptr) && GetLastError() != ERROR_SERVICE_ALREADY_RUNNING))
        {
            say("the service cannot start (error " + std::to_string(GetLastError()) + ")", true);
            say_service_log_tail();
            return 1;
        }
        if (service_answers(60)) return 0;
        say("the service does not answer", true);
        say_service_log_tail();
        return 1;
    }

    // ------------------------------------------------------------------------------------------
    // The wizard.

    std::string resource_text(int id)
    {
        HRSRC found = FindResourceW(nullptr, MAKEINTRESOURCEW(id), RT_RCDATA);
        if (!found) return std::string();
        HGLOBAL loaded = LoadResource(nullptr, found);
        const void* p = loaded ? LockResource(loaded) : nullptr;
        return p ? std::string(static_cast<const char*>(p), SizeofResource(nullptr, found)) : std::string();
    }

    int ask(HWND owner, const std::wstring& text, UINT flags)
    {
        return MessageBoxW(owner, text.c_str(), L"Albireo-Training", flags);
    }

    enum page { P_WELCOME, P_LICENSE, P_FOLDERS, P_OPTIONS, P_PROGRESS, P_FINISH, P_UNINSTALL, P_REMOVED };

    enum
    {
        IDC_TITLE = 100, IDC_TEXT, IDC_LANG_LABEL, IDC_LANG, IDC_LICENSE, IDC_ACCEPT, IDC_DIR_LABEL, IDC_DIR,
        IDC_DIR_BROWSE, IDC_DATA_LABEL, IDC_DATA, IDC_WORK_LABEL, IDC_WORK, IDC_WORK_BROWSE, IDC_SPACE,
        IDC_FOLDER_NOTE, IDC_AUTOSTART, IDC_SHORTCUT, IDC_TAKE_PART, IDC_OPT_NOTE, IDC_STEP, IDC_PROGRESS,
        IDC_DETAIL, IDC_LAUNCH, IDC_NOTICES, IDC_BACK, IDC_NEXT, IDC_CANCEL
    };

    const UINT WM_STEP = WM_APP + 1;
    const UINT WM_DONE = WM_APP + 2;

    struct wizard_state
    {
        HWND window = nullptr;
        bool removing = false;
        page current = P_WELCOME;
        std::map<int, HWND> controls;
        std::map<HWND, ui::font_kind> fonts;
        HBITMAP side = nullptr;
        int side_w = 0, side_h = 0;
        // The work runs on a thread of its own; the window waits for its WM_DONE.
        bool working = false;
        std::thread worker;
        int result = 1;
        // An installation in place: its version and its folder, and whether it is newer than this one.
        bool update = false;
        bool newer = false;
        std::string installed;
        std::string folder;
        unsigned long long required = 0;
    } wz;

    HWND ctl(int id) { return wz.controls[id]; }

    int px(int size) { return ui::px(wz.window, size); }

    HWND add(int id, HWND control, ui::font_kind kind = ui::font_kind::normal)
    {
        wz.controls[id] = control;
        wz.fonts[control] = kind;
        SendMessageW(control, WM_SETFONT, reinterpret_cast<WPARAM>(ui::font(wz.window, kind)), TRUE);
        return control;
    }

    // The lines the installation gathered, which the last page shows under its text.
    std::wstring notices()
    {
        std::lock_guard<std::mutex> lock(report_mutex);
        std::wstring all;
        for (size_t i = 0; i < messages.size(); ++i)
        {
            // The steps of an installation that went well say nothing the last page must carry.
            if (messages[i].second == 0) continue;
            if (!all.empty()) all += L"\r\n";
            all += widen(messages[i].first);
        }
        return all;
    }

    std::wstring last_error_text()
    {
        std::lock_guard<std::mutex> lock(report_mutex);
        for (size_t i = messages.size(); i > 0; --i)
            if (messages[i - 1].second == 1) return widen(messages[i - 1].first);
        return std::wstring();
    }

    // The folder of the programs as the page holds it, the folder in place while an update runs.
    std::string chosen_programs()
    {
        return wz.update ? wz.folder : narrow(ui::text_of(ctl(IDC_DIR)));
    }

    void update_space()
    {
        const unsigned long long free = free_space(chosen_programs());
        std::wstring text = fill(tr("space_required"), {{L"s", widen(ui::format_size(wz.required))}}) + L"\n" +
            fill(tr("space_available"), {{L"s", widen(ui::format_size(free))}});
        const bool enough = free > wz.required + (64ull << 20);
        if (!enough) text += L"\n" + tr("space_short");
        ui::set_text(ctl(IDC_SPACE), text);
        ui::enable(ctl(IDC_NEXT), enough);
    }

    /*
        Whether the folders the page holds can serve, weighed by folder_problem(): the programs of a new
        installation, and a workspace that the page names, which an update checks only when it changes it.
    */
    bool folders_accepted()
    {
        const std::string programs = chosen_programs();
        const std::string work = narrow(ui::text_of(ctl(IDC_WORK)));
        std::wstring problem = wz.update ? std::wstring() : folder_problem(programs, true, work);
        if (problem.empty() && workspace_to_check(work, wz.update))
            problem = folder_problem(work, false, programs);
        if (problem.empty()) return true;
        ask(wz.window, problem, MB_OK | MB_ICONWARNING);
        return false;
    }

    void apply_texts()
    {
        SetWindowTextW(wz.window, (wz.removing ? tr("uninstall_title") : wz.update ? tr("update_title")
            : tr("setup_title")).c_str());
        ui::set_text(ctl(IDC_LANG_LABEL), tr("lbl_language"));
        ui::set_text(ctl(IDC_ACCEPT), tr("license_accept"));
        ui::set_text(ctl(IDC_DIR_LABEL), tr("folder_programs"));
        ui::set_text(ctl(IDC_DATA_LABEL), tr("folder_data"));
        ui::set_text(ctl(IDC_WORK_LABEL), tr("folder_workspace"));
        ui::set_text(ctl(IDC_DIR_BROWSE), tr("browse"));
        ui::set_text(ctl(IDC_WORK_BROWSE), tr("browse"));
        ui::set_text(ctl(IDC_FOLDER_NOTE), wz.update
            ? fill(tr("folder_moved"), {{L"d", widen(wz.folder)}}) + L"\n\n" + tr("folder_note")
            : tr("folder_note"));
        ui::set_text(ctl(IDC_AUTOSTART), tr("opt_autostart"));
        ui::set_text(ctl(IDC_SHORTCUT), tr("opt_shortcut"));
        ui::set_text(ctl(IDC_TAKE_PART), tr("opt_take_part"));
        ui::set_text(ctl(IDC_OPT_NOTE), tr("opt_note"));
        ui::set_text(ctl(IDC_LAUNCH), tr("opt_launch"));
        ui::set_text(ctl(IDC_BACK), tr("btn_back"));
        ui::set_text(ctl(IDC_CANCEL), tr("btn_cancel"));
    }

    // The title and the text of a page, with the versions and the folders they name.
    void page_words(page which, std::wstring& title, std::wstring& text)
    {
        const std::vector<std::pair<std::wstring, std::wstring>> values = {
            {L"v", widen(ALBIREO_TRAINING_VERSION)}, {L"o", widen(wz.installed)}, {L"d", widen(wz.folder)}};
        switch (which)
        {
        case P_WELCOME:
            title = wz.update ? tr("update_title") : tr("welcome_title");
            text = fill(wz.newer ? tr(student_setup_text.empty() ? "newer_installed" : "newer_student") :
                wz.update ? tr("update_text") : tr("welcome_text"), values);
            break;
        case P_LICENSE:
            title = tr("license_title");
            break;
        case P_FOLDERS:
            title = tr("folder_title");
            break;
        case P_OPTIONS:
            title = tr("options_title");
            break;
        case P_PROGRESS:
            title = wz.removing ? tr("uninstall_progress") : wz.update && !wz.newer ? tr("update_progress")
                : tr("progress_title");
            break;
        case P_FINISH:
            if (wz.result == 0 && wz.newer)
            {
                // The installation of a student given to the service of a newer version in place (0.14.0).
                title = tr("student_given_title");
                text = fill(tr("student_given_text"), values);
            }
            else if (wz.result == 0)
            {
                title = wz.update ? tr("update_done_title") : tr("finish_title");
                text = wz.update ? fill(tr("update_done_text"), values) : tr("finish_text");
            }
            else
            {
                title = tr("error_title");
                text = fill(tr("error_text"), {{L"e", last_error_text()}});
                // The update that could not start its service left the previous one in place.
                if (wz.result == 3) text += L"\n\n" + tr("reverted");
            }
            break;
        case P_UNINSTALL:
            title = tr("uninstall_title");
            text = tr("uninstall_text");
            break;
        case P_REMOVED:
            title = tr("uninstall_title");
            text = wz.result == 0 ? tr("uninstall_done") : tr("uninstall_failed");
            break;
        }
    }

    void show_page(page which)
    {
        wz.current = which;
        static const int every[] = {IDC_TEXT, IDC_LANG_LABEL, IDC_LANG, IDC_LICENSE, IDC_ACCEPT, IDC_DIR_LABEL,
            IDC_DIR, IDC_DIR_BROWSE, IDC_DATA_LABEL, IDC_DATA, IDC_WORK_LABEL, IDC_WORK, IDC_WORK_BROWSE,
            IDC_SPACE, IDC_FOLDER_NOTE, IDC_AUTOSTART, IDC_SHORTCUT, IDC_TAKE_PART, IDC_OPT_NOTE, IDC_STEP,
            IDC_PROGRESS, IDC_DETAIL, IDC_LAUNCH, IDC_NOTICES};
        std::vector<int> shown;
        std::wstring title, text;
        page_words(which, title, text);
        switch (which)
        {
        case P_WELCOME: shown = {IDC_TEXT, IDC_LANG_LABEL, IDC_LANG}; break;
        case P_LICENSE: shown = {IDC_LICENSE, IDC_ACCEPT}; break;
        case P_FOLDERS:
            shown = {IDC_DIR_LABEL, IDC_DIR, IDC_DIR_BROWSE, IDC_DATA_LABEL, IDC_DATA, IDC_WORK_LABEL,
                IDC_WORK, IDC_WORK_BROWSE, IDC_SPACE, IDC_FOLDER_NOTE};
            break;
        case P_OPTIONS: shown = {IDC_AUTOSTART, IDC_SHORTCUT, IDC_TAKE_PART, IDC_OPT_NOTE}; break;
        case P_PROGRESS: shown = {IDC_STEP, IDC_PROGRESS, IDC_DETAIL}; break;
        case P_FINISH:
        case P_REMOVED:
        {
            shown = {IDC_TEXT};
            if (which == P_FINISH && wz.result == 0) shown.push_back(IDC_LAUNCH);
            // What the installation said, under the line that announces it.
            const std::wstring lines = notices();
            ui::set_text(ctl(IDC_NOTICES), lines.empty() ? std::wstring() : tr("notices") + L"\r\n" + lines);
            if (!lines.empty()) shown.push_back(IDC_NOTICES);
            break;
        }
        case P_UNINSTALL: shown = {IDC_TEXT}; break;
        }
        ui::set_text(ctl(IDC_TITLE), title);
        ui::set_text(ctl(IDC_TEXT), text);
        for (int id : every)
            ShowWindow(ctl(id), std::find(shown.begin(), shown.end(), id) != shown.end() ? SW_SHOW : SW_HIDE);
        const bool first = which == P_WELCOME || which == P_UNINSTALL;
        const bool last = which == P_FINISH || which == P_REMOVED;
        ShowWindow(ctl(IDC_BACK), first || last || which == P_PROGRESS ? SW_HIDE : SW_SHOW);
        ShowWindow(ctl(IDC_CANCEL), last ? SW_HIDE : SW_SHOW);
        ui::enable(ctl(IDC_CANCEL), which != P_PROGRESS);
        std::wstring next = tr("btn_next");
        if (which == P_OPTIONS) next = tr("btn_install");
        else if (which == P_LICENSE && wz.update) next = tr("btn_update");
        else if (which == P_UNINSTALL) next = tr("btn_uninstall");
        else if (last) next = tr("btn_finish");
        ui::set_text(ctl(IDC_NEXT), next);
        ui::enable(ctl(IDC_NEXT), which != P_PROGRESS && (which != P_LICENSE || ui::checked(ctl(IDC_ACCEPT)))
            && !(which == P_WELCOME && wz.newer && student_setup_text.empty()));
        if (which == P_FOLDERS) update_space();
        InvalidateRect(wz.window, nullptr, TRUE);
    }

    void layout()
    {
        RECT rc;
        GetClientRect(wz.window, &rc);
        const int w = rc.right, h = rc.bottom;
        const int sw = px(220);
        if (wz.side_w != sw || wz.side_h != h)
        {
            if (wz.side) DeleteObject(wz.side);
            // The image fills the height of the panel and is cropped on its width.
            const SIZE size = ui::png_size(IDB_SIDE);
            const int wide = size.cy > 0 ? MulDiv(h, size.cx, size.cy) : sw;
            wz.side = ui::load_png(IDB_SIDE, std::max<int>(wide, sw), h);
            wz.side_w = sw;
            wz.side_h = h;
        }
        const int m = px(24), x = sw + m, cw = w - x - m;
        const int bh = px(30), by = h - px(16) - bh;
        const int y = px(76);
        ui::place(ctl(IDC_TITLE), x, px(22), cw, px(42));
        ui::place(ctl(IDC_TEXT), x, y, cw, px(210));
        ui::place(ctl(IDC_LANG_LABEL), x, y + px(236), px(120), px(22));
        ui::place(ctl(IDC_LANG), x + px(126), y + px(232), px(200), px(200));
        ui::place(ctl(IDC_LICENSE), x, y, cw, by - px(56) - y);
        ui::place(ctl(IDC_ACCEPT), x, by - px(44), cw, px(24));
        const int browse = px(104), field = cw - browse - px(8);
        ui::place(ctl(IDC_DIR_LABEL), x, y, cw, px(20));
        ui::place(ctl(IDC_DIR), x, y + px(22), field, px(26));
        ui::place(ctl(IDC_DIR_BROWSE), x + field + px(8), y + px(21), browse, px(28));
        ui::place(ctl(IDC_DATA_LABEL), x, y + px(60), cw, px(20));
        ui::place(ctl(IDC_DATA), x, y + px(82), field, px(26));
        ui::place(ctl(IDC_WORK_LABEL), x, y + px(120), cw, px(20));
        ui::place(ctl(IDC_WORK), x, y + px(142), field, px(26));
        ui::place(ctl(IDC_WORK_BROWSE), x + field + px(8), y + px(141), browse, px(28));
        ui::place(ctl(IDC_SPACE), x, y + px(182), cw, px(58));
        ui::place(ctl(IDC_FOLDER_NOTE), x, y + px(244), cw, by - px(60) - y - px(244));
        int oy = y;
        for (int id : {IDC_AUTOSTART, IDC_SHORTCUT, IDC_TAKE_PART})
        {
            ui::place(ctl(id), x, oy, cw, px(26));
            oy += px(38);
        }
        ui::place(ctl(IDC_OPT_NOTE), x, oy + px(10), cw, px(60));
        ui::place(ctl(IDC_STEP), x, y + px(10), cw, px(22));
        ui::place(ctl(IDC_PROGRESS), x, y + px(40), cw, px(18));
        ui::place(ctl(IDC_DETAIL), x, y + px(66), cw, px(40));
        ui::place(ctl(IDC_LAUNCH), x, y + px(220), cw, px(24));
        ui::place(ctl(IDC_NOTICES), x, y + px(254), cw, std::max<int>(px(60), by - px(32) - y - px(254)));
        ui::place(ctl(IDC_CANCEL), w - m - px(104), by, px(104), bh);
        ui::place(ctl(IDC_NEXT), w - m - px(216), by, px(104), bh);
        ui::place(ctl(IDC_BACK), w - m - px(328), by, px(104), bh);
    }

    void build()
    {
        add(IDC_TITLE, ui::label(wz.window, L"", IDC_TITLE), ui::font_kind::title);
        add(IDC_TEXT, ui::label(wz.window, L"", IDC_TEXT));
        add(IDC_LANG_LABEL, ui::label(wz.window, L"", IDC_LANG_LABEL));
        HWND languages = add(IDC_LANG, ui::combo(wz.window, IDC_LANG));
        static const wchar_t* const names[] = {L"English", L"Fran\x00E7" L"ais", L"Deutsch", L"Italiano",
            L"Espa\x00F1ol"};
        for (int i = 0; i < 5; ++i)
        {
            SendMessageW(languages, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(names[i]));
            if (i == ui_language) SendMessageW(languages, CB_SETCURSEL, static_cast<WPARAM>(i), 0);
        }
        // The license of the resources, its lines ended as the fields of Windows want them.
        std::wstring license = widen(resource_text(IDR_LICENSE)), lines;
        for (size_t i = 0; i < license.size(); ++i)
        {
            if (license[i] == L'\n' && (lines.empty() || lines.back() != L'\r')) lines += L'\r';
            lines += license[i];
        }
        const DWORD reader = ES_MULTILINE | ES_READONLY | WS_VSCROLL | ES_AUTOVSCROLL;
        add(IDC_LICENSE, ui::edit(wz.window, lines, IDC_LICENSE, reader), ui::font_kind::note);
        add(IDC_ACCEPT, ui::checkbox(wz.window, L"", IDC_ACCEPT, false));
        add(IDC_DIR_LABEL, ui::label(wz.window, L"", IDC_DIR_LABEL, 0, ui::font_kind::bold),
            ui::font_kind::bold);
        add(IDC_DIR, ui::edit(wz.window, widen(wz.folder), IDC_DIR, wz.update ? ES_READONLY : 0));
        add(IDC_DIR_BROWSE, ui::button(wz.window, L"", IDC_DIR_BROWSE));
        ui::enable(ctl(IDC_DIR_BROWSE), !wz.update);
        add(IDC_DATA_LABEL, ui::label(wz.window, L"", IDC_DATA_LABEL, 0, ui::font_kind::bold),
            ui::font_kind::bold);
        add(IDC_DATA, ui::edit(wz.window, widen(data_dir()), IDC_DATA, ES_READONLY));
        add(IDC_WORK_LABEL, ui::label(wz.window, L"", IDC_WORK_LABEL, 0, ui::font_kind::bold),
            ui::font_kind::bold);
        // The workspace of the installation in place, or the folder of the state, which holds it by default.
        const options current = installed_options();
        add(IDC_WORK, ui::edit(wz.window,
            widen(current.workspace.empty() ? data_dir() : current.workspace), IDC_WORK));
        add(IDC_WORK_BROWSE, ui::button(wz.window, L"", IDC_WORK_BROWSE));
        add(IDC_SPACE, ui::label(wz.window, L"", IDC_SPACE));
        add(IDC_FOLDER_NOTE, ui::label(wz.window, L"", IDC_FOLDER_NOTE), ui::font_kind::note);
        add(IDC_AUTOSTART, ui::checkbox(wz.window, L"", IDC_AUTOSTART, true));
        add(IDC_SHORTCUT, ui::checkbox(wz.window, L"", IDC_SHORTCUT, true));
        // A student its master prepared takes part from the start (0.14.0): its box stays ticked.
        add(IDC_TAKE_PART, ui::checkbox(wz.window, L"", IDC_TAKE_PART, !student_setup_text.empty()));
        if (!student_setup_text.empty())
            ui::enable(ctl(IDC_TAKE_PART), false);
        add(IDC_OPT_NOTE, ui::label(wz.window, L"", IDC_OPT_NOTE), ui::font_kind::note);
        add(IDC_STEP, ui::label(wz.window, L"", IDC_STEP), ui::font_kind::bold);
        add(IDC_PROGRESS, ui::progress(wz.window, IDC_PROGRESS));
        add(IDC_DETAIL, ui::label(wz.window, L"", IDC_DETAIL, SS_PATHELLIPSIS), ui::font_kind::note);
        add(IDC_LAUNCH, ui::checkbox(wz.window, L"", IDC_LAUNCH, true));
        add(IDC_NOTICES, ui::edit(wz.window, L"", IDC_NOTICES, reader), ui::font_kind::note);
        add(IDC_BACK, ui::button(wz.window, L"", IDC_BACK));
        add(IDC_NEXT, ui::button(wz.window, L"", IDC_NEXT, BS_DEFPUSHBUTTON));
        add(IDC_CANCEL, ui::button(wz.window, L"", IDC_CANCEL));
        apply_texts();
        layout();
        show_page(wz.removing ? P_UNINSTALL : P_WELCOME);
    }

    void start_work()
    {
        wz.working = true;
        show_page(P_PROGRESS);
        const HWND target = wz.window;
        report = [target](int permille, const std::wstring& text, bool is_detail) {
            std::wstring* copy = new std::wstring(text);
            const WPARAM word = static_cast<WPARAM>(permille < 0 ? 0 : permille) | (is_detail ? 0x10000u : 0u);
            if (!PostMessageW(target, WM_STEP, word, reinterpret_cast<LPARAM>(copy))) delete copy;
        };
        // An update keeps the options of the installation in place, its page never being shown.
        options chosen = wz.update ? installed_options() : options();
        const bool removing = wz.removing;
        if (!removing && !wz.update)
        {
            chosen.program_dir = chosen_programs();
            chosen.workspace = narrow(ui::text_of(ctl(IDC_WORK)));
            if (chosen.workspace == data_dir()) chosen.workspace.clear();
            chosen.autostart = ui::checked(ctl(IDC_AUTOSTART));
            chosen.shortcut = ui::checked(ctl(IDC_SHORTCUT));
            chosen.take_part = ui::checked(ctl(IDC_TAKE_PART));
        }
        // A student its master prepared takes part, its update included (0.14.0).
        if (!student_setup_text.empty())
            chosen.take_part = true;
        // The window opens from the last page, once the user asked for it.
        chosen.open_window = false;
        if (wz.worker.joinable()) wz.worker.join();
        wz.worker = std::thread([target, removing, chosen]() {
            CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
            const int code = removing ? uninstall() : install(chosen);
            CoUninitialize();
            PostMessageW(target, WM_DONE, static_cast<WPARAM>(code), 0);
        });
    }

    void finish()
    {
        if (!wz.removing && wz.result == 0 && ui::checked(ctl(IDC_LAUNCH)))
        {
            // The icon runs with the rights of its user: its window is asked for the same way, from the folder the
            // installation recorded, a folder chosen on the page of the folders included.
            const std::string installed = folder_in_place();
            const std::string window = join_path(installed.empty() ? wz.folder : installed, "albireo-training.exe");
            if (file_exists(window)) open_window_for_user(window, "--open");
        }
        DestroyWindow(wz.window);
    }

    LRESULT CALLBACK wizard_proc(HWND w, UINT message, WPARAM wp, LPARAM lp)
    {
        switch (message)
        {
        case WM_CREATE:
            wz.window = w;
            build();
            return 0;
        case WM_SIZE:
            layout();
            return 0;
        case WM_DPICHANGED:
        {
            for (const auto& f : wz.fonts)
                SendMessageW(f.first, WM_SETFONT, reinterpret_cast<WPARAM>(ui::font(w, f.second)), TRUE);
            const RECT* r = reinterpret_cast<const RECT*>(lp);
            SetWindowPos(w, nullptr, r->left, r->top, r->right - r->left, r->bottom - r->top, SWP_NOZORDER);
            InvalidateRect(w, nullptr, TRUE);
            return 0;
        }
        case DM_GETDEFID:
            return MAKELONG(IDC_NEXT, DC_HASDEFID);
        case WM_ERASEBKGND:
        {
            RECT rc;
            GetClientRect(w, &rc);
            FillRect(reinterpret_cast<HDC>(wp), &rc, ui::background_brush());
            return 1;
        }
        case WM_PAINT:
        {
            PAINTSTRUCT ps;
            HDC dc = BeginPaint(w, &ps);
            if (wz.side)
            {
                // The middle of the image, on the width of the panel.
                BITMAP bitmap;
                GetObjectW(wz.side, sizeof(bitmap), &bitmap);
                HDC memory = CreateCompatibleDC(dc);
                HGDIOBJ previous = SelectObject(memory, wz.side);
                const int from = std::max<int>(0, (static_cast<int>(bitmap.bmWidth) - wz.side_w) / 2);
                BitBlt(dc, 0, 0, wz.side_w, bitmap.bmHeight, memory, from, 0, SRCCOPY);
                SelectObject(memory, previous);
                DeleteDC(memory);
            }
            RECT rc;
            GetClientRect(w, &rc);
            const RECT rule = {wz.side_w, rc.bottom - px(62), rc.right, rc.bottom - px(61)};
            HBRUSH line = CreateSolidBrush(RGB(226, 229, 238));
            FillRect(dc, &rule, line);
            DeleteObject(line);
            EndPaint(w, &ps);
            return 0;
        }
        case WM_CTLCOLORSTATIC:
        case WM_CTLCOLORBTN:
        {
            HDC dc = reinterpret_cast<HDC>(wp);
            const HWND which = reinterpret_cast<HWND>(lp);
            const bool white = which == ctl(IDC_LICENSE) || which == ctl(IDC_NOTICES);
            SetBkColor(dc, white ? RGB(255, 255, 255) : ui::color_background());
            SetTextColor(dc, which == ctl(IDC_TITLE) ? RGB(24, 36, 82) : ui::color_text());
            if (white) return reinterpret_cast<LRESULT>(GetStockObject(WHITE_BRUSH));
            return reinterpret_cast<LRESULT>(ui::background_brush());
        }
        case WM_COMMAND:
            switch (LOWORD(wp))
            {
            case IDC_LANG:
                if (HIWORD(wp) == CBN_SELCHANGE)
                {
                    const LRESULT which = SendMessageW(ctl(IDC_LANG), CB_GETCURSEL, 0, 0);
                    choose_language(static_cast<int>(which));
                    apply_texts();
                    show_page(wz.current);
                }
                return 0;
            case IDC_ACCEPT:
                ui::enable(ctl(IDC_NEXT), ui::checked(ctl(IDC_ACCEPT)));
                return 0;
            case IDC_DIR_BROWSE:
            case IDC_WORK_BROWSE:
            {
                const int which = LOWORD(wp) == IDC_DIR_BROWSE ? IDC_DIR : IDC_WORK;
                const std::wstring folder = ui::choose_folder(w, ui::text_of(ctl(which)));
                if (!folder.empty()) ui::set_text(ctl(which), folder);
                if (which == IDC_DIR) update_space();
                return 0;
            }
            case IDC_DIR:
                if (HIWORD(wp) == EN_CHANGE && wz.current == P_FOLDERS) update_space();
                return 0;
            case IDC_BACK:
                if (wz.current > P_WELCOME && wz.current <= P_OPTIONS)
                    show_page(static_cast<page>(wz.current - 1));
                return 0;
            // The dialog manager sends IDOK for the Enter key, whichever control holds the focus.
            case IDOK:
            case IDC_NEXT:
                if (!IsWindowEnabled(ctl(IDC_NEXT)) || !IsWindowVisible(ctl(IDC_NEXT))) return 0;
                switch (wz.current)
                {
                // A newer version in place is given the installation of a student alone, its pages never shown.
                case P_WELCOME: wz.newer ? start_work() : show_page(P_LICENSE); break;
                // An update keeps the folders and the options of the installation in place.
                case P_LICENSE: wz.update ? start_work() : show_page(P_FOLDERS); break;
                case P_FOLDERS:
                    if (folders_accepted()) show_page(P_OPTIONS);
                    break;
                case P_OPTIONS:
                case P_UNINSTALL: start_work(); break;
                case P_FINISH:
                case P_REMOVED: finish(); break;
                default: break;
                }
                return 0;
            case IDCANCEL:
            case IDC_CANCEL:
                if (!wz.working && ask(w, tr("cancel_confirm"), MB_YESNO | MB_ICONQUESTION) == IDYES)
                    DestroyWindow(w);
                return 0;
            default:
                return 0;
            }
            return 0;
        case WM_STEP:
        {
            std::wstring* text = reinterpret_cast<std::wstring*>(lp);
            SendMessageW(ctl(IDC_PROGRESS), PBM_SETPOS, wp & 0xFFFFu, 0);
            if (wp & 0x10000u)
            {
                ui::set_text(ctl(IDC_DETAIL), *text);
            }
            else
            {
                ui::set_text(ctl(IDC_STEP), *text);
                ui::set_text(ctl(IDC_DETAIL), L"");
            }
            delete text;
            return 0;
        }
        case WM_DONE:
            wz.working = false;
            wz.result = static_cast<int>(wp);
            report = nullptr;
            show_page(wz.removing ? P_REMOVED : P_FINISH);
            return 0;
        case WM_CLOSE:
            if (wz.working) return 0;
            if (wz.current == P_FINISH || wz.current == P_REMOVED) DestroyWindow(w);
            else if (ask(w, tr("cancel_confirm"), MB_YESNO | MB_ICONQUESTION) == IDYES) DestroyWindow(w);
            return 0;
        case WM_DESTROY:
            PostQuitMessage(0);
            return 0;
        default:
            return DefWindowProcW(w, message, wp, lp);
        }
    }

    int run_wizard(HINSTANCE instance, bool removing)
    {
        wizard_shown = true;
        wz.removing = removing;
        wz.folder = install_dir();
        wz.installed = version_in_place();
        if (!wz.installed.empty()) wz.folder = folder_in_place();
        if (removing && wz.installed.empty())
        {
            ask(nullptr, tr("not_installed"), MB_OK | MB_ICONINFORMATION);
            return 1;
        }
        if (!removing && !wz.installed.empty())
        {
            wz.update = true;
            wz.newer = compare_versions(wz.installed, ALBIREO_TRAINING_VERSION) > 0;
        }
        wz.required = payload_size();
        WNDCLASSEXW wc = {sizeof(wc)};
        wc.style = CS_HREDRAW | CS_VREDRAW;
        wc.lpfnWndProc = wizard_proc;
        wc.hInstance = instance;
        wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
        wc.hIcon = LoadIconW(instance, MAKEINTRESOURCEW(IDI_APP));
        wc.lpszClassName = L"AlbireoTrainingSetupWindow";
        RegisterClassExW(&wc);
        const DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
        const int dpi = static_cast<int>(ui::dpi_of(nullptr));
        RECT box = {0, 0, MulDiv(800, dpi, 96), MulDiv(540, dpi, 96)};
        AdjustWindowRectEx(&box, style, FALSE, WS_EX_CONTROLPARENT);
        RECT work = {};
        SystemParametersInfoW(SPI_GETWORKAREA, 0, &work, 0);
        const int width = box.right - box.left, height = box.bottom - box.top;
        const int x = work.left + (work.right - work.left - width) / 2;
        const int y = work.top + (work.bottom - work.top - height) / 2;
        HWND w = CreateWindowExW(WS_EX_CONTROLPARENT, wc.lpszClassName, L"Albireo-Training", style, x, y, width,
            height, nullptr, nullptr, instance, nullptr);
        if (w == nullptr) return 1;
        ShowWindow(w, SW_SHOWNORMAL);
        SetForegroundWindow(w);
        // The focus once the window is active, so that the keyboard alone goes through the pages.
        SetFocus(ctl(IDC_NEXT));
        MSG message;
        while (GetMessageW(&message, nullptr, 0, 0) > 0)
        {
            if (IsDialogMessageW(w, &message)) continue;
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
        // The work ends before the program does, so that no copy stops between two files.
        if (wz.worker.joinable()) wz.worker.join();
        if (wz.side) DeleteObject(wz.side);
        return wz.result;
    }

    /*
        The uninstaller of the installation removes the folder it runs from, its own file among them: a copy
        of it does the work instead, and this one ends at once.  That copy goes in a folder of its own under
        the temporary files of Windows, whose name is drawn and which must not exist, made for SYSTEM and the
        administrators alone: no other account can leave a program of its own where an elevated copy is
        started from.  The copy waits for this one to end before it removes the files, and takes its own
        folder away at the next start of Windows.
    */
    bool hand_over_to_temp_copy(const std::vector<std::wstring>& args)
    {
        /*
            The temporary files of Windows (%SystemRoot%\Temp), whose entries the users make but neither rename nor
            delete: those of the account, which its unelevated programs may change, are no place for a program that
            runs elevated. The folder is made with its permissions, never inherited, and held without sharing its
            renaming or its deletion until the copy has started.
        */
        wchar_t windows[MAX_PATH + 1] = L"";
        const UINT length = GetSystemWindowsDirectoryW(windows, MAX_PATH + 1);
        if (length == 0 || length > MAX_PATH) return false;
        const std::wstring base = std::wstring(windows) + L"\\Temp";
        if (!link_on_path(base).empty() || !dir_exists(narrow(base))) return false;
        PSECURITY_DESCRIPTOR sd = nullptr;
        if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(made_folder_sddl, SDDL_REVISION_1, &sd, nullptr))
            return false;
        SECURITY_ATTRIBUTES sa = {sizeof(sa), sd, FALSE};
        std::string folder;
        try
        {
            for (int attempt = 0; attempt < 8 && folder.empty(); ++attempt)
            {
                const std::string drawn = join_path(narrow(base),
                    "albireo-training-uninstall-" + to_hex(random_bytes(8)));
                if (CreateDirectoryW(widen(drawn).c_str(), &sa)) folder = drawn;
            }
        }
        catch (const std::exception&)
        {
        }
        LocalFree(sd);
        if (folder.empty()) return false;
        const HANDLE held = CreateFileW(widen(folder).c_str(), FILE_LIST_DIRECTORY | SYNCHRONIZE, FILE_SHARE_READ |
            FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
            nullptr);
        struct holder
        {
            HANDLE h;
            ~holder() { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); }
        } hold = {held};
        const std::wstring copy = widen(join_path(folder, "albireo-training-setup.exe"));
        if (held == INVALID_HANDLE_VALUE || !folder_admin_only(folder) ||
            !CopyFileW(widen(executable_path()).c_str(), copy.c_str(), TRUE))
        {
            DeleteFileW(copy.c_str());
            RemoveDirectoryW(widen(folder).c_str());
            return false;
        }
        // The copy uninstalls, and waits for this program to end before it removes the file it runs from.
        std::wstring line = L"\"" + copy + L"\" /uninstall /from-temp /parent " +
            std::to_wstring(static_cast<unsigned long>(GetCurrentProcessId()));
        for (size_t i = 0; i < args.size(); ++i)
        {
            // What this line already carries is not repeated, and the value of /parent goes with it.
            if (_wcsicmp(args[i].c_str(), L"/parent") == 0) { ++i; continue; }
            if (_wcsicmp(args[i].c_str(), L"/from-temp") == 0 || _wcsicmp(args[i].c_str(), L"/uninstall") == 0)
                continue;
            line += L" " + args[i];
        }
        STARTUPINFOW start = {sizeof(start)};
        PROCESS_INFORMATION process = {};
        std::vector<wchar_t> buffer(line.begin(), line.end());
        buffer.push_back(L'\0');
        // Outside the job of whoever started the uninstallation, which could end with it.
        const DWORD flags = CREATE_BREAKAWAY_FROM_JOB | DETACHED_PROCESS;
        if (!CreateProcessW(copy.c_str(), buffer.data(), nullptr, nullptr, FALSE, flags, nullptr,
                widen(folder).c_str(), &start, &process) &&
            !CreateProcessW(copy.c_str(), buffer.data(), nullptr, nullptr, FALSE, DETACHED_PROCESS, nullptr,
                widen(folder).c_str(), &start, &process))
        {
            DeleteFileW(copy.c_str());
            RemoveDirectoryW(widen(folder).c_str());
            return false;
        }
        CloseHandle(process.hThread);
        CloseHandle(process.hProcess);
        return true;
    }

    /*
        The copy under the temporary files: it waits for the uninstaller that started it, so that the file
        of that one can go, and marks its own folder for the next start of Windows.
    */
    void wait_for_parent(unsigned long parent)
    {
        if (parent == 0) return;
        HANDLE handle = OpenProcess(SYNCHRONIZE, FALSE, static_cast<DWORD>(parent));
        if (handle == nullptr) return;
        WaitForSingleObject(handle, 120000);
        CloseHandle(handle);
    }

    void forget_temp_copy()
    {
        const std::string self = executable_path();
        /*
            Only a copy that does lie under the temporary files takes itself away: those of the account, or those of
            Windows (%SystemRoot%\Temp), where hand_over_to_temp_copy() puts the copy of an elevated
            uninstallation (0.2.0), in a folder of its own whose name it drew.
        */
        wchar_t base[MAX_PATH + 1] = L"";
        const DWORD length = GetTempPathW(MAX_PATH + 1, base);
        bool inside = length > 0 && length <= MAX_PATH && path_inside(self, narrow(base));
        wchar_t windows[MAX_PATH + 1] = L"";
        const UINT windows_length = GetSystemWindowsDirectoryW(windows, MAX_PATH + 1);
        if (windows_length > 0 && windows_length <= MAX_PATH)
            inside = inside || (path_inside(self, narrow(std::wstring(windows) + L"\\Temp")) &&
                file_name(parent_path(self)).compare(0, 27, "albireo-training-uninstall-") == 0);
        if (!inside) return;
        MoveFileExW(widen(self).c_str(), nullptr, MOVEFILE_DELAY_UNTIL_REBOOT);
        MoveFileExW(widen(parent_path(self)).c_str(), nullptr, MOVEFILE_DELAY_UNTIL_REBOOT);
    }
}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int)
{
    // The installer runs elevated from any folder: what it loads comes from System32 alone.
    SetDllDirectoryW(L"");
    SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32);
    // Its own file, which a scanner reading it as it starts may hold a moment with other sharing (own_file).
    for (int attempt = 0; attempt < 10 && own_file == INVALID_HANDLE_VALUE; ++attempt)
    {
        if (attempt)
            Sleep(100);
        // The quality of service apart from the flags of the file, whose bit of the same value would open it without
        // recalling its data: a pipe put under the name could not take the identity of the installer.
        CREATEFILE2_EXTENDED_PARAMETERS extended = {};
        extended.dwSize = sizeof(extended);
        extended.dwFileAttributes = FILE_ATTRIBUTE_NORMAL;
        extended.dwSecurityQosFlags = SECURITY_SQOS_PRESENT | SECURITY_IDENTIFICATION;
        own_file = CreateFile2(widen(executable_path()).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
            OPEN_EXISTING, &extended);
    }
    // A file of a disk that Windows confirms as the image this process runs, and nothing else.
    if (own_file != INVALID_HANDLE_VALUE && (GetFileType(own_file) != FILE_TYPE_DISK ||
            opens_running_image(own_file) != 1))
    {
        CloseHandle(own_file);
        own_file = INVALID_HANDLE_VALUE;
    }
    int count = 0;
    std::vector<std::wstring> args;
    LPWSTR* given = CommandLineToArgvW(GetCommandLineW(), &count);
    for (int i = 1; given && i < count; ++i) args.push_back(given[i]);
    if (given) LocalFree(given);
    bool update = false, remove = false, from_temp = false;
    int language = -1;
    unsigned long parent = 0;
    std::string program_dir, workspace, service_action, student_file;
    bool student_named = false;
    for (size_t i = 0; i < args.size(); ++i)
    {
        const std::wstring& a = args[i];
        if (_wcsicmp(a.c_str(), L"/silent") == 0) silent = true;
        else if (_wcsicmp(a.c_str(), L"/student") == 0)
        {
            student_named = true;
            if (i + 1 < args.size()) student_file = narrow(args[i + 1]);
        }
        else if (_wcsicmp(a.c_str(), L"/update") == 0) update = true;
        else if (_wcsicmp(a.c_str(), L"/uninstall") == 0) remove = true;
        else if (_wcsicmp(a.c_str(), L"/from-temp") == 0) from_temp = true;
        else if (_wcsicmp(a.c_str(), L"/parent") == 0 && i + 1 < args.size())
            parent = std::wcstoul(args[i + 1].c_str(), nullptr, 10);
        else if (_wcsicmp(a.c_str(), L"/dir") == 0 && i + 1 < args.size()) program_dir = narrow(args[i + 1]);
        else if (_wcsicmp(a.c_str(), L"/workspace") == 0 && i + 1 < args.size())
            workspace = narrow(args[i + 1]);
        else if (_wcsicmp(a.c_str(), L"/service") == 0 && i + 1 < args.size())
            service_action = narrow(args[i + 1]);
        else if (_wcsicmp(a.c_str(), L"/lang") == 0 && i + 1 < args.size())
        {
            for (int k = 0; k < 5; ++k)
                if (narrow(args[i + 1]) == language_codes[k]) language = k;
        }
    }
    // The copy under the temporary files is there to remove, and nothing else.
    if (from_temp) remove = true;
    /*
        A line of the installation reaches the console of the shell that started it.  A program of the
        windowed subsystem is given no console of its own: it takes the one of its caller, unless that
        caller gave it an output of its own, a file or a pipe, which stays as it is.
    */
    const HANDLE inherited = GetStdHandle(STD_OUTPUT_HANDLE);
    if ((inherited == nullptr || inherited == INVALID_HANDLE_VALUE) && AttachConsole(ATTACH_PARENT_PROCESS))
    {
        FILE* out = nullptr;
#ifdef _MSC_VER
        freopen_s(&out, "CONOUT$", "w", stdout);
        freopen_s(&out, "CONOUT$", "w", stderr);
#else
        out = std::freopen("CONOUT$", "w", stdout);
        out = std::freopen("CONOUT$", "w", stderr);
#endif
        (void)out;
    }
    // /student names the file of the installation of the student its master prepared (0.14.0).
    if (student_named && student_file.empty())
    {
        say("/student names the file of the installation of the student that its master prepared", true);
        return 1;
    }
    // The installation of a student goes with an installation alone, refused before any copy takes over.
    if (!student_file.empty() && remove)
    {
        say("/student goes with an installation, not with an uninstallation", true);
        return 1;
    }
    choose_language(language >= 0 ? language : language_of_windows());
    if (!elevated())
    {
        say(narrow(tr("need_admin")), true);
        return 5;
    }
    // What the installer makes belongs to the administrators, whatever the policy of the owners of new objects says.
    if (!win::own_as_administrators())
    {
        say("the owner of what the installer makes cannot be given to the administrators", true);
        return 1;
    }
    /*
        COM for the whole installer, made harder before any call, since the start of the icon goes through the desktop
        of the session (win::open_as_user()): no object that another process hands back loads a marshaler of its
        own, no server starts as this program, and a server may identify this program but not act as it. Without it,
        the installer asks the desktop for nothing.
    */
    struct com_scope
    {
        bool on = false;
        ~com_scope() { if (on) CoUninitialize(); }
    } com;
    com.on = SUCCEEDED(CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE));
    com_hardened = com.on && harden_com();
    // The control of the service that the icon asks for, the copy without payload included.
    if (!service_action.empty())
        return control_service_command(service_action);
    // The programs read their paths as UTF-8, the code page their manifest gives them, which Windows takes from
    // Windows 10 version 1903 (build 18362) on; an uninstallation runs anywhere.
    const unsigned long build = windows_build();
    if (!remove && build != 0 && build < 18362)
    {
        say(narrow(tr("need_windows")), true);
        return 1;
    }
    /*
        The copy left in the folder of the programs carries no payload: it uninstalls, started with
        /uninstall or without options from the list of the installed programs, and does nothing else.
    */
    if (!has_payload() && !remove)
    {
        if (update || !version_in_place().empty())
        {
            remove = args.empty() || (args.size() == 2 && language >= 0);
            if (!remove)
            {
                say("this copy of the installer carries no programs: it uninstalls Albireo-Training and does "
                    "nothing else", true);
                return 1;
            }
        }
    }
    // The uninstaller that stays in the folder of the programs, the default one or the one chosen, cannot remove its
    // own file.
    const std::string recorded_dir = folder_in_place();
    if (remove && !from_temp && (path_inside(executable_path(), install_dir()) ||
            (!recorded_dir.empty() && path_inside(executable_path(), recorded_dir))) &&
        hand_over_to_temp_copy(args))
        return 0;
    if (from_temp)
    {
        wait_for_parent(parent);
        forget_temp_copy();
    }
    /*
        The installation of a student its master prepared (0.14.0): the file is read whole, 64 KiB at most, and its
        signature by the identity it names checked before anything changes; the service checks it again when it
        takes it.
    */
    if (!student_file.empty())
    {
        std::string text;
        if (!read_file(student_file, text, 64 << 10))
        {
            say("the file of the installation of the student cannot be read: " + student_file, true);
            return 1;
        }
        try
        {
            const student_setup setup = read_student_setup(text);
            say("installation of a student of the master " + setup.fingerprint.substr(0, 16) +
                (setup.managed.is_object() ? ", with revision " + std::to_string(setup.managed["revision"].as_int()) +
                " of the configuration of its students" : std::string()));
        }
        catch (const std::exception& e)
        {
            say(std::string("the file of the installation of the student is refused: ") + e.what(), true);
            return 1;
        }
        student_setup_text = text;
    }
    int code = 1;
    if (silent)
    {
        CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
        // An update keeps the options of the installation in place; a new one takes the defaults.
        options chosen = version_in_place().empty() ? options() : installed_options();
        // A student its master prepared takes part from the start (0.14.0).
        if (!student_setup_text.empty())
            chosen.take_part = true;
        // The folders a silent installation names, which an installation in place keeps otherwise.
        if (!program_dir.empty()) chosen.program_dir = program_dir;
        if (!workspace.empty()) chosen.workspace = workspace;
        // A silent installation leaves the window closed.
        chosen.open_window = false;
        code = remove ? uninstall() : install(chosen);
        CoUninitialize();
    }
    else
    {
        ui::init();
        code = run_wizard(instance, remove);
        CoUninitialize();
    }
    return code;
}
