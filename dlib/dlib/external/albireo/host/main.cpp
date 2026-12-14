// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

/*
    albireo-service: the Albireo service.

        albireo-service                  as a Windows service, started by the service manager;
                                         in the console elsewhere, or when started by hand
        albireo-service --console        in the console, stopped by Ctrl+C
        albireo-service --version

    The service starts itself again with the arguments below, for the
    work that must never take the service down with it.

        --probe-engine <library>         prints the description of an engine library
        --bench-engine <library> <model> <configuration>
                                         measures an engine and prints the result

    A restart normally happens within the process.  Once the engine of a device has run,
    whose library stays loaded, the service restarts in a new process instead: as a
    Windows service, through a copy of the program started with --restart-service, which
    waits for the service to stop and starts it again.  A process that loaded the engine of
    a device, the probes included, ends without unloading it (end_process()).
*/

#if defined(_WIN32) && !defined(_WIN32_WINNT)
#define _WIN32_WINNT 0x0A00
#endif

#include <atomic>
#include <chrono>
#include <cstring>
#include <exception>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#else
#include <limits.h>
#include <pthread.h>
#include <signal.h>
#include <unistd.h>
#endif

#include "../common/log.h"
#include "../common/platform.h"
#include "../common/system_info.h"
#include "../common/version.h"
#include "engine_host.h"
#include "service.h"

namespace
{
    std::mutex current_m;
    albireo::service* current = nullptr;
    std::atomic<bool> stop_requested{false};

    // Returned by serve() when the restart needs a new process.
    const int restart_process = 75;

    // The exit code of the program, which ends without unloading the engine of a device
    // once one has run (engine_host::pinned_engine_started()).
    int finish(int code)
    {
        if (albireo::engine_host::pinned_engine_started()) albireo::end_process(code);
        return code;
    }

    void request_stop()
    {
        stop_requested = true;
        std::lock_guard<std::mutex> lock(current_m);
        if (current) current->stop();
    }

    // Runs the service, again after each restart it asks for; returns the exit code.
    int serve(bool console)
    {
        /*
            The service computes answers someone waits for.  Windows infers the quality of
            service of a process that asks for none, and may run the threads of a service at
            a low processor frequency and on the efficient cores of a hybrid processor: the
            process asks for the high quality of service, for its own threads and for those
            of the runtimes its engines load.
        */
        if (albireo::leave_process_throttling())
            albireo::log_info("service: the process computes outside the power throttling of the system");
        int failures = 0;
        while (!stop_requested)
        {
            albireo::service svc;
            {
                std::lock_guard<std::mutex> lock(current_m);
                current = &svc;
            }
            std::string error;
            bool ok = false;
            try
            {
                ok = !stop_requested && svc.run(error);
            }
            catch (const std::exception& e)
            {
                // An error run() did not report, a database failing under it say: a failed start, tried again.
                error = std::string("unexpected error: ") + e.what();
            }
            catch (...)
            {
                error = "unexpected error";
            }
            {
                std::lock_guard<std::mutex> lock(current_m);
                current = nullptr;
            }
            if (stop_requested) break;
            if (!ok)
            {
                albireo::log_error("service: " + error);
                if (console) std::cerr << "albireo-service: " << error << std::endl;
                // A start that fails is tried again a few times, for a port released late
                // by the previous run or a disk that mounts after the service.
                if (++failures >= 3) return 1;
                for (int i = 0; i < 100 && !stop_requested; ++i)
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                continue;
            }
            failures = 0;
            if (svc.update_started() || !svc.restart_requested()) break;
            if (albireo::engine_host::pinned_engine_started())
            {
                albireo::log_info("service: restart in a new process");
                return restart_process;
            }
            albireo::log_info("service: restart");
        }
        return 0;
    }

#if defined(_WIN32)
    const wchar_t service_name[] = L"Albireo";
    SERVICE_STATUS_HANDLE status_handle = nullptr;
    SERVICE_STATUS status = {};
    std::mutex status_m;
    // Set once the service manager was told that the service stopped: nothing follows that state.
    std::atomic<bool> reported_stopped{false};

    void report(DWORD state, DWORD exit_code = NO_ERROR, DWORD wait_hint = 0)
    {
        std::lock_guard<std::mutex> lock(status_m);
        static DWORD checkpoint = 1;
        // Nothing follows the final state, whatever thread reports late.
        if (reported_stopped) return;
        if (state == SERVICE_STOPPED) reported_stopped = true;
        status.dwServiceType = SERVICE_WIN32_OWN_PROCESS;
        status.dwCurrentState = state;
        status.dwWaitHint = wait_hint;
        status.dwControlsAccepted = state == SERVICE_START_PENDING ? 0
            : SERVICE_ACCEPT_STOP | SERVICE_ACCEPT_PRESHUTDOWN;
        if (exit_code != NO_ERROR)
        {
            status.dwWin32ExitCode = ERROR_SERVICE_SPECIFIC_ERROR;
            status.dwServiceSpecificExitCode = exit_code;
        }
        else
        {
            status.dwWin32ExitCode = NO_ERROR;
            status.dwServiceSpecificExitCode = 0;
        }
        status.dwCheckPoint = state == SERVICE_RUNNING || state == SERVICE_STOPPED ? 0 : checkpoint++;
        SetServiceStatus(status_handle, &status);
    }

    /*
        Tells the service manager, every two seconds until the service stopped, that the stop
        goes on.  A request to the network still opening its connection, which httplib cannot
        interrupt, holds the stop for the bounds of its connection (http_fetch.h), and a model
        being loaded for the time of its load; the manager then waits rather than report a
        service that does not answer.
    */
    void report_stop_progress()
    {
        static std::atomic<bool> started{false};
        if (started.exchange(true)) return;
        std::thread([]() {
            while (!reported_stopped)
            {
                std::this_thread::sleep_for(std::chrono::seconds(2));
                report(SERVICE_STOP_PENDING, NO_ERROR, 10000);
            }
        }).detach();
    }

    DWORD WINAPI control_handler(DWORD control, DWORD, LPVOID, LPVOID)
    {
        switch (control)
        {
        case SERVICE_CONTROL_STOP:
        case SERVICE_CONTROL_PRESHUTDOWN:
        case SERVICE_CONTROL_SHUTDOWN:
            report(SERVICE_STOP_PENDING, NO_ERROR, 30000);
            request_stop();
            report_stop_progress();
            return NO_ERROR;
        case SERVICE_CONTROL_INTERROGATE:
            return NO_ERROR;
        default:
            return ERROR_CALL_NOT_IMPLEMENTED;
        }
    }

    std::wstring program_path()
    {
        std::wstring path(32768, L'\0');
        const DWORD n = GetModuleFileNameW(nullptr, &path[0], static_cast<DWORD>(path.size()));
        path.resize(n);
        return path;
    }

    // Starts a copy of the program that starts the service again once it stopped.
    void start_restarter()
    {
        const std::wstring exe = program_path();
        std::wstring command = L"\"" + exe + L"\" --restart-service";
        STARTUPINFOW si = {};
        si.cb = sizeof(si);
        PROCESS_INFORMATION pi = {};
        if (CreateProcessW(exe.c_str(), &command[0], nullptr, nullptr, FALSE,
            CREATE_NO_WINDOW | DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP, nullptr, nullptr, &si, &pi))
        {
            CloseHandle(pi.hThread);
            CloseHandle(pi.hProcess);
        }
        else
        {
            albireo::log_error("service: cannot start the restart of the service (error "
                + std::to_string(GetLastError()) + ")");
        }
    }

    // --restart-service: waits up to a minute for the service to stop, then starts it.
    int restart_service()
    {
        SC_HANDLE scm = OpenSCManagerW(nullptr, nullptr, SC_MANAGER_CONNECT);
        if (!scm) return 1;
        SC_HANDLE svc = OpenServiceW(scm, service_name, SERVICE_QUERY_STATUS | SERVICE_START);
        if (!svc)
        {
            CloseServiceHandle(scm);
            return 1;
        }
        SERVICE_STATUS st = {};
        for (int i = 0; i < 600; ++i)
        {
            if (!QueryServiceStatus(svc, &st) || st.dwCurrentState == SERVICE_STOPPED) break;
            Sleep(100);
        }
        const BOOL ok = StartServiceW(svc, 0, nullptr);
        CloseServiceHandle(svc);
        CloseServiceHandle(scm);
        return ok ? 0 : 1;
    }

    void WINAPI service_main(DWORD, LPWSTR*)
    {
        status_handle = RegisterServiceCtrlHandlerExW(service_name, control_handler, nullptr);
        if (!status_handle) return;
        report(SERVICE_START_PENDING, NO_ERROR, 10000);
        // The service answers the manager at once; the engines and the models load in the
        // background while the server already runs.
        report(SERVICE_RUNNING);
        const int code = serve(false);
        if (code == restart_process)
        {
            start_restarter();
            report(SERVICE_STOPPED);
            return;
        }
        report(SERVICE_STOPPED, code == 0 ? NO_ERROR : static_cast<DWORD>(code));
    }

    BOOL WINAPI console_handler(DWORD)
    {
        request_stop();
        return TRUE;
    }

    int run_console(const std::vector<std::string>&)
    {
        SetConsoleCtrlHandler(console_handler, TRUE);
        albireo::log_file::instance().set_console(true);
        const int code = serve(true);
        if (code != restart_process) return code;
        // The same command line in a new process, in the same console.
        const std::wstring exe = program_path();
        std::wstring command = GetCommandLineW();
        STARTUPINFOW si = {};
        si.cb = sizeof(si);
        PROCESS_INFORMATION pi = {};
        if (!CreateProcessW(exe.c_str(), &command[0], nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi))
            return 1;
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        return 0;
    }
#else
    int run_console(const std::vector<std::string>& args)
    {
        // The signals are handled by a thread of their own, outside any signal handler.
        sigset_t set;
        sigemptyset(&set);
        sigaddset(&set, SIGINT);
        sigaddset(&set, SIGTERM);
        sigaddset(&set, SIGHUP);
        pthread_sigmask(SIG_BLOCK, &set, nullptr);
        signal(SIGPIPE, SIG_IGN);
        std::thread([set]() {
            int sig = 0;
            if (sigwait(&set, &sig) == 0) request_stop();
        }).detach();
        albireo::log_file::instance().set_console(true);
        const int code = serve(true);
        if (code != restart_process) return code;
        // The same command line in a new process.
        std::vector<char*> argv;
        for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
        argv.push_back(nullptr);
        char self[PATH_MAX];
        const ssize_t n = readlink("/proc/self/exe", self, sizeof(self) - 1);
        if (n > 0)
        {
            self[n] = '\0';
            execv(self, argv.data());
        }
        execvp(argv[0], argv.data());
        return 1;
    }
#endif
}

int main(int argc, char** argv)
{
#if defined(_WIN32)
    /*
        The libraries loaded by name from here on, by this program, by the engines and by the
        runtimes they load (the parts of cuDNN, the plugins of OpenVINO), are searched in the
        folder of the program, its engines folder and System32 only: never in the current
        folder or in the PATH, where other copies of OpenVINO, TBB, CUDA, cuDNN or of the
        runtime of the compiler may lie.
    */
    SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    const std::string engines = albireo::join_path(albireo::executable_dir(), "engines");
    if (albireo::dir_exists(engines)) AddDllDirectory(albireo::widen(engines).c_str());
#endif
    std::vector<std::string> args;
#if defined(_WIN32)
    // The arguments in UTF-8, whatever the code page of the console.
    int wargc = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    for (int i = 0; wargv && i < wargc; ++i) args.push_back(albireo::narrow(wargv[i]));
    if (wargv) LocalFree(wargv);
    (void)argc;
    (void)argv;
#else
    for (int i = 0; i < argc; ++i) args.push_back(argv[i]);
#endif

    // The probes end as soon as their result is written, the engine they loaded still in memory.
    if (args.size() >= 3 && args[1] == "--probe-engine") albireo::end_process(albireo::service::probe_engine(args[2]));
    if (args.size() >= 5 && args[1] == "--bench-engine")
        albireo::end_process(albireo::service::benchmark_engine(args[2], args[3], args[4]));
    if (args.size() >= 2 && args[1] == "--version")
    {
        std::cout << ALBIREO_FULL_NAME << " " << ALBIREO_VERSION << std::endl;
        return 0;
    }
    const bool console = args.size() >= 2 && args[1] == "--console";
#if defined(_WIN32)
    if (args.size() >= 2 && args[1] == "--restart-service") return restart_service();
    if (!console)
    {
        SERVICE_TABLE_ENTRYW table[] = { { const_cast<LPWSTR>(service_name), service_main }, { nullptr, nullptr } };
        if (StartServiceCtrlDispatcherW(table)) return finish(0);
        if (GetLastError() != ERROR_FAILED_SERVICE_CONTROLLER_CONNECT) return 1;
    }
#else
    (void)console;
#endif
    return finish(run_console(args));
}
