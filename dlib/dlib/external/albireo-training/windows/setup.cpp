// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    albireo-training-setup: the installer of the component (section 11 of the specification).
        albireo-training-setup /silent              installs, or updates an installation in place
        albireo-training-setup /update /silent      the same, with the return to the previous files
                                                    when the service does not answer in two minutes
        albireo-training-setup /uninstall [/silent] purges, then removes the component: the service ends
                                                    the roles, gives their ends a minute to reach
                                                    the relay and purges the data of the component
                                                    before it answers
    The programs travel in the installer as a ZIP resource (PAYLOAD). Each file is written beside the
    one it replaces, then the two swap names; the service AlbireoTraining (LocalSystem, automatic
    delayed start) is registered or updated, the icon is registered in the Run key of the machine and
    started at once in the session of the user, with its window open where the installation is not
    silent, and training-files.json lists what was installed, which the uninstallation removes and
    nothing else. Albireo and Pseudalis are never touched. The folders of the programs and of the data are
    made folders that only SYSTEM and the administrators change (secure_folder()) before anything is
    written in them, and the libraries the installer loads come from System32 only, wherever it was
    started from. Return codes: 0 done, 1 failure, 3 update reverted, 5 elevation missing.
*/
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shlobj.h>
#include <shldisp.h>
#include <exdisp.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>
#include <dlib/zip/zip_archive.h>
#include "../../albireo/common/json.h"
#include "../../albireo/common/platform.h"
#include "../../albireo/host/crypto.h"
#include "../common/version.h"
#include "../core/channel.h"
#include "confine.h"
#include "service_pipe.h"

using namespace albireo;
using namespace albireo::training;

namespace
{
    const wchar_t* const service_name = L"AlbireoTraining";
    bool silent = false;

    void say(const std::string& text, bool error = false)
    {
        std::fprintf(error ? stderr : stdout, "%s\n", text.c_str());
        if (!silent && error)
            MessageBoxW(nullptr, widen(text).c_str(), L"Albireo-Training", MB_ICONERROR);
    }

    // A line the user must read, where say() would leave it in a console that the shell closes with the
    // installer: what to do when the window of the component did not open.
    void tell(const std::string& text)
    {
        std::fprintf(stdout, "%s\n", text.c_str());
        if (!silent)
            MessageBoxW(nullptr, widen(text).c_str(), L"Albireo-Training", MB_ICONINFORMATION);
    }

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

    std::string payload()
    {
        HRSRC r = FindResourceW(nullptr, L"PAYLOAD", MAKEINTRESOURCEW(10));
        if (!r) return std::string();
        HGLOBAL g = LoadResource(nullptr, r);
        const void* p = g ? LockResource(g) : nullptr;
        return p ? std::string(static_cast<const char*>(p), SizeofResource(nullptr, r)) : std::string();
    }

    struct service_handle
    {
        SC_HANDLE h = nullptr;
        explicit service_handle(SC_HANDLE v) : h(v) {}
        ~service_handle() { if (h) CloseServiceHandle(h); }
    };

    bool wait_state(SC_HANDLE s, DWORD state, int seconds)
    {
        for (int i = 0; i < seconds * 4; ++i)
        {
            SERVICE_STATUS st = {};
            if (QueryServiceStatus(s, &st) && st.dwCurrentState == state) return true;
            Sleep(250);
        }
        return false;
    }

    // Stops the service; true when it ran, so that a failed installation can start it again.
    bool stop_service()
    {
        service_handle scm(OpenSCManagerW(nullptr, nullptr, SC_MANAGER_CONNECT));
        if (!scm.h) return false;
        service_handle s(OpenServiceW(scm.h, service_name, SERVICE_STOP | SERVICE_QUERY_STATUS));
        if (!s.h) return false;
        SERVICE_STATUS st = {};
        const bool running = QueryServiceStatus(s.h, &st) && st.dwCurrentState != SERVICE_STOPPED;
        ControlService(s.h, SERVICE_CONTROL_STOP, &st);
        wait_state(s.h, SERVICE_STOPPED, 60);
        return running;
    }

    void start_service()
    {
        service_handle scm(OpenSCManagerW(nullptr, nullptr, SC_MANAGER_CONNECT));
        service_handle s(scm.h ? OpenServiceW(scm.h, service_name, SERVICE_START) : nullptr);
        if (s.h) StartServiceW(s.h, 0, nullptr);
    }

    bool ask_service(const json& request, json& reply)
    {
        HANDLE pipe = win::open_service_pipe(L"\\\\.\\pipe\\albireo-training", GENERIC_READ | GENERIC_WRITE);
        if (pipe == INVALID_HANDLE_VALUE) return false;
        channel ch = handle_channel(pipe, pipe, 1 << 20);
        std::string frame;
        const bool ok = ch.send(request.dump()) && ch.receive(frame);
        CloseHandle(pipe);
        reply = ok ? json::parse_or_null(frame) : json();
        return ok && reply.is_object();
    }

    bool service_answers(int seconds)
    {
        json request = json::object(), reply;
        request["type"] = "status";
        for (int i = 0; i < seconds; ++i)
        {
            if (ask_service(request, reply) && reply.contains("version")) return true;
            Sleep(1000);
        }
        return false;
    }

    bool register_service(const std::string& dir, std::string& error)
    {
        service_handle scm(OpenSCManagerW(nullptr, nullptr, SC_MANAGER_ALL_ACCESS));
        if (!scm.h)
        {
            error = "the service manager cannot be opened";
            return false;
        }
        const std::wstring path = L"\"" + widen(join_path(dir, "albireo-training-service.exe")) + L"\"";
        service_handle s(OpenServiceW(scm.h, service_name, SERVICE_ALL_ACCESS));
        if (s.h)
        {
            if (!ChangeServiceConfigW(s.h, SERVICE_WIN32_OWN_PROCESS, SERVICE_AUTO_START, SERVICE_ERROR_NORMAL,
                    path.c_str(), nullptr, nullptr, nullptr, nullptr, nullptr, L"Albireo-Training"))
            {
                error = "the service cannot be updated";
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
        SERVICE_DELAYED_AUTO_START_INFO delayed = {TRUE};
        ChangeServiceConfig2W(s.h, SERVICE_CONFIG_DELAYED_AUTO_START_INFO, &delayed);
        wchar_t description[] = L"Trains small language models on this computer while it is idle (Albireo-Training).";
        SERVICE_DESCRIPTIONW d = {description};
        ChangeServiceConfig2W(s.h, SERVICE_CONFIG_DESCRIPTION, &d);
        SC_ACTION actions[2] = {{SC_ACTION_RESTART, 60000}, {SC_ACTION_RESTART, 300000}};
        SERVICE_FAILURE_ACTIONSW failure = {};
        failure.dwResetPeriod = 86400;
        failure.cActions = 2;
        failure.lpsaActions = actions;
        ChangeServiceConfig2W(s.h, SERVICE_CONFIG_FAILURE_ACTIONS, &failure);
        if (!StartServiceW(s.h, 0, nullptr) && GetLastError() != ERROR_SERVICE_ALREADY_RUNNING)
        {
            error = "the service cannot start (error " + std::to_string(GetLastError()) + ")";
            return false;
        }
        return true;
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
    bool open_window_for_user(const std::string& program, const std::string& args)
    {
        bool ok = false;
        // The apartment comes from wmain(), which holds it for the whole installation.
        IShellWindows* windows = nullptr;
        if (SUCCEEDED(CoCreateInstance(CLSID_ShellWindows, nullptr, CLSCTX_LOCAL_SERVER, IID_IShellWindows,
                reinterpret_cast<void**>(&windows))))
        {
            VARIANT empty;
            VariantInit(&empty);
            long window = 0;
            IDispatch* desktop = nullptr;
            if (SUCCEEDED(windows->FindWindowSW(&empty, &empty, SWC_DESKTOP, &window, SWFO_NEEDDISPATCH, &desktop)) &&
                desktop != nullptr)
            {
                IServiceProvider* provider = nullptr;
                IShellBrowser* browser = nullptr;
                IShellView* view = nullptr;
                IDispatch* background = nullptr;
                IShellFolderViewDual* folder = nullptr;
                IDispatch* application = nullptr;
                IShellDispatch2* shell = nullptr;
                if (SUCCEEDED(desktop->QueryInterface(IID_IServiceProvider,
                        reinterpret_cast<void**>(&provider))) &&
                    SUCCEEDED(provider->QueryService(SID_STopLevelBrowser, IID_IShellBrowser,
                        reinterpret_cast<void**>(&browser))) &&
                    SUCCEEDED(browser->QueryActiveShellView(&view)) &&
                    SUCCEEDED(view->GetItemObject(SVGIO_BACKGROUND, IID_IDispatch,
                        reinterpret_cast<void**>(&background))) &&
                    SUCCEEDED(background->QueryInterface(IID_IShellFolderViewDual,
                        reinterpret_cast<void**>(&folder))) &&
                    SUCCEEDED(folder->get_Application(&application)) &&
                    SUCCEEDED(application->QueryInterface(IID_IShellDispatch2,
                        reinterpret_cast<void**>(&shell))))
                {
                    BSTR file = SysAllocString(widen(program).c_str());
                    VARIANT line, directory, operation, show;
                    VariantInit(&line);
                    VariantInit(&directory);
                    VariantInit(&operation);
                    VariantInit(&show);
                    line.vt = VT_BSTR;
                    line.bstrVal = SysAllocString(widen(args).c_str());
                    show.vt = VT_I4;
                    show.lVal = SW_SHOWNORMAL;
                    ok = SUCCEEDED(shell->ShellExecute(file, line, directory, operation, show));
                    VariantClear(&line);
                    SysFreeString(file);
                }
                if (shell) shell->Release();
                if (application) application->Release();
                if (folder) folder->Release();
                if (background) background->Release();
                if (view) view->Release();
                if (browser) browser->Release();
                if (provider) provider->Release();
                desktop->Release();
            }
            windows->Release();
        }
        return ok;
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
            const HWND running = FindWindowExW(HWND_MESSAGE, nullptr, L"AlbireoTrainingTray", nullptr);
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

    int install(bool update)
    {
        const std::string zip = payload();
        if (zip.empty())
        {
            say("the installer holds no programs", true);
            return 1;
        }
        const std::string dir = install_dir();
        std::string error;
        if (!secure_folder(dir, error, true) || !secure_folder(data_dir(), error, true))
        {
            say("installation: " + error, true);
            return 1;
        }
        const std::string manifest_path = join_path(dir, "training-files.json");
        std::string previous_manifest;
        const bool had_manifest = read_file(manifest_path, previous_manifest, 1 << 20);
        const bool was_running = stop_service();
        std::vector<std::string> written, kept;
        json files = json::array();
        // Puts back the files set aside and removes the new ones; says which could not be put back.
        const auto restore = [&]() {
            bool all = true;
            for (const auto& t : kept)
                if (!MoveFileExW(widen(t + ".old").c_str(), widen(t).c_str(), MOVEFILE_REPLACE_EXISTING))
                {
                    say("cannot put back " + t, true);
                    all = false;
                }
            for (const auto& t : written)
                if (std::find(kept.begin(), kept.end(), t) == kept.end())
                    remove_file(t);
            if (had_manifest) write_file_atomic(manifest_path, previous_manifest);
            return all;
        };
        try
        {
            dlib::zip_archive_reader reader(zip);
            for (const auto& e : reader.entries())
            {
                if (e.name.find('/') != std::string::npos || e.name.find('\\') != std::string::npos ||
                    e.name.empty() || e.name[0] == '.')
                    throw std::runtime_error("unexpected member " + e.name);
                const std::string data = reader.read(e.name);
                const std::string target = join_path(dir, e.name);
                if (!write_file_atomic(target + ".new", data))
                    throw std::runtime_error("cannot write " + target);
                if (file_exists(target))
                {
                    remove_file(target + ".old");
                    if (!MoveFileExW(widen(target).c_str(), widen(target + ".old").c_str(), MOVEFILE_REPLACE_EXISTING))
                        throw std::runtime_error("cannot set aside " + target);
                    kept.push_back(target);
                }
                if (!MoveFileExW(widen(target + ".new").c_str(), widen(target).c_str(), MOVEFILE_REPLACE_EXISTING))
                    throw std::runtime_error("cannot install " + target);
                written.push_back(target);
                json f = json::object();
                f["name"] = e.name;
                f["size"] = static_cast<unsigned long long>(data.size());
                f["sha256"] = sha256_hex(data);
                files.push_back(f);
            }
        }
        catch (const std::exception& ex)
        {
            say(std::string("installation: ") + ex.what(), true);
            restore();
            if (was_running) start_service();
            return 1;
        }
        json manifest = json::object();
        manifest["version"] = ALBIREO_TRAINING_VERSION;
        manifest["files"] = files;
        write_file_atomic(manifest_path, manifest.dump());
        const bool started = register_service(dir, error) && service_answers(120);
        if (!started)
        {
            if (update && !kept.empty())
            {
                say("the service does not answer: the previous version comes back", true);
                stop_service();
                const bool restored = restore();
                register_service(dir, error);
                return restored ? 3 : 1;
            }
            say("the service does not answer: " + error, true);
            return 1;
        }
        for (const auto& t : kept) remove_file(t + ".old");
        set_run_key(dir, true);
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
        say(std::string("Albireo-Training ") + ALBIREO_TRAINING_VERSION + " is installed in " + dir);
        /*
            The window, which the Run key of the machine would open at the next session of the user alone:
            it opens now too, so that the component is reached without a logon. A silent installation starts
            the icon without its window.
        */
        const std::string window = join_path(dir, "albireo-training.exe");
        end_window_of_user();
        if (!open_window_for_user(window, silent ? "" : "--open"))
            tell("the window of the component opens at your next logon, or now by starting " + window);
        return 0;
    }

    int uninstall()
    {
        const std::string dir = install_dir();
        json request = json::object(), reply;
        request["type"] = "uninstall";
        bool incomplete = false, purged = false;
        // The service answers once the roles ended and the data purged: what did not reach the relay is told.
        if (!ask_service(request, reply))
        {
            say("the service did not answer: its data stays in " + data_dir(), true);
            incomplete = true;
        }
        else if (reply["busy"].as_bool(false))
        {
            say("another uninstallation is under way: run this one again once it ended", true);
            return 1;
        }
        else if (reply.contains("error"))
        {
            if (reply["albireo_general_not_restored"].as_bool(false))
                say("Albireo did not take back the general model that a generation of dialogues replaced: choose "
                    "the general model again in Albireo", true);
            // The roles did not stop, and the service purged nothing: the service and the programs stay, so that the
            // uninstallation can run again once the roles are free.
            say("the service could not end its roles (" + reply["error"].as_string() + "): nothing is removed; run "
                "the uninstallation again", true);
            return 1;
        }
        else
        {
            if (reply["albireo_general_not_restored"].as_bool(false))
                say("Albireo did not take back the general model that a generation of dialogues replaced: choose "
                    "the general model again in Albireo", true);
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
        stop_service();
        {
            service_handle scm(OpenSCManagerW(nullptr, nullptr, SC_MANAGER_ALL_ACCESS));
            service_handle s(scm.h ? OpenServiceW(scm.h, service_name, DELETE) : nullptr);
            if (s.h) DeleteService(s.h);
        }
        set_run_key(dir, false);
        std::string error;
        for (const char* name : {"albireo-training-worker.exe", "albireo-training-collector.exe"})
            win::unblock_network(widen(join_path(dir, name)), error);
        win::remove_sublayer(error);
        // Only folders that SYSTEM and the administrators alone change are emptied.
        if (!folder_admin_only(dir) || !folder_admin_only(data_dir()))
        {
            say("the folders of Albireo-Training can be changed by other accounts: they are left as they are", true);
            RegDeleteKeyExW(HKEY_LOCAL_MACHINE, L"Software\\Albireo-Training", KEY_WOW64_64KEY, 0);
            return 1;
        }
        std::string text;
        const json manifest = read_file(join_path(dir, "training-files.json"), text, 1 << 20)
            ? json::parse_or_null(text) : json();
        for (const json& f : manifest["files"].elements())
        {
            const std::string name = f["name"].as_string();
            if (name.empty() || name.find_first_of("/\\") != std::string::npos) continue;
            const std::wstring path = widen(join_path(dir, name));
            if (!DeleteFileW(path.c_str()))
                MoveFileExW(path.c_str(), nullptr, MOVEFILE_DELAY_UNTIL_REBOOT);
        }
        remove_file(join_path(dir, "training-files.json"));
        RemoveDirectoryW(widen(dir).c_str());
        // The settings name the workspace of the component, which may lie outside its data folder, and the log
        // tells why the purge did not end: they stay while the data was not purged.
        if (purged)
        {
            for (const char* name : {"settings.json", "service.log", "service.log.1"})
                remove_file(join_path(data_dir(), name));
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
        say(incomplete ? "Albireo-Training is removed; the messages above say what may remain" :
            "Albireo-Training is removed");
        return incomplete ? 1 : 0;
    }
}

int wmain(int argc, wchar_t** argv)
{
    // The installer runs elevated from any folder: what it loads comes from System32 alone.
    SetDllDirectoryW(L"");
    SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32);
    bool update = false, remove = false;
    for (int i = 1; i < argc; ++i)
    {
        const std::wstring a = argv[i];
        if (a == L"/silent") silent = true;
        else if (a == L"/update") update = true;
        else if (a == L"/uninstall") remove = true;
    }
    if (!elevated())
    {
        say("the installation needs the rights of an administrator", true);
        return 5;
    }
    CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    const int rc = remove ? uninstall() : install(update);
    CoUninitialize();
    return rc;
}
