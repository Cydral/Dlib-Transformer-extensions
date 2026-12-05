// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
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
        albireo-training-setup /update /silent      the same, with the return to the previous files
                                                    when the service does not answer in two minutes
        albireo-training-setup /uninstall [/silent] purges, then removes the component: the service ends
                                                    the roles, gives their ends a minute to reach
                                                    the relay and purges the data of the component
                                                    before it answers
        albireo-training-setup /lang <code>         the language of the wizard: en, fr, de, it or es,
                                                    in place of the language of Windows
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
    The programs travel in the installer as a ZIP resource (PAYLOAD). Each file is written beside the
    one it replaces, then the two swap names; the service AlbireoTraining (LocalSystem, automatic
    delayed start) is registered or updated, the icon is registered in the Run key of the machine and
    started at once in the session of the user, with its window open where the installation is not
    silent, and training-files.json lists what was installed, which the uninstallation removes and
    nothing else. An installation or an uninstallation holds the mutex Global\AlbireoTraining-setup for its
    whole run (windows/setup_lock.h): it waits half an hour at most for the one under way, and the service
    installs no update meanwhile. An installation writes where it stands in setup-progress.json of the data
    folder until its end, which the icons of the users show while the service is away, and starts the
    service with --after-setup, a start that installs no update either. A copy of the installer without
    its payload stays in the folder of the programs: it is the uninstaller that the list of the installed
    programs of Windows names. Albireo and Pseudalis are never touched. The folders of the programs and
    of the data are made folders that only SYSTEM and the administrators change (secure_folder()) before
    anything is written in them, and the libraries the installer loads come from System32 only, wherever
    it was started from. Return codes: 0 done, which covers an installation that found a newer version in
    place and did nothing, 1 failure, which covers another installation still under way after half an hour,
    3 update reverted, 5 elevation missing. A shell does not wait for a program of the windowed subsystem: a caller
    that reads these codes waits for the process itself (Start-Process -Wait, start /wait, CreateProcess
    and WaitForSingleObject). An uninstallation started from the folder of the programs answers 0 as soon
    as it has handed the work to its copy, whose own code no caller sees.
    The wizard draws itself on the layer of interface that Albireo and Pseudalis share, which scales its
    sizes to the resolution of the monitor and takes the fonts of the system; windows/ui_language.cpp
    gives that layer the language chosen here. A silent installation opens no window at all, and writes
    its lines to the console of the shell that started it when there is one.
*/
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#include <shlobj.h>
#include <shldisp.h>
#include <exdisp.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cwchar>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <dlib/zip/zip_archive.h>
#include "../../albireo/common/json.h"
#include "../../albireo/common/platform.h"
#include "../../albireo/host/crypto.h"
#include "../../albireo/windows/ui.h"
#include "../common/version.h"
#include "../core/channel.h"
#include "../core/keys.h"
#include "confine.h"
#include "resource.h"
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
            if (folder_admin_only(data_dir()))
                remove_file(path());
        }

        update_progress(const update_progress&) = delete;
        update_progress& operator=(const update_progress&) = delete;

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
            if (!folder_admin_only(data_dir()))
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
    };

    // Whether the programs travel in this copy, without reading the dozen megabytes they take.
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

    // The argument of a start that an installer makes: the service then installs no update staged, which another
    // installer would copy over the folder this one writes.
    LPCWSTR after_setup[] = {L"--after-setup"};

    void start_service()
    {
        service_handle scm(OpenSCManagerW(nullptr, nullptr, SC_MANAGER_CONNECT));
        service_handle s(scm.h ? OpenServiceW(scm.h, service_name, SERVICE_START) : nullptr);
        if (s.h) StartServiceW(s.h, 1, after_setup);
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
        if (!StartServiceW(s.h, 1, after_setup) && GetLastError() != ERROR_SERVICE_ALREADY_RUNNING)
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
                              "Cet ordinateur entra\xC3\xAEne de petits mod\xC3\xA8les de langue avec les autres "
                              "d'une session, et garde pour lui ce qu'il apprend : les textes ne le quittent jamais, "
                              "seules les mises \xC3\xA0 jour du mod\xC3\xA8le circulent.\n\nLe service calcule "
                              "pendant que l'ordinateur est inoccup\xC3\xA9, et s'arr\xC3\xAAte d\xC3\xA8s qu'il "
                              "resert.\n\nLa version {v} s'installe dans {d}.",
                              "Dieser Rechner trainiert kleine Sprachmodelle zusammen mit den anderen einer Sitzung "
                              "und beh\xC3\xA4lt das Gelernte f\xC3\xBCr sich: die Texte verlassen ihn nie, nur die "
                              "Aktualisierungen des Modells wandern.\n\nDer Dienst rechnet, solange der Rechner "
                              "unbenutzt ist, und h\xC3\xA4lt an, sobald er wieder gebraucht wird.\n\nVersion {v} "
                              "wird in {d} eingerichtet.",
                              "Questo computer addestra piccoli modelli di lingua con gli altri di una sessione e "
                              "tiene per s\xC3\xA9 quello che impara: i testi non lo lasciano mai, viaggiano solo gli "
                              "aggiornamenti del modello.\n\nIl servizio calcola mentre il computer \xC3\xA8 inattivo "
                              "e si ferma appena torna in uso.\n\nLa versione {v} si installa in {d}.",
                              "Este ordenador entrena peque\xC3\xB1os modelos de lengua con los dem\xC3\xA1s de una "
                              "sesi\xC3\xB3n y guarda para s\xC3\xAD lo que aprende: los textos nunca lo abandonan, "
                              "solo viajan las actualizaciones del modelo.\n\nEl servicio calcula mientras el "
                              "ordenador est\xC3\xA1 inactivo y se detiene en cuanto vuelve a usarse.\n\nLa "
                              "versi\xC3\xB3n {v} se instala en {d}."}},
            {"update_text", {"Albireo-Training {o} is installed in {d}.\n\nThis update replaces its programs with "
                             "those of version {v} and keeps everything else: the settings, the workspace, the roles "
                             "of this computer and its place in the sessions it joined.\n\nThe service stops for the "
                             "time of the copy; when it does not answer again, the previous version comes back.",
                             "Albireo-Training {o} est install\xC3\xA9 dans {d}.\n\nCette mise \xC3\xA0 jour remplace "
                             "ses programmes par ceux de la version {v} et conserve tout le reste : les "
                             "r\xC3\xA9glages, l'espace de travail, les r\xC3\xB4les de cet ordinateur et sa place "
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
                             "dem\xC3\xA1s: los ajustes, el espacio de trabajo, los papeles de este ordenador y su "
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
            {"folder_same", {"The programs and the workspace cannot share a folder.",
                             "Les programmes et l'espace de travail ne peuvent pas partager un dossier.",
                             "Die Programme und der Arbeitsbereich k\xC3\xB6nnen keinen Ordner teilen.",
                             "I programmi e lo spazio di lavoro non possono condividere una cartella.",
                             "Los programas y el espacio de trabajo no pueden compartir una carpeta."}},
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
            {"step_wait", {"Waiting for the service to answer", "Attente de la r\xC3\xA9ponse du service",
                           "Warten auf die Antwort des Dienstes", "Attesa della risposta del servizio",
                           "Espera de la respuesta del servicio"}},
            {"step_register", {"Registering the component", "Enregistrement du composant",
                               "Die Komponente wird eingetragen", "Registrazione del componente",
                               "Registro del componente"}},
            {"step_roles", {"Ending the roles and purging the data",
                            "Fin des r\xC3\xB4les et purge des donn\xC3\xA9" "es",
                            "Die Rollen enden, die Daten werden gel\xC3\xB6scht",
                            "Fine dei ruoli e cancellazione dei dati", "Fin de los papeles y purga de los datos"}},
            {"step_remove", {"Removing the programs", "Suppression des programmes", "Die Programme werden entfernt",
                             "Rimozione dei programmi", "Eliminaci\xC3\xB3n de los programas"}},
            {"finish_title", {"Albireo-Training is installed", "Albireo-Training est install\xC3\xA9",
                              "Albireo-Training ist eingerichtet", "Albireo-Training \xC3\xA8 installato",
                              "Albireo-Training est\xC3\xA1 instalado"}},
            {"update_done_title", {"Albireo-Training is up to date", "Albireo-Training est \xC3\xA0 jour",
                                   "Albireo-Training ist aktuell", "Albireo-Training \xC3\xA8 aggiornato",
                                   "Albireo-Training est\xC3\xA1 actualizado"}},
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
                             "de notificaci\xC3\xB3n y su ventana muestra el estado de los dos papeles, los datos "
                             "compartidos, las sesiones y los ajustes."}},
            {"update_done_text", {"The programs go from {o} to {v}. The settings, the workspace and the roles of this "
                                  "computer are kept.",
                                  "Les programmes passent de {o} \xC3\xA0 {v}. Les r\xC3\xA9glages, l'espace de "
                                  "travail et les r\xC3\xB4les de cet ordinateur sont conserv\xC3\xA9s.",
                                  "Die Programme gehen von {o} auf {v}. Die Einstellungen, der Arbeitsbereich und die "
                                  "Rollen dieses Rechners bleiben erhalten.",
                                  "I programmi passano da {o} a {v}. Le impostazioni, lo spazio di lavoro e i ruoli "
                                  "di questo computer sono conservati.",
                                  "Los programas pasan de {o} a {v}. Los ajustes, el espacio de trabajo y los papeles "
                                  "de este ordenador se conservan."}},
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
                                "La suppression met fin aux r\xC3\xB4les de cet ordinateur : la session du "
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
                                "La eliminaci\xC3\xB3n pone fin a los papeles de este ordenador: la sesi\xC3\xB3n del "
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
                               "Albireo-Training n'est pas install\xC3\xA9 sur cet ordinateur.",
                               "Albireo-Training ist auf diesem Rechner nicht eingerichtet.",
                               "Albireo-Training non \xC3\xA8 installato su questo computer.",
                               "Albireo-Training no est\xC3\xA1 instalado en este ordenador."}},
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
    unsigned long long payload_size(const std::string& zip)
    {
        unsigned long long total = 0;
        try
        {
            dlib::zip_archive_reader reader(zip);
            for (const auto& e : reader.entries()) total += e.uncompressed_size;
        }
        catch (const std::exception&)
        {
            return 0;
        }
        return total;
    }

    std::string known_folder_or(REFKNOWNFOLDERID id, const char* fallback)
    {
        const std::string path = known_folder(id);
        return path.empty() ? std::string(fallback) : path;
    }

    /*
        Whether a folder can hold the programs or the workspace: a folder of a local drive named by its
        letter, fixed, whose file system keeps permissions.  The service applies the same rule to the
        workspace it is given, and falls back to its own folder when it cannot.
    */
    std::wstring folder_problem(const std::string& folder)
    {
        const std::vector<std::pair<std::wstring, std::wstring>> named = {{L"d", widen(folder)}};
        const std::wstring w = widen(folder);
        if (w.size() < 3 || !iswalpha(w[0]) || w[1] != L':' || (w[2] != L'\\' && w[2] != L'/'))
            return fill(tr("folder_letter"), named);
        const std::wstring root = w.substr(0, 3);
        if (GetDriveTypeW(root.c_str()) != DRIVE_FIXED) return fill(tr("folder_fixed"), named);
        std::string file_system;
        if (!drive_keeps_permissions(folder, file_system)) return fill(tr("folder_permissions"), named);
        return std::wstring();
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
    void register_uninstall(const std::string& dir, unsigned long long bytes)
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
        text(L"DisplayVersion", widen(ALBIREO_TRAINING_VERSION));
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
        number(L"VersionMajor", ALBIREO_TRAINING_VERSION_MAJOR);
        number(L"VersionMinor", ALBIREO_TRAINING_VERSION_MINOR);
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
        The copy of the installer that stays in the folder of the programs, without the payload it carries:
        the uninstaller. Written as the programs are, beside the file it replaces; the caller swaps the
        names. When the payload cannot be removed from the copy, the uninstaller is simply larger.
    */
    bool write_uninstaller(const std::string& target, std::string& error)
    {
        const std::wstring beside = widen(target + ".new");
        if (!CopyFileW(widen(executable_path()).c_str(), beside.c_str(), FALSE))
        {
            error = "cannot copy the uninstaller (error " + std::to_string(GetLastError()) + ")";
            return false;
        }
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

    int install(bool update, const options& chosen)
    {
        const std::string zip = payload();
        if (zip.empty())
        {
            say("the installer holds no programs", true);
            return 1;
        }
        win::setup_lock lock;
        if (!wait_other_setups(lock))
            return 1;
        // A newer version in place is left as it is, the wizard and the silent installation alike.
        const std::string in_place = version_in_place();
        if (!in_place.empty() && compare_versions(in_place, ALBIREO_TRAINING_VERSION) > 0)
        {
            say("Albireo-Training " + in_place + " is newer than this installer: nothing is done");
            return 0;
        }
        // An update keeps the folder of the installation in place, whatever the options carry.
        const std::string dir = !in_place.empty() ? folder_in_place()
            : chosen.program_dir.empty() ? install_dir() : chosen.program_dir;
        for (const std::string& folder : {dir, chosen.workspace})
        {
            if (folder.empty()) continue;
            const std::wstring problem = folder_problem(folder);
            if (!problem.empty())
            {
                say("installation: " + narrow(problem), true);
                return 1;
            }
        }
        std::string error;
        step(20, tr("step_folders"));
        if (!secure_folder(dir, error, true) || !secure_folder(data_dir(), error, true))
        {
            say("installation: " + error, true);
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
        if (!chosen.workspace.empty() && !secure_folder(chosen.workspace, error, true))
        {
            say("installation: " + error, true);
            return 1;
        }
        write_workspace(chosen.workspace, chosen.take_part);
        const std::string manifest_path = join_path(dir, "training-files.json");
        std::string previous_manifest;
        const bool had_manifest = read_file(manifest_path, previous_manifest, 1 << 20);
        step(60, tr("step_stop"));
        const bool was_running = stop_service();
        std::vector<std::string> written, kept;
        json files = json::array();
        // Puts back the files set aside and removes the new ones; says which could not be put back. A new file that
        // a program still runs from goes aside first, removed at the next start of Windows.
        const auto restore = [&]() {
            bool all = true;
            for (const auto& t : kept)
            {
                if (MoveFileExW(widen(t + ".old").c_str(), widen(t).c_str(), MOVEFILE_REPLACE_EXISTING))
                    continue;
                const std::string held = t + ".failed";
                remove_file(held);
                const bool aside = MoveFileExW(widen(t).c_str(), widen(held).c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
                if (aside && MoveFileExW(widen(t + ".old").c_str(), widen(t).c_str(), MOVEFILE_REPLACE_EXISTING))
                {
                    MoveFileExW(widen(held).c_str(), nullptr, MOVEFILE_DELAY_UNTIL_REBOOT);
                    continue;
                }
                if (aside)
                    MoveFileExW(widen(held).c_str(), widen(t).c_str(), 0);
                say("cannot put back " + t, true);
                all = false;
            }
            for (const auto& t : written)
                if (std::find(kept.begin(), kept.end(), t) == kept.end())
                    remove_file(t);
            if (had_manifest) write_file_atomic(manifest_path, previous_manifest);
            return all;
        };
        step(100, tr("step_copy"));
        try
        {
            dlib::zip_archive_reader reader(zip);
            const size_t count = reader.entries().size();
            size_t done = 0;
            for (const auto& e : reader.entries())
            {
                if (e.name.find('/') != std::string::npos || e.name.find('\\') != std::string::npos ||
                    e.name.empty() || e.name[0] == '.')
                    throw std::runtime_error("unexpected member " + e.name);
                detail(100 + static_cast<int>(600 * ++done / (count ? count : 1)), widen(e.name));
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
            /*
                The uninstaller: this installer without its payload, which the list of the installed
                programs of Windows starts.  The copy that already uninstalls from that folder writes
                nothing over itself.
            */
            const std::string target = join_path(dir, "albireo-training-setup.exe");
            if (_wcsicmp(widen(executable_path()).c_str(), widen(target).c_str()) != 0)
            {
                detail(710, widen(file_name(target)));
                std::string why;
                if (!write_uninstaller(target, why)) throw std::runtime_error(why);
                if (file_exists(target))
                {
                    remove_file(target + ".old");
                    if (!MoveFileExW(widen(target).c_str(), widen(target + ".old").c_str(),
                            MOVEFILE_REPLACE_EXISTING))
                        throw std::runtime_error("cannot set aside " + target);
                    kept.push_back(target);
                }
                if (!MoveFileExW(widen(target + ".new").c_str(), widen(target).c_str(),
                        MOVEFILE_REPLACE_EXISTING))
                    throw std::runtime_error("cannot install " + target);
                written.push_back(target);
                std::string copy;
                json f = json::object();
                f["name"] = std::string("albireo-training-setup.exe");
                f["size"] = static_cast<unsigned long long>(
                    read_file(target, copy, 256 << 20) ? copy.size() : 0);
                f["sha256"] = sha256_hex(copy);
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
        step(730, tr("step_service"));
        bool started = register_service(dir, error);
        // The service answers once it read its state; the wait is cut in seconds so that it shows.
        for (int second = 0; started && second < 120; ++second)
        {
            step(760 + second, tr("step_wait"));
            if (service_answers(1)) break;
            if (second + 1 == 120) started = false;
        }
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
        step(900, tr("step_register"));
        for (const auto& t : kept) remove_file(t + ".old");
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
        register_uninstall(dir, payload_size(zip));
        // The computation left to the choice of the installation; without it the component stays idle.
        if (chosen.take_part)
        {
            json request = json::object(), reply;
            request["type"] = "enable";
            request["on"] = true;
            if (!ask_service(request, reply) || !reply["ok"].as_bool(false))
                say("the computation could not be turned on: turn it on in the window of the component",
                    true);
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
            if (file_exists(t + ".old") && !remove_file(t + ".old"))
                MoveFileExW(widen(t + ".old").c_str(), nullptr, MOVEFILE_DELAY_UNTIL_REBOOT);
        if (!open_window_for_user(window, chosen.open_window ? "--open" : ""))
            tell("the window of the component opens at your next logon, or now by starting " + window);
        step(1000, tr("finish_title"));
        return 0;
    }

    int uninstall()
    {
        win::setup_lock lock;
        if (!wait_other_setups(lock))
            return 1;
        // The folder the installation recorded, which is not the default one when it was chosen.
        const std::string recorded = folder_in_place();
        const std::string dir = recorded.empty() ? install_dir() : recorded;
        json request = json::object(), reply;
        request["type"] = "uninstall";
        step(30, tr("step_roles"));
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
            if (reply["albireo_teachers_left"].as_int(0) > 0)
                say(std::to_string(reply["albireo_teachers_left"].as_int(0)) + " models that Albireo downloaded "
                    "for the dialogues of a distillation stay in Albireo: remove them from its list of models", true);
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
            if (reply["albireo_teachers_left"].as_int(0) > 0)
                say(std::to_string(reply["albireo_teachers_left"].as_int(0)) + " models that Albireo downloaded "
                    "for the dialogues of a distillation stay in Albireo: remove them from its list of models", true);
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
        // The icon of the sessions holds the program it runs: it ends before the files go.
        end_window_of_user();
        stop_service();
        {
            service_handle scm(OpenSCManagerW(nullptr, nullptr, SC_MANAGER_ALL_ACCESS));
            service_handle s(scm.h ? OpenServiceW(scm.h, service_name, DELETE) : nullptr);
            if (s.h) DeleteService(s.h);
        }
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
        step(1000, tr("uninstall_done"));
        say(incomplete ? "Albireo-Training is removed; the messages above say what may remain" :
            "Albireo-Training is removed");
        return incomplete ? 1 : 0;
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
        Whether the folders the page holds can serve: each is weighed by the rule of the component, and the
        two cannot be the same folder, the workspace living inside the one the programs would be removed
        with.
    */
    bool folders_accepted()
    {
        const std::string programs = chosen_programs();
        const std::string work = narrow(ui::text_of(ctl(IDC_WORK)));
        std::wstring problem = wz.update ? std::wstring() : folder_problem(programs);
        if (problem.empty() && !work.empty()) problem = folder_problem(work);
        if (problem.empty() && !work.empty() &&
            (path_inside(work, programs) || path_inside(programs, work)))
            problem = tr("folder_same");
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
            text = fill(wz.newer ? tr("newer_installed") : wz.update ? tr("update_text") : tr("welcome_text"),
                values);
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
            title = wz.removing ? tr("uninstall_progress") : wz.update ? tr("update_progress")
                : tr("progress_title");
            break;
        case P_FINISH:
            if (wz.result == 0)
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
            && !(which == P_WELCOME && wz.newer));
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
        add(IDC_TAKE_PART, ui::checkbox(wz.window, L"", IDC_TAKE_PART, false));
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
        // The window opens from the last page, once the user asked for it.
        chosen.open_window = false;
        const bool update = wz.update;
        if (wz.worker.joinable()) wz.worker.join();
        wz.worker = std::thread([target, removing, update, chosen]() {
            CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
            const int code = removing ? uninstall() : install(update, chosen);
            CoUninitialize();
            PostMessageW(target, WM_DONE, static_cast<WPARAM>(code), 0);
        });
    }

    void finish()
    {
        if (!wz.removing && wz.result == 0 && ui::checked(ctl(IDC_LAUNCH)))
        {
            // The icon runs with the rights of its user: its window is asked for the same way.
            const std::string window = join_path(wz.folder, "albireo-training.exe");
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
                case P_WELCOME: show_page(P_LICENSE); break;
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
        wz.required = payload_size(payload());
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
        the temporary files, whose name is drawn and which must not exist, given to SYSTEM and the
        administrators alone before anything is written in it: no other account can leave a program of its
        own where an elevated copy is started from.  The copy waits for this one to end before it removes
        the files, and takes its own folder away at the next start of Windows.
    */
    bool hand_over_to_temp_copy(const std::vector<std::wstring>& args)
    {
        wchar_t base[MAX_PATH + 1] = L"";
        const DWORD length = GetTempPathW(MAX_PATH + 1, base);
        if (length == 0 || length > MAX_PATH) return false;
        std::string folder;
        try
        {
            for (int attempt = 0; attempt < 8 && folder.empty(); ++attempt)
            {
                const std::string drawn = join_path(narrow(base),
                    "albireo-training-uninstall-" + to_hex(random_bytes(8)));
                if (dir_exists(drawn) || file_exists(drawn)) continue;
                if (CreateDirectoryW(widen(drawn).c_str(), nullptr)) folder = drawn;
            }
        }
        catch (const std::exception&)
        {
            return false;
        }
        std::string error;
        if (folder.empty()) return false;
        const std::wstring copy = widen(join_path(folder, "albireo-training-setup.exe"));
        if (!secure_folder(folder, error, true) ||
            !CopyFileW(widen(executable_path()).c_str(), copy.c_str(), TRUE))
        {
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
        wchar_t base[MAX_PATH + 1] = L"";
        const DWORD length = GetTempPathW(MAX_PATH + 1, base);
        // Only a copy that does lie under the temporary files takes itself away.
        if (length == 0 || length > MAX_PATH || !path_inside(self, narrow(base))) return;
        MoveFileExW(widen(self).c_str(), nullptr, MOVEFILE_DELAY_UNTIL_REBOOT);
        MoveFileExW(widen(parent_path(self)).c_str(), nullptr, MOVEFILE_DELAY_UNTIL_REBOOT);
    }
}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int)
{
    // The installer runs elevated from any folder: what it loads comes from System32 alone.
    SetDllDirectoryW(L"");
    SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32);
    int count = 0;
    std::vector<std::wstring> args;
    LPWSTR* given = CommandLineToArgvW(GetCommandLineW(), &count);
    for (int i = 1; given && i < count; ++i) args.push_back(given[i]);
    if (given) LocalFree(given);
    bool update = false, remove = false, from_temp = false;
    int language = -1;
    unsigned long parent = 0;
    std::string program_dir, workspace;
    for (size_t i = 0; i < args.size(); ++i)
    {
        const std::wstring& a = args[i];
        if (_wcsicmp(a.c_str(), L"/silent") == 0) silent = true;
        else if (_wcsicmp(a.c_str(), L"/update") == 0) update = true;
        else if (_wcsicmp(a.c_str(), L"/uninstall") == 0) remove = true;
        else if (_wcsicmp(a.c_str(), L"/from-temp") == 0) from_temp = true;
        else if (_wcsicmp(a.c_str(), L"/parent") == 0 && i + 1 < args.size())
            parent = std::wcstoul(args[i + 1].c_str(), nullptr, 10);
        else if (_wcsicmp(a.c_str(), L"/dir") == 0 && i + 1 < args.size()) program_dir = narrow(args[i + 1]);
        else if (_wcsicmp(a.c_str(), L"/workspace") == 0 && i + 1 < args.size())
            workspace = narrow(args[i + 1]);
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
    choose_language(language >= 0 ? language : language_of_windows());
    if (!elevated())
    {
        say(narrow(tr("need_admin")), true);
        return 5;
    }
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
    // The uninstaller that stays in the folder of the programs cannot remove its own file.
    if (remove && !from_temp && path_inside(executable_path(), install_dir()) &&
        hand_over_to_temp_copy(args))
        return 0;
    if (from_temp)
    {
        wait_for_parent(parent);
        forget_temp_copy();
    }
    int code = 1;
    if (silent)
    {
        CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
        // An update keeps the options of the installation in place; a new one takes the defaults.
        options chosen = version_in_place().empty() ? options() : installed_options();
        // The folders a silent installation names, which an installation in place keeps otherwise.
        if (!program_dir.empty()) chosen.program_dir = program_dir;
        if (!workspace.empty()) chosen.workspace = workspace;
        // A silent installation leaves the window closed.
        chosen.open_window = false;
        code = remove ? uninstall() : install(update, chosen);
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
