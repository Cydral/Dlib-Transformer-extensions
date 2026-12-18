// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    albireo-training: the icon of the component in the notification area, the agent of the session, and the
    window of the component.
        albireo-training                 the icon, started in every session by the Run key
        albireo-training --open          the icon with the window open, or the window alone when the
                                         icon is already at work in the session
        albireo-training --replace --updated <version>
                                         the icon of a program an update replaced, which the icon
                                         at work starts once the service of the same version
                                         answers: it takes the place of that icon and tells once
                                         which version gave way
        albireo-training --window [--page <name>]
                                         the window of the component (windows/window_host.h), a
                                         process of its own, never elevated
        albireo-training --confirm <name> <action>
                                         elevated through the prompt of Windows from the window:
                                         takes a change the window of an account staged at the
                                         service (D20), checks it, sends it at once without a
                                         dialog (D21), and ends
        albireo-training --accelerator auto|cpu|cpu-avx2|cuda|openvino
                                         elevated through the prompt of Windows from the menu
                                         Accelerator of the icon: asks the service for that engine
                                         of the worker, and ends
    The agent reports to the service, every 500 ms, the age of the last input of the session
    (GetLastInputInfo) and whether a program runs in full screen or a presentation is shown
    (SHQueryUserNotificationState). Closing the icon ends the agent: the service then counts the
    session as active and, waiting for the idle time, computes nothing while it stays open.
    The menu of the icon opens the window, on the page of an update or of the component when it is
    one of theirs, checks the updates, chooses the engine of the worker (Accelerator), commands the
    service and quits; what it cannot do itself goes to the window, which shows it in its pages rather
    than in boxes of messages.
*/
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#include <windowsx.h>
#include <shlobj.h>
#include <atomic>
#include <cstring>
#include <ctime>
#include <map>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include "../../albireo/common/json.h"
#include "../../albireo/common/platform.h"
#include "../../albireo/windows/pe_version.h"
#include "../common/status_parts.h"
#include "../common/version.h"
#include "resource.h"
#include "service_ask.h"
#include "service_pipe.h"
#include "setup_lock.h"
#include "window_host.h"
#include "model/icon_view.h"
#include "model/layout.h"
#include "model/texts.h"

using namespace albireo;
using namespace albireo::training;

namespace
{
    const UINT tray_message = WM_APP + 1;
    // An instance started again asks the one at work to show its window, and leaves.
    const UINT open_message = WM_APP + 2;
    // A new icon asks the one at work to leave its place to it (--replace), after an update of its program.
    const UINT replace_message = WM_APP + 3;
    // The end of a command of the service from the menu of the icon (control_service()).
    const UINT service_message = WM_APP + 4;
    // The end of a choice of the accelerator from the menu of the icon (choose_accelerator()); WM_APP + 6 is the one
    // of an elevated start of the window (window_host.h).
    const UINT accelerator_message = WM_APP + 7;
    // A reading of the service that the thread of the readings made (reader()).
    const UINT state_message = WM_APP + 8;
    const wchar_t* const tray_class = window_host::tray_class;

    // The window of the icon at work in the session: at the top level, or among the windows of messages alone,
    // where the first builds of the icon made it.
    HWND find_tray()
    {
        const HWND top = FindWindowW(tray_class, nullptr);
        return top != nullptr ? top : FindWindowExW(HWND_MESSAGE, nullptr, tray_class, nullptr);
    }
    // The reading of the service by the icon, and the blinking of the icon while the component computes.
    const UINT_PTR state_timer = 3, blink_timer = 4;
    enum { id_open = 100, id_quit, id_update, id_check, id_check_failure, id_download, id_service_start,
           id_service_stop, id_service_restart, id_about, id_accel_auto, id_accel_cpu, id_accel_avx2, id_accel_cuda,
           id_accel_openvino };

    // ------------------------------------------------------------------------------------------
    // Texts: en, fr, de, it, es.

    int language()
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

    std::wstring tr(const std::string& key)
    {
        return widen(window_model::text(key, static_cast<window_model::language>(language())));
    }

    // A text of the table with its marks replaced by their values (window_model::say()).
    std::wstring say(const char* key, std::initializer_list<std::pair<const char*, std::string>> values)
    {
        return widen(window_model::say(key, static_cast<window_model::language>(language()), values));
    }

    using win::ask_service;

    std::atomic<bool> ending(false);

    /*
        The threads of the icon (0.10.0): the agent, which tells the service the inputs of the session, and the reader
        of the state of the service. Each keeps a handle of itself, through which the end of the icon cancels a request
        the service does not answer (end_thread()), and says when it ended.
    */
    std::atomic<void*> agent_handle{nullptr}, reader_handle{nullptr};
    std::atomic<bool> agent_done{false}, reader_done{false};

    void* this_thread()
    {
        HANDLE h = nullptr;
        if (!DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &h, 0, FALSE,
                DUPLICATE_SAME_ACCESS))
            return nullptr;
        return h;
    }

    // Ends a thread of the icon: its requests are cancelled until it ends, ten seconds at most, after which it ends
    // with the process.
    void end_thread(std::thread& t, std::atomic<void*>& handle, std::atomic<bool>& done)
    {
        const ULONGLONG deadline = GetTickCount64() + 10000;
        while (t.joinable() && !done && GetTickCount64() < deadline)
        {
            if (void* h = handle.load())
                CancelSynchronousIo(static_cast<HANDLE>(h));
            Sleep(20);
        }
        if (t.joinable())
        {
            if (done)
                t.join();
            else
                t.detach();
        }
        if (void* h = handle.exchange(nullptr))
            CloseHandle(static_cast<HANDLE>(h));
    }

    void agent()
    {
        agent_handle = this_thread();
        HANDLE pipe = INVALID_HANDLE_VALUE;
        while (!ending)
        {
            if (pipe == INVALID_HANDLE_VALUE)
                pipe = win::open_service_pipe(L"\\\\.\\pipe\\albireo-training-agent", GENERIC_WRITE);
            LASTINPUTINFO input = {};
            input.cbSize = sizeof(input);
            // Without the time of the last input, nothing is reported: the service then counts the session as active.
            if (pipe != INVALID_HANDLE_VALUE && GetLastInputInfo(&input))
            {
                QUERY_USER_NOTIFICATION_STATE state = QUNS_ACCEPTS_NOTIFICATIONS;
                SHQueryUserNotificationState(&state);
                json m = json::object();
                m["type"] = "input";
                m["idle_ms"] = static_cast<long long>(GetTickCount() - input.dwTime);
                m["busy"] = state == QUNS_BUSY || state == QUNS_RUNNING_D3D_FULL_SCREEN ||
                            state == QUNS_PRESENTATION_MODE;
                channel ch = handle_channel(pipe, pipe, 4096);
                if (!ch.send(m.dump()))
                {
                    CloseHandle(pipe);
                    pipe = INVALID_HANDLE_VALUE;
                }
            }
            Sleep(500);
        }
        if (pipe != INVALID_HANDLE_VALUE) CloseHandle(pipe);
        agent_done = true;
    }

    /*
        The readings of the status of the service (0.10.0), made by a thread of their own so that the thread of the
        icon, its menu included, never waits for a service that accepts the connection and does not answer: a reading
        that read_state() asks for (read_now) waits five seconds at most, and the icon takes it once the reader posts
        it (take_state()). A service that answers without the state of the computation is starting: an update may
        still be under way, and the reading counts as no answer.
    */
    HANDLE read_now = nullptr;
    std::mutex reading_m;
    json reading;

    // known: the revision of the status the reader holds (0.10.0), empty for the whole status.
    bool read_status(json& s, const std::string& known)
    {
        json request = json::object();
        request["type"] = "status";
        if (!known.empty())
            request["known"] = known;
        try
        {
            return win::ask_service_within(request, s, 5) && s.contains("compute");
        }
        catch (const std::exception&)
        {
            return false;
        }
    }

    void reader(HWND tray)
    {
        reader_handle = this_thread();
        // The status held and its revision (0.10.0, common/status_parts.h): the service answers the live members alone
        // while the revision holds.
        json held;
        std::string revision;
        while (!ending)
        {
            if (WaitForSingleObject(read_now, 1000) != WAIT_OBJECT_0 || ending)
                continue;
            json s;
            bool answered = read_status(s, revision) && albireo::training::take_status(held, revision, s);
            // A short answer of another revision than the one held: the whole status at once.
            if (!answered && s.is_object() && s["unchanged"].as_bool(false))
                answered = read_status(s, std::string()) && albireo::training::take_status(held, revision, s);
            if (!answered)
            {
                held = json();
                revision.clear();
            }
            {
                std::lock_guard<std::mutex> lock(reading_m);
                reading = answered ? held : json();
            }
            PostMessageW(tray, state_message, 0, 0);
        }
        reader_done = true;
    }

    /*
        The icon of the notification area, drawn as Albireo draws its own: its frame at rest, lit while the
        component computes, gray while the service does not answer or the component is off, marked while an
        update is ready to install, the component off or not. While it computes, the icon shows its frame at rest
        and its lit frame in turn, 600 ms each, when Windows plays its animations; while an update installs, its
        gray and its frame at rest, the tooltip naming the step the installer wrote (window_model::view_of_icon()).
        Its tooltip names the product, its version and what it does. Its menu checks the updates at once and says
        in a few words what the last check found. The icon reads the service every five seconds, and
        the size and the time of writing of its program file once a minute, the version in its bytes when
        they changed: once an update replaced the program and the service of that version answers, the
        installation completed, and the icon starts the new program once, which takes its place (--replace)
        and tells the user once (--updated). An icon the shell did not take is added again at each reading.
    */
    enum { frame_rest, frame_busy, frame_off, frame_update, frame_count };
    const int frame_ids[frame_count] = {IDI_TRAY, IDI_TRAY_BUSY, IDI_TRAY_OFF, IDI_TRAY_UPDATE};
    const UINT blink_ms = 600, state_ms = 5000;
    const UINT taskbar_created = RegisterWindowMessageW(L"TaskbarCreated");

    struct notification_icon
    {
        NOTIFYICONDATAW nid = {};
        HICON frames[frame_count] = {};
        int frames_size = 0, shown = -1, rest = frame_off, lit = frame_off;
        bool blinking = false, lit_now = false;
        bool added = false;           // the shell took the icon
        bool version_4 = false;       // the shell sends the events of the version 4 (WM_CONTEXTMENU)
        std::wstring tip;
        ULONGLONG version_checked = 0;
        unsigned long long file_size = 0, file_time = 0;
        std::string file_version;     // the version of the program file, as its size and its time last read it
        std::string relaunched;       // the version whose program this icon started
        std::string updated_from;     // the version an update replaced, told once the service answers
        std::string ready;            // the version of an update ready to install
        bool ready_automatic = false; // whether it installs at the next start of the service, from the menu alone else
        std::string update_cut;       // an update cut before its end, which the installer settles (0.9.0)
        std::string check, check_error;   // what the last check of the updates says (window_model::icon_view)
        std::string download;         // the version whose download waits for a connection that is not metered
        // The menu Accelerator (window_model::icon_view): the choice of the settings, the engine, whether it runs,
        // why each engine that cannot run cannot, and when an engine set aside for a while is tried again.
        std::string accelerator, engine;
        std::map<std::string, std::string> engine_problems;
        std::map<std::string, long long> retry_minutes;
        bool engine_running = false;
        ULONGLONG fast_until = 0;     // after a check asked from the menu, the service read every second until then
        /*
            A check asked from the menu, whose outcome a notification tells once it ends (0.9.0), as the icon of Albireo
            does: when it was asked, and whether the service was seen checking since.
        */
        ULONGLONG check_asked = 0;
        bool check_seen_running = false;
    } icon;

    void announce_check();

    HICON frame_icon(int f)
    {
        const int size = GetSystemMetrics(SM_CXSMICON);
        if (size != icon.frames_size)
        {
            for (HICON& h : icon.frames)
            {
                if (h) DestroyIcon(h);
                h = nullptr;
            }
            icon.frames_size = size;
        }
        if (!icon.frames[f])
            icon.frames[f] = static_cast<HICON>(LoadImageW(GetModuleHandleW(nullptr), MAKEINTRESOURCEW(frame_ids[f]),
                IMAGE_ICON, size, size, LR_DEFAULTCOLOR));
        return icon.frames[f];
    }

    // Every change gives the shell the tooltip again with NIF_SHOWTIP: an icon of the version 4 without it shows
    // an empty bubble on Windows 11.
    void modify_icon(UINT flags)
    {
        icon.nid.uFlags = flags | NIF_TIP | NIF_SHOWTIP;
        Shell_NotifyIconW(NIM_MODIFY, &icon.nid);
    }

    void show_frame(int f)
    {
        if (f == icon.shown) return;
        icon.shown = f;
        icon.nid.hIcon = frame_icon(f);
        modify_icon(NIF_ICON);
    }

    // Whether Windows plays its animations (Settings, Accessibility, Visual effects), which the blinking follows.
    bool animations_on()
    {
        BOOL on = TRUE;
        return !SystemParametersInfoW(SPI_GETCLIENTAREAANIMATION, 0, &on, 0) || on != FALSE;
    }

    void set_icon(int rest, int lit, bool working)
    {
        icon.rest = rest;
        icon.lit = lit;
        const bool blink = working && animations_on();
        if (blink != icon.blinking)
        {
            icon.blinking = blink;
            icon.lit_now = blink;
            if (blink) SetTimer(icon.nid.hWnd, blink_timer, blink_ms, nullptr);
            else KillTimer(icon.nid.hWnd, blink_timer);
        }
        show_frame(blink ? (icon.lit_now ? lit : rest) : working ? lit : rest);
    }

    void blink_icon()
    {
        if (!icon.blinking) return;
        icon.lit_now = !icon.lit_now;
        show_frame(icon.lit_now ? icon.lit : icon.rest);
    }

    // The product and its version first, then what it does; the shell keeps 127 characters, the first line stays.
    void set_tooltip(const std::wstring& state)
    {
        std::wstring t = L"Albireo-Training " + widen(ALBIREO_TRAINING_VERSION);
        if (!state.empty())
            t += L"\n" + state;
        if (t.size() > 127)
            t.resize(127);
        icon.tip = t;
        if (t == icon.nid.szTip) return;
        wcsncpy(icon.nid.szTip, t.c_str(), 127);
        icon.nid.szTip[127] = 0;
        modify_icon(0);
    }

    // Adds the icon to the notification area, at the start, when Explorer starts again and while the shell did not
    // take it, as it stands; an icon the shell took without saying so goes first.
    void add_icon(HWND h)
    {
        Shell_NotifyIconW(NIM_DELETE, &icon.nid);
        icon.nid = NOTIFYICONDATAW();
        icon.nid.cbSize = sizeof(icon.nid);
        icon.nid.hWnd = h;
        icon.nid.uID = 1;
        icon.nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP | NIF_SHOWTIP;
        icon.nid.uCallbackMessage = tray_message;
        if (icon.shown < 0) icon.shown = frame_off;
        icon.nid.hIcon = frame_icon(icon.shown);
        if (icon.tip.empty()) icon.tip = L"Albireo-Training " + widen(ALBIREO_TRAINING_VERSION);
        wcsncpy(icon.nid.szTip, icon.tip.c_str(), 127);
        icon.nid.szTip[127] = 0;
        icon.added = Shell_NotifyIconW(NIM_ADD, &icon.nid) != FALSE;
        icon.nid.uVersion = NOTIFYICON_VERSION_4;
        icon.version_4 = icon.added && Shell_NotifyIconW(NIM_SETVERSION, &icon.nid) != FALSE;
    }

    // The program file of the icon in its folder, whatever name an update set the one that runs aside under.
    std::string program_file()
    {
        return join_path(parent_path(executable_path()), "albireo-training.exe");
    }

    /*
        The version of the program file of the icon, read once a minute at most, and from the bytes of the file
        only when its size or its time of writing changed: the loader of Windows answers for the program that
        runs, under the path an update gave the new file. The file read first is the program that runs.
    */
    std::string program_file_version()
    {
        const ULONGLONG now = GetTickCount64();
        if (icon.version_checked && now - icon.version_checked < 60000) return icon.file_version;
        icon.version_checked = now;
        WIN32_FILE_ATTRIBUTE_DATA a = {};
        if (!GetFileAttributesExW(widen(program_file()).c_str(), GetFileExInfoStandard, &a))
            return icon.file_version;
        const unsigned long long size = static_cast<unsigned long long>(a.nFileSizeHigh) << 32 | a.nFileSizeLow,
            written = static_cast<unsigned long long>(a.ftLastWriteTime.dwHighDateTime) << 32 |
                a.ftLastWriteTime.dwLowDateTime;
        if (size == icon.file_size && written == icon.file_time) return icon.file_version;
        // A file that cannot be read now (held by a scanner) is read again at the next minute.
        std::string bytes;
        const bool first = icon.file_time == 0;
        if (!first && !read_file(program_file(), bytes, 64u << 20)) return icon.file_version;
        icon.file_size = size;
        icon.file_time = written;
        icon.file_version = first ? std::string(ALBIREO_TRAINING_VERSION) : albireo::pe_file_version(bytes);
        return icon.file_version;
    }

    /*
        The progress of an update that the installer writes in the data folder, which the users read and SYSTEM and
        the administrators alone write; null without it. runs tells whether the process it names still runs, a
        process that refuses to be opened being one that runs.
    */
    json read_update_progress(bool& runs)
    {
        runs = false;
        PWSTR folder = nullptr;
        std::string data;
        if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_ProgramData, 0, nullptr, &folder)) && folder)
            data = narrow(folder);
        if (folder)
            CoTaskMemFree(folder);
        std::string text;
        if (data.empty() ||
                !read_file(join_path(join_path(data, "Albireo-Training"), "setup-progress.json"), text, 4096))
            return json();
        const json p = json::parse_or_null(text);
        const long long pid = p["pid"].as_int(0);
        if (pid > 0 && pid <= 0xFFFFFFFFll)
        {
            const HANDLE h = OpenProcess(SYNCHRONIZE, FALSE, static_cast<DWORD>(pid));
            runs = h ? WaitForSingleObject(h, 0) == WAIT_TIMEOUT : GetLastError() == ERROR_ACCESS_DENIED;
            if (h)
                CloseHandle(h);
        }
        return p;
    }

    /*
        Whether an installation of the component runs: the progress it writes names a process that still runs, and
        changed within ten minutes or started within the hour, as the icon counts it (window_model::view_of_icon()),
        so that a progress an installation cut short left behind holds nothing; or, for SYSTEM and the
        administrators alone, whom it lets read it, the mutex of the installations is held.
    */
    bool installation_under_way()
    {
        bool runs = false;
        const json p = read_update_progress(runs);
        const long long now = static_cast<long long>(std::time(nullptr));
        const long long changed = p["time"].as_int(0), started = p["started"].as_int(0);
        const bool recent = (changed > 0 && now - changed < 600) || (started > 0 && now - started < 3600);
        return (runs && recent) || win::setup_running();
    }

    int frame_of(albireo::training::window_model::icon_frame f)
    {
        using albireo::training::window_model::icon_frame;
        return f == icon_frame::busy ? frame_busy : f == icon_frame::off ? frame_off :
            f == icon_frame::update ? frame_update : frame_rest;
    }

    // The state of the icon under the product and its version, then the update ready to install.
    std::wstring tooltip_of(const albireo::training::window_model::icon_view& v)
    {
        std::wstring t;
        if (v.state == "tip_installing")
        {
            std::wstring step = tr("install_step_" + v.step);
            if (v.percent >= 0)
                step += L", " + std::to_wstring(v.percent) + L" %";
            t = say("tip_installing", {{"{v}", v.version}, {"{s}", narrow(step)}});
        }
        else if (v.state == "update_installing")
        {
            t = say("update_installing", {{"{v}", v.version}});
        }
        else
        {
            t = tr(v.state);
        }
        if (!v.ready.empty())
            t += L"\n" + say(v.ready_automatic ? "update_ready" : "update_ready_menu", {{"{v}", v.ready}});
        return t;
    }

    void take_state();

    // Asks the reader for a reading of the service, which the icon takes once made; without the reader, made here.
    void read_state()
    {
        if (read_now)
        {
            SetEvent(read_now);
            return;
        }
        json s;
        const bool answered = read_status(s, std::string());
        {
            std::lock_guard<std::mutex> lock(reading_m);
            reading = answered ? s : json();
        }
        take_state();
    }

    // The service as the icon tells it, an update under way while the service is away, and an update of the program,
    // which the new icon takes over: from the last reading.
    void take_state()
    {
        if (!icon.added)
            add_icon(icon.nid.hWnd);
        json s;
        {
            std::lock_guard<std::mutex> lock(reading_m);
            s = reading;
        }
        const bool answered = s.is_object();
        bool runs = false;
        const json progress = answered ? json() : read_update_progress(runs);
        const albireo::training::window_model::icon_view view = albireo::training::window_model::view_of_icon(
            answered ? s : json(), progress, static_cast<long long>(std::time(nullptr)), runs);
        icon.ready = view.ready;
        icon.ready_automatic = view.ready_automatic;
        // An update cut is kept while the service is away, so that its start goes to the installer, which settles it.
        if (answered)
            icon.update_cut = view.update_cut;
        icon.check = view.check;
        icon.check_error = view.check_error;
        // A check asked from the menu is told once the service has run it, or two minutes after it was asked.
        if (icon.check_asked != 0)
        {
            if (view.check == "checking")
                icon.check_seen_running = true;
            const ULONGLONG waited = GetTickCount64() - icon.check_asked;
            if ((view.check != "checking" && (icon.check_seen_running || waited > 5000)) || waited > 120000)
                announce_check();
        }
        icon.download = view.download;
        icon.accelerator = view.accelerator;
        icon.engine = view.engine;
        icon.engine_running = view.engine_running;
        icon.engine_problems = view.engine_problems;
        icon.retry_minutes = view.retry_minutes;
        if (!answered)
        {
            set_icon(frame_of(view.first), frame_of(view.second), view.blink);
            set_tooltip(tooltip_of(view));
            return;
        }
        // A program an update replaced takes over once the service of its version answers, which says that the
        // installation completed: an installation that puts the former version back finds its file free.
        const std::string replaced = program_file_version();
        if (compare_versions(replaced, ALBIREO_TRAINING_VERSION) > 0 &&
                compare_versions(s["version"].as_string(), replaced) == 0 && icon.relaunched != replaced)
        {
            icon.relaunched = replaced;
            const std::wstring exe = widen(program_file());
            std::wstring line = L"\"" + exe + L"\" --replace --updated " + widen(ALBIREO_TRAINING_VERSION);
            STARTUPINFOW si = {};
            si.cb = sizeof(si);
            PROCESS_INFORMATION pi = {};
            if (CreateProcessW(exe.c_str(), &line[0], nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi))
            {
                CloseHandle(pi.hThread);
                CloseHandle(pi.hProcess);
            }
        }
        if (!icon.updated_from.empty())
        {
            NOTIFYICONDATAW n = icon.nid;
            n.uFlags = NIF_INFO | NIF_TIP | NIF_SHOWTIP;
            std::wstring text = tr("updated_text");
            const auto put = [&](const std::wstring& mark, const std::wstring& value) {
                const size_t at = text.find(mark);
                if (at != std::wstring::npos) text.replace(at, mark.size(), value);
            };
            put(L"{o}", widen(icon.updated_from));
            put(L"{v}", widen(ALBIREO_TRAINING_VERSION));
            wcsncpy(n.szInfoTitle, tr("updated_title").substr(0, 63).c_str(), 63);
            n.szInfoTitle[63] = 0;
            wcsncpy(n.szInfo, text.substr(0, 255).c_str(), 255);
            n.szInfo[255] = 0;
            n.dwInfoFlags = NIIF_INFO | NIIF_RESPECT_QUIET_TIME;
            Shell_NotifyIconW(NIM_MODIFY, &n);
            icon.updated_from.clear();
        }
        set_icon(frame_of(view.first), frame_of(view.second), view.blink);
        set_tooltip(tooltip_of(view));
    }

    // A notice of the icon in the notification area, which Windows shows and keeps in its center of notifications.
    void notify(const std::wstring& title, const std::wstring& text)
    {
        NOTIFYICONDATAW n = icon.nid;
        // The tooltip goes with every change, as modify_icon() gives it.
        n.uFlags = NIF_INFO | NIF_TIP | NIF_SHOWTIP;
        wcsncpy(n.szInfoTitle, title.substr(0, 63).c_str(), 63);
        n.szInfoTitle[63] = 0;
        wcsncpy(n.szInfo, text.substr(0, 255).c_str(), 255);
        n.szInfo[255] = 0;
        n.dwInfoFlags = NIIF_INFO | NIIF_RESPECT_QUIET_TIME;
        Shell_NotifyIconW(NIM_MODIFY, &n);
    }

    /*
        The outcome of a check asked from the menu, told once in a notification (0.9.0): up to date, with the version of
        this program, an update ready to install, or why the check failed, in the words of the menu.
    */
    void announce_check()
    {
        icon.check_asked = 0;
        icon.check_seen_running = false;
        if (!icon.ready.empty())
            notify(L"Albireo-Training", say(icon.ready_automatic ? "notify_update_ready" : "notify_update_ready_menu",
                {{"{v}", icon.ready}}));
        else if (icon.check == "up_to_date")
            notify(L"Albireo-Training", say("notify_up_to_date", {{"{v}", ALBIREO_TRAINING_VERSION}}));
        else if (icon.check == "off")
            notify(L"Albireo-Training", tr("notify_check_off"));
        else if (!icon.check.empty() && icon.check != "checking")
            notify(L"Albireo-Training", tr("check_" + icon.check));
    }

    /*
        The window of the component, a process of this program (--window), on the page named, without elevation: a
        change that needs the rights of an administrator asks for them when it is confirmed (D20). An installation under
        way replaces the program: the window waits for its end, which the tooltip of the icon follows.
    */
    // The window on a page, or on the page it showed last for none (0.9.0).
    void open_window(const std::string& page = std::string())
    {
        if (installation_under_way())
        {
            notify(L"Albireo-Training", tr("tip_installing_wait"));
            return;
        }
        window_host::start(page);
    }

    /*
        The installer of the folder of the service runs a command of the service (/service start, stop or
        restart) with the consent of an administrator, and the icon waits for it, half an hour at most; false when
        that installer is not there. The installer tells by itself what it could not do.
    */
    bool installer_command(const std::string& action)
    {
        const std::wstring folder = win::service_folder();
        if (folder.empty())
            return false;
        const std::wstring setup = folder + L"\\albireo-training-setup.exe";
        const DWORD attributes = GetFileAttributesW(setup.c_str());
        if (attributes == INVALID_FILE_ATTRIBUTES || (attributes & FILE_ATTRIBUTE_DIRECTORY))
            return false;
        // The prompt of the elevation is work of the shell, which asks for COM in a single-threaded apartment.
        const HRESULT com = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
        SHELLEXECUTEINFOW info = {};
        info.cbSize = sizeof(info);
        info.fMask = SEE_MASK_NOCLOSEPROCESS | SEE_MASK_NOASYNC;
        info.lpVerb = L"runas";
        info.lpFile = setup.c_str();
        const std::wstring params = L"/service " + widen(action);
        info.lpParameters = params.c_str();
        // The installer opens no window of its own here, and the boxes of its messages must show.
        info.nShow = SW_SHOWNORMAL;
        /*
            The command ends within minutes: the settling of an update cut (ten minutes at most for its service to
            answer, three for the stop of the way back), the stop of the service (three minutes), its start (one
            minute); the menu waits for its end, half an hour at most.
        */
        if (ShellExecuteExW(&info) && info.hProcess)
        {
            WaitForSingleObject(info.hProcess, 30 * 60 * 1000);
            CloseHandle(info.hProcess);
        }
        if (SUCCEEDED(com))
            CoUninitialize();
        return true;
    }

    // One command of the service at a time, from the menu of the icon.
    std::atomic<bool> service_command_running{false};
    // One choice of the accelerator at a time.
    std::atomic<bool> accelerator_running{false};

    /*
        Hands a choice of the menu Accelerator to the program of the component, elevated through the prompt of
        Windows (window_host::change_accelerator()), on a thread of its own: the icon is told whether the service did
        not take it (1), a declined prompt saying nothing.
    */
    void choose_accelerator(const std::string& value, HWND h)
    {
        if (accelerator_running.exchange(true))
            return;
        std::thread([value, h]() {
            const int code = window_host::change_accelerator(value, h);
            accelerator_running = false;
            PostMessageW(h, accelerator_message, code == 1 || code == 2 ? 1 : 0, 0);
        }).detach();
    }

    /*
        The menu Accelerator: the automatic engine, the engines of the processor and those of the devices, each grayed
        where the processor, the installation or the computer lacks what it needs, the choice of the settings checked;
        under them, grayed, the engine in use or the one of the next start, then why the engine chosen cannot run and
        why an engine set aside after a failure waits. The whole menu is grayed while the service gives no choice.
    */
    HMENU accelerator_menu()
    {
        HMENU m = CreatePopupMenu();
        const std::string chosen = icon.accelerator;
        const UINT known = chosen.empty() ? MF_GRAYED : 0;
        const auto problem = [](const std::string& variant) {
            const auto p = icon.engine_problems.find(variant);
            return p == icon.engine_problems.end() ? std::string() : p->second;
        };
        const auto absent = [&problem](const std::string& variant) {
            const std::string p = problem(variant);
            return p == "processor" || p == "missing" || p == "device";
        };
        AppendMenuW(m, MF_STRING | known | (chosen == "auto" ? MF_CHECKED : 0), id_accel_auto,
            tr("accel_auto").c_str());
        const struct { const char* variant; UINT id; } engines[] = {{"cpu", id_accel_cpu}, {"cpu-avx2", id_accel_avx2},
            {"cuda", id_accel_cuda}, {"openvino", id_accel_openvino}};
        for (const auto& e : engines)
            AppendMenuW(m, MF_STRING | (chosen.empty() || absent(e.variant) ? MF_GRAYED : 0) |
                (chosen == e.variant ? MF_CHECKED : 0), e.id, tr(window_model::engine_text(e.variant)).c_str());
        if (chosen.empty())
            return m;
        AppendMenuW(m, MF_SEPARATOR, 0, nullptr);
        std::wstring engine = tr("accel_no_engine");
        if (!icon.engine.empty())
            engine = say(icon.engine_running ? "accel_running" : "accel_next",
                {{"{e}", narrow(tr(window_model::engine_text(icon.engine)))}});
        AppendMenuW(m, MF_STRING | MF_GRAYED, 0, engine.c_str());
        // An engine set aside for a while says when it is tried again, another failure waits for a change.
        for (const auto& e : engines)
        {
            const std::string p = problem(e.variant);
            if (p.empty() || (e.variant != chosen && p != "retry" && p != "failed"))
                continue;
            const std::string key = "accel_problem_" + p;
            const auto minutes = icon.retry_minutes.find(e.variant);
            AppendMenuW(m, MF_STRING | MF_GRAYED, 0, say(key.c_str(),
                {{"{e}", narrow(tr(window_model::engine_text(e.variant)))},
                 {"{m}", std::to_string(minutes == icon.retry_minutes.end() ? 10 : minutes->second)}}).c_str());
        }
        return m;
    }

    /*
        Starts, stops or restarts the service through its manager, which an administrator whose token holds that
        right can do. Without that right, which the installer gives no interactive user (0.12.0), or when the
        service does not stop within half a minute, the installer of the folder of the service does it with the
        consent of an administrator, ending a service that does not stop. A start or a restart while an update cut
        before its end holds the service goes to that installer at once, which settles the update first (0.9.0). On
        a thread of its own, so that the icon answers meanwhile; the icon is told the outcome: 0 done or handed to
        the installer, 1 no installer to hand it to, 2 a service an administrator disabled.
    */
    void control_service(const std::string& action, HWND h, bool settle)
    {
        if (service_command_running.exchange(true))
            return;
        std::thread([action, h, settle]() {
            bool done = false, disabled = false;
            const SC_HANDLE scm = settle && action != "stop" ? nullptr : OpenSCManagerW(nullptr, nullptr,
                SC_MANAGER_CONNECT);
            const SC_HANDLE s = scm ? OpenServiceW(scm, L"AlbireoTraining", SERVICE_START | SERVICE_STOP |
                SERVICE_QUERY_STATUS) : nullptr;
            if (s)
            {
                done = true;
                if (action != "start")
                {
                    SERVICE_STATUS st = {};
                    done = ControlService(s, SERVICE_CONTROL_STOP, &st) != FALSE ||
                        GetLastError() == ERROR_SERVICE_NOT_ACTIVE;
                    for (int i = 0; done && i < 300; ++i)
                    {
                        if (QueryServiceStatus(s, &st) && st.dwCurrentState == SERVICE_STOPPED)
                            break;
                        Sleep(100);
                    }
                    done = done && QueryServiceStatus(s, &st) && st.dwCurrentState == SERVICE_STOPPED;
                }
                if (done && action != "stop")
                {
                    done = StartServiceW(s, 0, nullptr) != FALSE || GetLastError() == ERROR_SERVICE_ALREADY_RUNNING;
                    disabled = !done && GetLastError() == ERROR_SERVICE_DISABLED;
                }
                CloseServiceHandle(s);
            }
            if (scm)
                CloseServiceHandle(scm);
            WPARAM outcome = 0;
            if (disabled)
                outcome = 2;
            else if (!done && !installer_command(action))
                outcome = 1;
            service_command_running = false;
            PostMessageW(h, service_message, outcome, 0);
        }).detach();
    }

    LRESULT CALLBACK tray_proc(HWND h, UINT msg, WPARAM wp, LPARAM lp)
    {
        if (msg == open_message)
        {
            open_window();
            return 0;
        }
        /*
            What an elevated start of the window asks the icon to open with the rights of the user of the session
            (window_host::tray_open_window): the window on a page, nothing else, whoever posts it.
        */
        if (msg == window_host::tray_open_window)
        {
            // A rank out of the pages opens the window on the page it showed last (0.9.0).
            open_window(wp < static_cast<WPARAM>(window_model::page_count) ?
                std::string(window_model::page_name(static_cast<window_model::page>(wp))) : std::string());
            return 0;
        }
        if (msg == accelerator_message)
        {
            if (wp == 1)
                notify(tr("accel_menu"), tr("accel_failed"));
            // The engine the service now gives shows at once: the icon reads it every second for half a minute.
            icon.fast_until = GetTickCount64() + 30000;
            SetTimer(h, state_timer, 1000, nullptr);
            read_state();
            return 0;
        }
        if (msg == service_message)
        {
            if (wp == 1)
                notify(tr("service_menu"), tr("service_no_installer"));
            else if (wp == 2)
                notify(tr("service_menu"), tr("service_disabled"));
            // The state of the service shows at once: the icon reads it every second for half a minute.
            icon.fast_until = GetTickCount64() + 30000;
            SetTimer(h, state_timer, 1000, nullptr);
            read_state();
            return 0;
        }
        if (msg == replace_message)
        {
            PostQuitMessage(0);
            return 0;
        }
        if (msg == state_message)
        {
            take_state();
            return 0;
        }
        if (msg == taskbar_created && taskbar_created != 0)
        {
            add_icon(h);
            return 0;
        }
        if (msg == WM_TIMER && (wp == state_timer || wp == blink_timer))
        {
            if (wp == blink_timer)
            {
                blink_icon();
                return 0;
            }
            read_state();
            if (icon.fast_until && GetTickCount64() >= icon.fast_until)
            {
                icon.fast_until = 0;
                SetTimer(h, state_timer, state_ms, nullptr);
            }
            return 0;
        }
        const UINT event = LOWORD(lp);
        if (msg == tray_message && (event == NIN_SELECT || event == NIN_KEYSELECT || event == WM_LBUTTONDBLCLK))
        {
            open_window();
            return 0;
        }
        // The shell of the version 4 sends WM_CONTEXTMENU after the buttons of the mouse: the menu opens once.
        if (msg == tray_message && event == (icon.version_4 ? WM_CONTEXTMENU : WM_RBUTTONUP))
        {
            // The version the menu offers, which the readings of the service during the menu leave as it is.
            const std::string offered = icon.ready;
            HMENU menu = CreatePopupMenu();
            AppendMenuW(menu, MF_STRING, id_open, tr("open").c_str());
            SetMenuDefaultItem(menu, id_open, FALSE);
            if (!offered.empty())
                AppendMenuW(menu, MF_STRING, id_update, say("install_update", {{"{v}", offered}}).c_str());
            // The check of the updates, and under it what the last one says in a few words, whose entry opens its
            // whole text.
            const std::string checked = icon.check, failure = icon.check_error, metered = icon.download;
            if (checked != "off")
            {
                AppendMenuW(menu, MF_STRING, id_check, tr("check_updates").c_str());
                if (checked == "checking" || checked == "unreachable" || checked == "not_published" ||
                        checked == "download" || checked == "metered" || checked == "failed" ||
                        checked == "waits_for_albireo")
                    AppendMenuW(menu, MF_STRING | (failure.empty() ? MF_GRAYED : 0), id_check_failure,
                        (L"      " + tr("check_" + checked)).c_str());
                // A download that waits for a connection that is not metered, which an administrator may make now.
                if (checked == "metered" && !metered.empty())
                    AppendMenuW(menu, MF_STRING, id_download,
                        (L"      " + say("download_metered", {{"{v}", metered}})).c_str());
            }
            // The engine of the worker.
            const UINT accel_state = icon.accelerator.empty() ? MF_GRAYED : 0;
            AppendMenuW(menu, MF_POPUP | accel_state, reinterpret_cast<UINT_PTR>(accelerator_menu()),
                tr("accel_menu").c_str());
            /*
                The service: restarted and stopped while it runs, started while it is stopped; the commands wait
                while it starts or stops, while the menu sent one that did not end, and while an installation runs,
                which stops and starts the service as it needs. No registration of the service grays the whole entry.
            */
            const DWORD state = win::service_state();
            const bool running = state == SERVICE_RUNNING,
                free = !service_command_running && !installation_under_way();
            HMENU manage = CreatePopupMenu();
            AppendMenuW(manage, MF_STRING | (running && free ? 0 : MF_GRAYED), id_service_restart,
                tr("service_restart").c_str());
            if (running || state == SERVICE_START_PENDING)
                AppendMenuW(manage, MF_STRING | (running && free ? 0 : MF_GRAYED), id_service_stop,
                    tr("service_stop").c_str());
            else
                AppendMenuW(manage, MF_STRING | (state == SERVICE_STOPPED && free ? 0 : MF_GRAYED), id_service_start,
                    tr("service_start").c_str());
            AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
            AppendMenuW(menu, MF_POPUP | (state == 0 ? MF_GRAYED : 0), reinterpret_cast<UINT_PTR>(manage),
                tr("service_menu").c_str());
            AppendMenuW(menu, MF_STRING, id_about, tr("about").c_str());
            AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
            AppendMenuW(menu, MF_STRING, id_quit, tr("quit").c_str());
            // The shell of the version 4 gives where the menu opens, under the icon when the keyboard opens it.
            POINT p = {GET_X_LPARAM(wp), GET_Y_LPARAM(wp)};
            if (!icon.version_4)
                GetCursorPos(&p);
            SetForegroundWindow(h);
            const UINT cmd = TrackPopupMenu(menu, TPM_RETURNCMD | TPM_RIGHTBUTTON, p.x, p.y, 0, h, nullptr);
            // The menu of an icon closes at a click elsewhere once its window received a message.
            PostMessageW(h, WM_NULL, 0, 0);
            DestroyMenu(menu);
            if (cmd == id_open) open_window();
            else if (cmd == id_quit) PostQuitMessage(0);
            else if (cmd == id_service_start) control_service("start", h, !icon.update_cut.empty());
            else if (cmd == id_service_stop) control_service("stop", h, false);
            else if (cmd == id_service_restart) control_service("restart", h, !icon.update_cut.empty());
            else if (cmd == id_about) open_window("about");
            else if (cmd == id_accel_auto || cmd == id_accel_cpu || cmd == id_accel_avx2 || cmd == id_accel_cuda ||
                cmd == id_accel_openvino)
            {
                const std::string value = cmd == id_accel_auto ? "auto" : cmd == id_accel_cpu ? "cpu" :
                    cmd == id_accel_avx2 ? "cpu-avx2" : cmd == id_accel_cuda ? "cuda" : "openvino";
                if (value != icon.accelerator)
                    choose_accelerator(value, h);
            }
            else if (cmd == id_check)
            {
                // Any user asks: the service reads the feed once a minute at most, and the icon says the outcome.
                json q = json::object(), answer;
                q["type"] = "update_check";
                if (!win::ask_service_within(q, answer, 5))
                {
                    notify(L"Albireo-Training", tr("hero_no_service"));
                }
                else if (!answer["ok"].as_bool(true) && icon.check != "checking")
                {
                    // A check asked within the minute: the service ran it already, and its outcome is told now.
                    announce_check();
                }
                else
                {
                    // A check asked, or the one the service runs still: its outcome is told once it ends.
                    icon.check_asked = GetTickCount64();
                    icon.check_seen_running = false;
                    icon.fast_until = GetTickCount64() + 30000;
                    SetTimer(h, state_timer, 1000, nullptr);
                }
            }
            else if (cmd == id_check_failure && !failure.empty())
            {
                // The whole text of what the last check found, on the page of the updates.
                open_window("about");
            }
            else if (cmd == id_download || cmd == id_update)
            {
                // The page of the updates, whose buttons ask the consent of an administrator before a download or an
                // installation: no check downloads on its own while the connection is metered.
                open_window("about");
            }
            return 0;
        }
        return DefWindowProcW(h, msg, wp, lp);
    }

}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR command_line, int)
{
    /*
        The libraries the program loads by their name come from System32 alone, those it imports beyond the ones
        Windows knows included, which it loads at their first call (CMakeLists.txt); the loader of WebView2 is loaded
        by its full path. Elevated, the program runs from the folder of the installed component alone: a copy in
        another folder, which another account may fill, says so and does nothing more.
    */
    SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (window_host::elevated_outside())
    {
        MessageBoxW(nullptr, tr("admin_outside").c_str(), L"Albireo-Training", MB_OK | MB_ICONWARNING);
        return 1;
    }
    const std::wstring args = command_line ? command_line : L"";
    if (args.compare(0, 8, L"--window") == 0)
        return window_host::run(instance, args.substr(8));
    if (args.compare(0, 10, L"--confirm ") == 0)
        return window_host::confirm(args.substr(10));
    if (args.compare(0, 14, L"--accelerator ") == 0)
        return window_host::set_accelerator(args.substr(14));
    // The shell, which the menu and the starts of the window call, asks for a single-threaded apartment.
    const bool com = SUCCEEDED(CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE));
    const bool open = args.find(L"--open") != std::wstring::npos;
    // The version an update replaced (--updated <version>, digits and dots), which the new icon tells once.
    std::string updated;
    const size_t flag = args.find(L"--updated ");
    if (flag != std::wstring::npos)
    {
        const std::wstring v = args.substr(flag + 10, args.find(L' ', flag + 10) - flag - 10);
        if (!v.empty() && v.size() <= 32 && v.find_first_not_of(L"0123456789.") == std::wstring::npos)
            updated = narrow(v);
    }
    HANDLE single = CreateMutexW(nullptr, TRUE, L"Local\\AlbireoTrainingTray");
    if (single != nullptr && GetLastError() == ERROR_ALREADY_EXISTS && args.find(L"--replace") != std::wstring::npos)
    {
        // The icon of the former program leaves its place: it ends at this message, and its mutex comes here.
        const HWND running = find_tray();
        if (running != nullptr)
            PostMessageW(running, replace_message, 0, 0);
        const DWORD taken = WaitForSingleObject(single, 15000);
        if (taken != WAIT_OBJECT_0 && taken != WAIT_ABANDONED)
        {
            CloseHandle(single);
            if (com)
                CoUninitialize();
            return 0;
        }
    }
    else if (single == nullptr || GetLastError() == ERROR_ALREADY_EXISTS)
    {
        /*
            The icon is already at work in this session: the window opens where this start asks for it. A mutex
            that cannot be taken says the same: one icon to a session, whatever its rights.
        */
        if (single != nullptr) CloseHandle(single);
        if (open)
        {
            // The icon at work opens it, which tells first an installation under way.
            const HWND running = find_tray();
            if (running != nullptr)
            {
                AllowSetForegroundWindow(ASFW_ANY);
                PostMessageW(running, open_message, 0, 0);
            }
            else
                window_host::start("overview");
        }
        if (com)
            CoUninitialize();
        return 0;
    }
    WNDCLASSW wc = {};
    wc.lpfnWndProc = tray_proc;
    wc.hInstance = instance;
    wc.lpszClassName = tray_class;
    RegisterClassW(&wc);
    /*
        A window that is never shown, at the top level so that the broadcast of TaskbarCreated reaches it when
        Explorer starts again; the shell sends it to a process of a lower level of integrity as well.
    */
    HWND tray = CreateWindowExW(WS_EX_TOOLWINDOW, wc.lpszClassName, L"Albireo-Training", WS_OVERLAPPED, 0, 0, 0, 0,
        nullptr, nullptr, instance, nullptr);
    ChangeWindowMessageFilterEx(tray, taskbar_created, MSGFLT_ALLOW, nullptr);
    icon.updated_from = updated;
    add_icon(tray);
    read_now = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    std::thread r;
    if (read_now)
    {
        try
        {
            r = std::thread(reader, tray);
        }
        catch (const std::system_error&)
        {
            // Without the thread, the readings are made on the thread of the icon, five seconds at most each.
            CloseHandle(read_now);
            read_now = nullptr;
        }
    }
    read_state();
    SetTimer(tray, state_timer, state_ms, nullptr);
    std::thread a(agent);
    if (open)
        PostMessageW(tray, open_message, 0, 0);
    MSG msg;
    while (GetMessageW(&msg, nullptr, 0, 0) > 0)
    {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    ending = true;
    if (read_now)
        SetEvent(read_now);
    // A request the service does not answer holds neither thread (0.10.0).
    end_thread(a, agent_handle, agent_done);
    end_thread(r, reader_handle, reader_done);
    Shell_NotifyIconW(NIM_DELETE, &icon.nid);
    if (single)
    {
        ReleaseMutex(single);
        CloseHandle(single);
    }
    if (com)
        CoUninitialize();
    return 0;
}
