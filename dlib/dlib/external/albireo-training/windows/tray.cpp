// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    albireo-training: the icon of the component in the notification area, its window and the agent of
    the session.
        albireo-training                 the icon, started in every session by the Run key
        albireo-training --open          the icon with its window open, or the window of the icon
                                         already at work in the session
        albireo-training --replace --updated <version>
                                         the icon of a program an update replaced, which the icon
                                         at work starts once the service of the same version
                                         answers: it takes the place of that icon and tells once
                                         which version gave way
        albireo-training --admin <what>  an elevated action sent to the service: "enable on",
                                         "enable off" or "selftest"; started by the window through
                                         the elevation prompt of Windows
        albireo-training --admin -pipe <name>
                                         elevated requests of the roles and of the settings, a JSON
                                         array that the window writes in the pipe it named, which
                                         SYSTEM and the elevated administrators alone open, once it
                                         checked that the client is the copy it started: the grant
                                         of an operator never reaches a command line. The copy
                                         shows what the requests do, the computers they name read
                                         from the service by their keys, and sends them once the
                                         administrator confirms, then shows their answers (the
                                         fingerprint of the master copied to the clipboard, kept
                                         out of its history and of its cloud)
    The agent reports to the service, every 500 ms, the age of the last input of the session
    (GetLastInputInfo) and whether a program runs in full screen or a presentation is shown
    (SHQueryUserNotificationState). Closing the icon ends the agent: the service then counts the
    session as active and computes nothing while it stays open.
    The window shows the tabs State, Workspace, Resources, Master, Student, Observation and Settings in
    the language of Windows among English, French, German, Italian and Spanish, refreshed every second
    while it is visible, a text being replaced only when it changes. The tabs of the roles carry the
    fields and the buttons of their requests: create a session, assign the computers waiting, exclude and
    readmit them, pause and resume the session, copy the fingerprint of the master, dissolve the session,
    export its model and purge it; the name and the availability of this computer, join the session of
    the master, leave it, take an inventory; the address of the relay, the grant of its operator and the
    identity of the master this computer leads or follows.
*/
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <commctrl.h>
#include <commdlg.h>
#include <sddl.h>
#include <shellapi.h>
#include <windowsx.h>
#include <shlobj.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <ctime>
#include <cwctype>
#include <map>
#include <set>
#include <string>
#include <chrono>
#include <thread>
#include <vector>
#include "../../albireo/common/json.h"
#include "../../albireo/common/platform.h"
#include "../../albireo/host/crypto.h"
#include "../../albireo/windows/pe_version.h"
#include "../../albireo/windows/ui.h"

// windows/ui_language.cpp: the language this window shows, which the shared layer of interface reads.
namespace albireo { void set_ui_language(const std::string& code); }

#include "../common/version.h"
#include "resource.h"
#include "service_pipe.h"
#include "setup_lock.h"
#include "../core/channel.h"
#include "../core/grant.h"
#include "../core/keys.h"
#include "../core/policy.h"
#include "model/icon_view.h"
#include "model/layout.h"
#include "model/lists.h"
#include "model/requests.h"
#include "model/sentences.h"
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
    const wchar_t* const tray_class = L"AlbireoTrainingTray";

    // The window of the icon at work in the session: at the top level, or among the windows of messages alone,
    // where the first builds of the icon made it.
    HWND find_tray()
    {
        const HWND top = FindWindowW(tray_class, nullptr);
        return top != nullptr ? top : FindWindowExW(HWND_MESSAGE, nullptr, tray_class, nullptr);
    }
    const UINT_PTR refresh_timer = 1;
    // The moving parts of the page of observation, while that page is the one shown.
    const UINT_PTR motion_timer = 2;
    // The reading of the service by the icon, and the blinking of the icon while the component computes.
    const UINT_PTR state_timer = 3, blink_timer = 4;
    enum { id_open = 100, id_quit, id_update, id_tab, id_text, id_enable, id_disable, id_selftest, id_check,
           id_check_failure, id_download, id_service_start, id_service_stop, id_service_restart, id_about,
           id_field0 = 200, id_action0 = 300, id_pick0 = 400 };
    // The pages, in the order of the model (window_model::page), which the rows, the actions and the texts follow.
    enum { tab_state, tab_workspace, tab_resources, tab_data, tab_master, tab_student, tab_observation, tab_settings,
           tab_count };
    static_assert(tab_state == static_cast<int>(window_model::page::state) &&
        tab_workspace == static_cast<int>(window_model::page::workspace) &&
        tab_resources == static_cast<int>(window_model::page::resources) &&
        tab_data == static_cast<int>(window_model::page::data) &&
        tab_master == static_cast<int>(window_model::page::master) &&
        tab_student == static_cast<int>(window_model::page::student) &&
        tab_observation == static_cast<int>(window_model::page::observation) &&
        tab_settings == static_cast<int>(window_model::page::settings) && tab_count == window_model::page_count,
        "the pages of the window follow the order of the model");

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

    // The code of that language, which the shared layer of interface reads to write numbers and sizes.
    std::string language_code()
    {
        static const char* codes[] = {"en", "fr", "de", "it", "es"};
        return codes[language()];
    }

    std::wstring tr(const std::string& key)
    {
        return widen(window_model::text(key, static_cast<window_model::language>(language())));
    }

    // ------------------------------------------------------------------------------------------
    // The service.

    // The export alone lets the service act as the client, which writes its files as the administrator.
    bool ask_service(const json& request, json& reply)
    {
        const bool export_request = request["type"].as_string() == "master_export";
        HANDLE pipe = win::open_service_pipe(L"\\\\.\\pipe\\albireo-training", GENERIC_READ | GENERIC_WRITE,
            export_request);
        if (pipe == INVALID_HANDLE_VALUE) return false;
        channel ch = handle_channel(pipe, pipe, 1 << 20);
        std::string frame;
        const bool ok = ch.send(request.dump()) && ch.receive(frame);
        CloseHandle(pipe);
        if (!ok) return false;
        reply = json::parse_or_null(frame);
        return reply.is_object();
    }

    std::atomic<bool> ending(false);

    void agent()
    {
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
    }

    // ------------------------------------------------------------------------------------------
    // The window.

    HWND window = nullptr, text = nullptr, enable_button = nullptr, disable_button = nullptr,
         selftest_button = nullptr;
    std::wstring shown;
    // The page the rail shows, the one the pointer is over, and whether the window waits for it to leave.
    int current_page = tab_state, hovered_page = -1;
    bool tracking_mouse = false;
    HBRUSH card_brush = nullptr;

    const COLORREF color_page = RGB(244, 245, 247);
    const COLORREF color_rail = RGB(238, 240, 244);
    const COLORREF color_card = RGB(255, 255, 255);
    const COLORREF color_edge = RGB(230, 232, 238);
    const COLORREF color_ink = RGB(17, 24, 39);
    const COLORREF color_dim = RGB(91, 101, 119);
    const COLORREF color_master = RGB(255, 176, 59);
    const COLORREF color_student = RGB(96, 165, 255);
    const COLORREF color_good = RGB(47, 163, 96);

    /*
        The rows of the pages: each belongs to one page and to one card of that page, and carries what it
        shows beside its value (window_model::rows()).  A row keeps a control that holds its text, which the
        requests read by name: a field, a list of values, or, for a switch, a field that stays hidden behind
        what the window paints.
    */
    using row_kind = window_model::row_kind;
    /*
        The role this computer holds of its infrastructure, which the service tells: the one that leads it
        holds the private half of the identity of the master, every other one the fingerprint it pinned.
        A computer that leads no infrastructure opens no page of a master, since it creates no session,
        and the one that leads it keeps the pages of a student as well, training for its own sessions.
    */
    bool leads = false;

    std::vector<int> shown_tabs()
    {
        std::vector<int> out;
        for (int i = 0; i < tab_count; ++i)
            if (i != tab_master || leads)
                out.push_back(i);
        return out;
    }

    // Where a page sits in the rail, by its rank among the pages shown; -1 for a page not shown.
    int rank_of_tab(int tab)
    {
        const std::vector<int> tabs = shown_tabs();
        for (size_t k = 0; k < tabs.size(); ++k)
            if (tabs[k] == tab) return static_cast<int>(k);
        return -1;
    }

    struct field
    {
        int tab;
        const char* label;
        const char* initial;
        row_kind kind = row_kind::text;
        const char* group = "";     // the heading of the card the row sits in
        const char* unit = "";      // what a number counts, written after it
        const char* values = "";    // the values of a list, separated by semicolons
        bool single = false;        // a folder row that names one folder, not a list of them
        HWND edit = nullptr;        // the control that holds the text of the row
        HWND pick = nullptr;        // the button that opens a folder or turns a switch over
        RECT box = {0, 0, 0, 0};    // the row as it is painted, for the switch it carries
        std::wstring filled;        // the value of the policy last written in the row
    };
    struct action
    {
        int tab;
        const char* label;
        HWND button = nullptr;
    };
    // The rows and the actions of the pages, as the layout of the model gives them, with their controls once made.
    std::vector<field> make_fields()
    {
        std::vector<field> out;
        for (const window_model::row_spec& r : window_model::rows())
        {
            field f;
            f.tab = static_cast<int>(r.where);
            f.label = r.label;
            f.initial = r.initial;
            f.kind = r.kind;
            f.group = r.group;
            f.unit = r.unit;
            f.values = r.values;
            f.single = r.single;
            out.push_back(f);
        }
        return out;
    }

    std::vector<action> make_actions()
    {
        std::vector<action> out;
        for (const window_model::action_spec& a : window_model::actions())
        {
            action b;
            b.tab = static_cast<int>(a.where);
            b.label = a.label;
            out.push_back(b);
        }
        return out;
    }

    std::vector<field> fields = make_fields();
    std::vector<action> actions = make_actions();
    json last_status;

    // The language of the window as the model names it.
    window_model::language model_language()
    {
        return static_cast<window_model::language>(language());
    }

    // A reading with its unit as the window writes it (window_model::reading()).
    std::wstring number(double v, const char* unit)
    {
        return widen(window_model::reading(v, unit, model_language()));
    }

    // A text of the window with its marks replaced by their values.
    std::wstring say(const char* key, std::initializer_list<std::pair<const wchar_t*, std::wstring>> values)
    {
        // The marks of the text replaced in one pass: a value that holds a mark stays as it is.
        const std::wstring text = tr(key);
        std::wstring out;
        for (size_t i = 0; i < text.size();)
        {
            bool replaced = false;
            for (const auto& v : values)
            {
                const size_t n = std::wcslen(v.first);
                if (text.compare(i, n, v.first) == 0)
                {
                    out += v.second;
                    i += n;
                    replaced = true;
                    break;
                }
            }
            if (!replaced)
                out += text[i++];
        }
        return out;
    }

    // The schema the page of the master shows (below).
    std::string selected_schema();

    // The text of a page, from the sentences of the model, its lines ended as an edit control ends them.
    std::wstring tab_text(int tab, const json& s)
    {
        const std::string t = window_model::page_text(static_cast<window_model::page>(tab), s, selected_schema(),
            model_language());
        std::wstring out;
        for (const wchar_t c : widen(t))
        {
            if (c == L'\n')
                out += L'\r';
            out += c;
        }
        return out;
    }

    std::wstring field_text(const char* label)
    {
        for (const field& f : fields)
            if (std::string(f.label) == label && f.edit)
            {
                const int n = GetWindowTextLengthW(f.edit);
                std::wstring w(static_cast<size_t>(n) + 1, L'\0');
                GetWindowTextW(f.edit, &w[0], n + 1);
                w.resize(static_cast<size_t>(n));
                return w;
            }
        return std::wstring();
    }

    void show_tab_controls(int tab)
    {
        for (const field& f : fields)
        {
            // A switch is painted by the window: the field that holds its value stays hidden.
            const bool shown_here = f.tab == tab && f.kind != row_kind::toggle;
            ShowWindow(f.edit, shown_here ? SW_SHOW : SW_HIDE);
            if (f.pick) ShowWindow(f.pick, f.tab == tab ? SW_SHOW : SW_HIDE);
        }
        for (const action& a : actions)
            ShowWindow(a.button, a.tab == tab ? SW_SHOW : SW_HIDE);
    }

    // The fields of the Data tab take the current policy when the tab or the window is shown and whenever the
    // policy changes; the folders reach the accounts of administrators alone (folders_known). The elevated copy
    // saves only over the policy the window read (policy_read, its fingerprint).
    bool policy_filled = false, folders_known = false;
    std::string policy_read;

    // A field the administrator changed keeps the change while the policy keeps the value it had when the field was
    // filled; it takes the value of the policy again once that value changed (another administrator saved it), and
    // counts as unchanged once it holds that value (its change saved).
    void set_field(const char* label, const std::wstring& value)
    {
        for (field& f : fields)
        {
            if (std::string(f.label) != label || !f.edit)
                continue;
            if (f.kind == row_kind::choice)
            {
                SendMessageW(f.edit, CB_SELECTSTRING, static_cast<WPARAM>(-1),
                    reinterpret_cast<LPARAM>(value.c_str()));
                f.filled = value;
                continue;
            }
            if (SendMessageW(f.edit, EM_GETMODIFY, 0, 0))
            {
                const int length = GetWindowTextLengthW(f.edit);
                std::wstring text(static_cast<size_t>(length) + 1, L'\0');
                text.resize(static_cast<size_t>(GetWindowTextW(f.edit, &text[0], length + 1)));
                if (text != value && value == f.filled)
                    continue;
            }
            SetWindowTextW(f.edit, value.c_str());
            SendMessageW(f.edit, EM_SETMODIFY, FALSE, 0);
            f.filled = value;
        }
    }

    /*
        The architectures the service says it holds, in the list of the page of the master: a component
        built without one of them does not offer it, and the choice already made is kept when it stays.
    */
    void fill_architectures(const json& forms)
    {
        if (!forms.is_array()) return;
        const window_model::choice_list list = window_model::architecture_list(forms);
        if (list.lines.empty()) return;
        for (field& f : fields)
        {
            if (std::string(f.label) != "architecture" || !f.edit) continue;
            std::wstring listed;
            for (const std::string& line : list.lines)
                listed += (listed.empty() ? L"" : L";") + widen(line);
            if (listed == f.filled) return;
            const std::wstring chosen = field_text(f.label);
            SendMessageW(f.edit, CB_RESETCONTENT, 0, 0);
            for (const std::string& line : list.lines)
                SendMessageW(f.edit, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(widen(line).c_str()));
            if (SendMessageW(f.edit, CB_SELECTSTRING, static_cast<WPARAM>(-1),
                    reinterpret_cast<LPARAM>(chosen.c_str())) == CB_ERR)
                SendMessageW(f.edit, CB_SETCURSEL, 0, 0);
            f.filled = listed;
            return;
        }
    }

    /*
        The sessions of the pool in the list of schemas, in its order, the default schema first, then a last
        entry for a new schema (window_model::schema_list()); the choice made stays on its session while the list
        moves, and on the entry of a new schema when the user chose it (schema_picked), the default schema taking
        its place otherwise.
    */
    std::vector<std::string> schema_choices;
    bool schema_picked = false;

    std::string selected_schema()
    {
        for (const field& f : fields)
            if (std::string(f.label) == "schema" && f.edit)
            {
                const LRESULT at = SendMessageW(f.edit, CB_GETCURSEL, 0, 0);
                if (at >= 0 && static_cast<size_t>(at) < schema_choices.size())
                    return schema_choices[static_cast<size_t>(at)];
            }
        return std::string();
    }

    void fill_schemas(const json& roles)
    {
        const window_model::choice_list list = window_model::schema_list(roles, model_language());
        // The lines and the sessions they stand for: two schemas that read the same fill the list again when either
        // changes, and the choice follows its session.
        std::wstring listed;
        for (size_t i = 0; i < list.lines.size(); ++i)
            listed += widen(list.lines[i]) + L"\t" + widen(list.values[i]) + L"\n";
        for (field& f : fields)
        {
            if (std::string(f.label) != "schema" || !f.edit || listed == f.filled)
                continue;
            const std::string chosen = selected_schema();
            const int kept = !chosen.empty() || schema_picked ? list.index_of(chosen) : -1;
            SendMessageW(f.edit, CB_RESETCONTENT, 0, 0);
            for (const std::string& line : list.lines)
                SendMessageW(f.edit, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(widen(line).c_str()));
            SendMessageW(f.edit, CB_SETCURSEL, static_cast<WPARAM>(kept < 0 ? 0 : kept), 0);
            if (kept < 0)
                schema_picked = false;
            f.filled = listed;
        }
        schema_choices = list.values;
    }

    /*
        The computers of the list of the page of the master, in its order (window_model::pool_of()): those that wait
        for their master and those that take part, schema by schema, the default one first, then those set aside. The
        list does not follow the schema chosen above it, which is where an assignment sends the computer chosen: the
        choice made stays on its computer while the list moves.
    */
    std::vector<window_model::pool_entry> pool_choices;

    void fill_pool(const json& roles)
    {
        const std::vector<window_model::pool_entry> list = window_model::pool_of(roles);
        const window_model::choice_list shown = window_model::pool_list(list, model_language());
        std::vector<std::wstring> lines;
        for (const std::string& line : shown.lines)
            lines.push_back(widen(line));
        // The lines and what they stand for: the same text for another computer or another key fills the list again.
        std::wstring listed;
        for (size_t i = 0; i < lines.size(); ++i)
            listed += lines[i] + L"\t" + widen(list[i].key + list[i].identity) + L"\n";
        for (field& f : fields)
        {
            if (std::string(f.label) != "pool_student" || !f.edit || listed == f.filled)
                continue;
            const LRESULT at = SendMessageW(f.edit, CB_GETCURSEL, 0, 0);
            const std::string chosen = at >= 0 && static_cast<size_t>(at) < pool_choices.size() ?
                pool_choices[static_cast<size_t>(at)].identity : std::string();
            SendMessageW(f.edit, CB_RESETCONTENT, 0, 0);
            for (size_t i = 0; i < lines.size(); ++i)
            {
                SendMessageW(f.edit, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(lines[i].c_str()));
                if (!chosen.empty() && list[i].identity == chosen)
                    SendMessageW(f.edit, CB_SETCURSEL, i, 0);
            }
            f.filled = listed;
        }
        pool_choices = list;
    }

    const window_model::pool_entry* chosen_student()
    {
        for (const field& f : fields)
            if (std::string(f.label) == "pool_student" && f.edit)
            {
                const LRESULT at = SendMessageW(f.edit, CB_GETCURSEL, 0, 0);
                if (at >= 0 && static_cast<size_t>(at) < pool_choices.size())
                    return &pool_choices[static_cast<size_t>(at)];
            }
        return nullptr;
    }

    /*
        The teachers of the schema shown, for the assignment of the student chosen in the pool: the draw first, then
        each teacher of the list by its rank and its name in the catalog of the Albireo of this computer
        (window_model::teacher_list()). A list is written again only when the teachers change.
    */
    void fill_teachers(const json& roles)
    {
        const window_model::choice_list list = window_model::teacher_list(roles, selected_schema(),
            static_cast<const json&>(last_status)["albireo_models"], model_language());
        std::wstring listed;
        for (const std::string& line : list.lines)
            listed += widen(line) + L"\n";
        for (field& f : fields)
        {
            if (std::string(f.label) != "teacher_assigned" || !f.edit || listed == f.filled)
                continue;
            SendMessageW(f.edit, CB_RESETCONTENT, 0, 0);
            for (const std::string& line : list.lines)
                SendMessageW(f.edit, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(widen(line).c_str()));
            f.filled = listed;
        }
    }

    // The rank of the teacher chosen for the assignment, -1 for the draw, -2 for none chosen.
    long long chosen_teacher()
    {
        for (const field& f : fields)
            if (std::string(f.label) == "teacher_assigned" && f.edit)
            {
                const LRESULT at = SendMessageW(f.edit, CB_GETCURSEL, 0, 0);
                return at < 0 ? -2 : static_cast<long long>(at) - 1;
            }
        return -2;
    }

    // The name and the participation of this computer, written again only when the service changes them.
    std::string computer_read;

    /*
        The protection of the documents of this computer in four words (core/policy.h), the level whose floor of
        noise and bound of the budget the policy holds; values of no level are shown as such after the four words,
        and a saving that leaves the list where it was keeps them.
    */
    int protection_read = 0;

    void show_protection(HWND list, double noise_floor, double max_epsilon)
    {
        int level = 0;
        const window_model::choice_list levels = window_model::protection_list(noise_floor, max_epsilon,
            model_language(), level);
        protection_read = level < protection_level_count ? level : -1;
        SendMessageW(list, CB_RESETCONTENT, 0, 0);
        for (const std::string& line : levels.lines)
            SendMessageW(list, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(widen(line).c_str()));
        SendMessageW(list, CB_SETCURSEL, static_cast<WPARAM>(level), 0);
    }

    // The rows of the policy (window_model::policy_values()), the folders when the service gives them.
    void fill_policy_fields(const json& p)
    {
        bool folders = false;
        const std::map<std::string, std::string> values = window_model::policy_values(p, folders);
        if (values.empty())
            return;
        folders_known = folders;
        for (const auto& v : values)
            set_field(v.first.c_str(), widen(v.second));
        for (field& f : fields)
            if (std::string(f.label) == "protection" && f.edit)
                show_protection(f.edit, p["noise_floor"].as_double(0), p["max_epsilon"].as_double(0));
        policy_read = sha256_hex(p.dump());
        policy_filled = true;
    }

    void select_page(HWND h, int which);
    void fill_models(const json& models);

    void refresh()
    {
        if (!window || !IsWindowVisible(window)) return;
        json reply, request = json::object();
        request["type"] = "status";
        if (!ask_service(request, reply)) reply = json();
        last_status = reply;
        // Read through a constant: a member read adds nothing to the status, which stays as the service gave it.
        const json& s = last_status;
        /*
            A reading the service did not answer (a restart, an update) leaves the pages and their lists as they
            were, the choices made in them included: the text of the page says that the service does not answer.
        */
        if (s.is_object())
        {
            /*
                The role this computer holds: a computer that stops leading its infrastructure, or that pinned
                a master after leading none, loses or gains the page of the master between two readings, and
                the page shown gives way when it is the one that goes.
            */
            const bool led = s["roles"]["role"]["master"].as_bool(false);
            if (led != leads)
            {
                leads = led;
                if (current_page == tab_master && !leads)
                    select_page(window, tab_state);
                show_tab_controls(current_page);
                RECT all = {0, 0, 10000, 10000};
                InvalidateRect(window, &all, FALSE);
            }
            if (!policy_filled || (s["policy"].is_object() && sha256_hex(s["policy"].dump()) != policy_read))
                fill_policy_fields(s["policy"]);
            fill_architectures(s["roles"]["architectures"]);
            fill_schemas(s["roles"]);
            fill_pool(s["roles"]);
            fill_models(s["albireo_models"]);
            fill_teachers(s["roles"]);
            const json& computer = s["roles"]["role"]["computer"];
            if (computer.is_object() && computer.dump() != computer_read)
            {
                set_field("computer_name", widen(computer["name"].as_string()));
                set_field("available", computer["available"].as_bool(true) ? L"yes" : L"no");
                computer_read = computer.dump();
            }
        }
        const std::wstring t = tab_text(current_page, s);
        if (t != shown)
        {
            SetWindowTextW(text, t.c_str());
            shown = t;
        }
    }

    void admin(const wchar_t* what)
    {
        SHELLEXECUTEINFOW info = {};
        info.cbSize = sizeof(info);
        info.lpVerb = L"runas";
        const std::wstring exe = widen(executable_path());
        info.lpFile = exe.c_str();
        const std::wstring params = std::wstring(L"--admin ") + what;
        info.lpParameters = params.c_str();
        info.nShow = SW_HIDE;
        ShellExecuteExW(&info);
    }

    // Requests of the roles, which need the rights of an administrator: an elevated copy of the program reads them
    // from a pipe of this process, which SYSTEM and the elevated administrators alone open, once this process
    // checked that the client is the copy it started; it shows them, sends them once confirmed, and shows their
    // answers. Nothing of them reaches a command line, which the logs of the creation of processes keep.
    void elevated(const json& requests)
    {
        const std::wstring name = L"\\\\.\\pipe\\albireo-training-elevated-" + widen(to_hex(random_bytes(16)));
        SECURITY_ATTRIBUTES sa = {};
        sa.nLength = sizeof(sa);
        PSECURITY_DESCRIPTOR sd = nullptr;
        if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(L"D:P(A;;GA;;;SY)(A;;GA;;;BA)", SDDL_REVISION_1, &sd,
                nullptr))
            return;
        sa.lpSecurityDescriptor = sd;
        HANDLE pipe = CreateNamedPipeW(name.c_str(), PIPE_ACCESS_OUTBOUND | FILE_FLAG_FIRST_PIPE_INSTANCE |
            FILE_FLAG_OVERLAPPED, PIPE_TYPE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS, 1, 1 << 20, 0, 0, &sa);
        LocalFree(sd);
        if (pipe == INVALID_HANDLE_VALUE)
            return;
        SHELLEXECUTEINFOW info = {};
        info.cbSize = sizeof(info);
        info.fMask = SEE_MASK_NOCLOSEPROCESS;
        info.lpVerb = L"runas";
        const std::wstring exe = widen(executable_path());
        info.lpFile = exe.c_str();
        const std::wstring params = L"--admin -pipe " + name;
        info.lpParameters = params.c_str();
        info.nShow = SW_HIDE;
        if (!ShellExecuteExW(&info) || !info.hProcess)
        {
            CloseHandle(pipe);
            return;
        }
        OVERLAPPED ov = {};
        ov.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        bool connected = ConnectNamedPipe(pipe, &ov) != FALSE || GetLastError() == ERROR_PIPE_CONNECTED;
        if (!connected && GetLastError() == ERROR_IO_PENDING)
        {
            // The copy connects at once, or ended without connecting.
            const HANDLE waits[2] = {ov.hEvent, info.hProcess};
            DWORD unused = 0;
            connected = WaitForMultipleObjects(2, waits, FALSE, 60000) == WAIT_OBJECT_0 &&
                GetOverlappedResult(pipe, &ov, &unused, FALSE);
            if (!connected)
                CancelIo(pipe);
        }
        ULONG client = 0;
        if (connected && GetNamedPipeClientProcessId(pipe, &client) && client == GetProcessId(info.hProcess))
        {
            const std::string payload = requests.dump();
            OVERLAPPED wov = {};
            wov.hEvent = ov.hEvent;
            ResetEvent(ov.hEvent);
            DWORD written = 0;
            if (!WriteFile(pipe, payload.data(), static_cast<DWORD>(payload.size()), &written, &wov) &&
                    GetLastError() == ERROR_IO_PENDING &&
                    (WaitForSingleObject(ov.hEvent, 60000) != WAIT_OBJECT_0 ||
                     !GetOverlappedResult(pipe, &wov, &written, FALSE)))
                CancelIo(pipe);
            FlushFileBuffers(pipe);
        }
        CloseHandle(ov.hEvent);
        CloseHandle(pipe);
        CloseHandle(info.hProcess);
    }

    // The items of a list typed in a field, separated by semicolons, without their spaces around.
    std::vector<std::wstring> typed_list(const std::wstring& w)
    {
        std::vector<std::wstring> items;
        for (const std::string& item : window_model::typed_list(narrow(w)))
            items.push_back(widen(item));
        return items;
    }

    // A choice typed in a field: its text without spaces around, in lower case (window_model::typed_choice()).
    std::string typed_choice(const char* label)
    {
        return window_model::typed_choice(narrow(field_text(label)));
    }

    /*
        The generative models of Albireo, which the service reads every five minutes: every one of them in the list
        of the teachers, which Albireo downloads when it does not hold it, and those it installed in the list of the
        models a session of adapters fine-tunes, "-" first for none. A list is written again only when the models
        change, and the choice made stays while its model does.
    */
    std::vector<std::string> teacher_ids;

    void fill_models(const json& models)
    {
        if (!models.is_array())
            return;
        const window_model::choice_list teachers = window_model::teacher_pick_list(models, model_language());
        const window_model::choice_list installed = window_model::base_model_list(models);
        for (field& f : fields)
        {
            const std::string label = f.label;
            if ((label != "teacher_pick" && label != "base_model") || !f.edit)
                continue;
            const std::vector<std::string>& lines = label == "teacher_pick" ? teachers.lines : installed.lines;
            std::wstring listed;
            for (const std::string& l : lines)
                listed += widen(l) + L"\n";
            if (listed == f.filled)
                continue;
            const std::wstring chosen = label == "base_model" ? field_text("base_model") : std::wstring();
            SendMessageW(f.edit, CB_RESETCONTENT, 0, 0);
            for (const std::string& l : lines)
                SendMessageW(f.edit, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(widen(l).c_str()));
            if (label == "base_model")
            {
                // The model chosen stays chosen while it is listed, found by its whole identifier.
                const LRESULT at = SendMessageW(f.edit, CB_FINDSTRINGEXACT, static_cast<WPARAM>(-1),
                    reinterpret_cast<LPARAM>((chosen.empty() ? std::wstring(L"-") : chosen).c_str()));
                SendMessageW(f.edit, CB_SETCURSEL, static_cast<WPARAM>(at == CB_ERR ? 0 : at), 0);
            }
            f.filled = listed;
        }
        teacher_ids = teachers.values;
    }

    // A teacher chosen in the list joins the teachers of the field, with a weight of one, once.
    void add_teacher(field& pick)
    {
        const LRESULT at = SendMessageW(pick.edit, CB_GETCURSEL, 0, 0);
        SendMessageW(pick.edit, CB_SETCURSEL, static_cast<WPARAM>(-1), 0);
        if (at < 0 || static_cast<size_t>(at) >= teacher_ids.size())
            return;
        const std::wstring id = widen(teacher_ids[static_cast<size_t>(at)]);
        std::wstring teachers = field_text("teachers");
        for (const std::wstring& item : typed_list(teachers))
            if (item.substr(0, item.rfind(L':')) == id)
                return;
        teachers += (typed_list(teachers).empty() ? std::wstring() : std::wstring(L"; ")) + id;
        for (field& f : fields)
            if (std::string(f.label) == "teachers" && f.edit)
            {
                SetWindowTextW(f.edit, teachers.c_str());
                SendMessageW(f.edit, EM_SETMODIFY, TRUE, 0);
            }
    }

    // The level of protection chosen anew on the page of the data, -1 when the list stays on the level read.
    int chosen_protection()
    {
        for (const field& f : fields)
            if (std::string(f.label) == "protection" && f.edit)
            {
                const LRESULT level = SendMessageW(f.edit, CB_GETCURSEL, 0, 0);
                if (level >= 0 && level < protection_level_count && level != protection_read)
                    return static_cast<int>(level);
            }
        return -1;
    }

    /*
        An action of a page: what the page holds becomes the requests of the model (window_model::requests_of()),
        or the reason none is sent, which the window tells; the requests go through the elevated copy. The page asks
        itself for what the model does not: the folder of an export, and the confirmation of a computer that becomes
        the master of its infrastructure, whose identity it draws once and whose private half never leaves it.
    */
    void on_action(const std::string& label)
    {
        // A service that does not answer takes no request (window_model::requests_of()): no dialog opens for it.
        if (!last_status.is_object())
        {
            MessageBoxW(window, tr("no_service").c_str(), L"Albireo-Training", MB_ICONERROR);
            return;
        }
        window_model::form f;
        if (label == "export")
        {
            BROWSEINFOW bi = {};
            bi.hwndOwner = window;
            bi.ulFlags = BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE;
            PIDLIST_ABSOLUTE list = SHBrowseForFolderW(&bi);
            wchar_t path[MAX_PATH] = {};
            const bool picked = list && SHGetPathFromIDListW(list, path);
            if (list)
                CoTaskMemFree(list);
            if (!picked)
                return;
            f.folder = narrow(path);
        }
        if (label == "lead" && MessageBoxW(window, tr("lead_warning").c_str(), L"Albireo-Training",
                MB_ICONQUESTION | MB_OKCANCEL) != IDOK)
            return;
        for (const field& r : fields)
            if (r.edit)
                f.fields[r.label] = narrow(field_text(r.label));
        f.schema = selected_schema();
        if (const window_model::pool_entry* c = chosen_student())
            f.chosen = *c;
        f.teacher_rank = chosen_teacher();
        f.protection_level = chosen_protection();
        f.policy_read = policy_read;
        f.folders_known = folders_known;
        const window_model::action_requests a = window_model::requests_of(label, f, last_status);
        if (!a.refusal.empty())
        {
            MessageBoxW(window, tr(a.refusal).c_str(), L"Albireo-Training",
                window_model::asks_a_choice(a.refusal) ? MB_ICONINFORMATION : MB_ICONERROR);
            return;
        }
        if (!a.note.empty())
            MessageBoxW(window, tr(a.note).c_str(), L"Albireo-Training", MB_ICONINFORMATION);
        if (a.requests.size() > 0)
            elevated(a.requests);
    }

    // The fields and the buttons of each tab under its text, in as many rows as the width needs: the text leaves the
    // room the shown tab takes.
    // ------------------------------------------------------------------------------------------
    // The look of the window: a rail of pages on the left, cards on the right, painted by the window.

    int sc(HWND h, int size96) { return ui::px(h, size96); }
    int rail_width(HWND h) { return sc(h, 220); }

    RECT rail_item(HWND h, int i)
    {
        const int rank = rank_of_tab(i);
        const int top = sc(h, 78) + (rank < 0 ? 0 : rank) * sc(h, 34);
        RECT r = {sc(h, 10), top, rail_width(h) - sc(h, 10), top + sc(h, 30)};
        return r;
    }

    // The page without its margins: everything of a page is placed and painted inside it.
    RECT content_rect(HWND h)
    {
        RECT c = {};
        GetClientRect(h, &c);
        RECT r = {rail_width(h) + sc(h, 22), sc(h, 18), c.right - sc(h, 22), c.bottom - sc(h, 16)};
        return r;
    }

    void card(HDC dc, const RECT& r, COLORREF fill, COLORREF edge, int radius96 = 10)
    {
        const HPEN pen = CreatePen(PS_SOLID, 1, edge);
        const HBRUSH brush = CreateSolidBrush(fill);
        const HGDIOBJ op = SelectObject(dc, pen), ob = SelectObject(dc, brush);
        const int radius = sc(window, radius96);
        RoundRect(dc, r.left, r.top, r.right, r.bottom, radius, radius);
        SelectObject(dc, op);
        SelectObject(dc, ob);
        DeleteObject(pen);
        DeleteObject(brush);
    }

    void write(HDC dc, const std::wstring& t, RECT r, COLORREF color, ui::font_kind kind, UINT flags = DT_LEFT)
    {
        const HGDIOBJ of = SelectObject(dc, ui::font(window, kind));
        SetTextColor(dc, color);
        SetBkMode(dc, TRANSPARENT);
        DrawTextW(dc, t.c_str(), static_cast<int>(t.size()), &r, flags | DT_NOPREFIX | DT_END_ELLIPSIS);
        SelectObject(dc, of);
    }

    void dot(HDC dc, int x, int y, int radius, COLORREF color)
    {
        const HBRUSH brush = CreateSolidBrush(color);
        const HGDIOBJ ob = SelectObject(dc, brush);
        const HGDIOBJ op = SelectObject(dc, GetStockObject(NULL_PEN));
        Ellipse(dc, x - radius, y - radius, x + radius + 1, y + radius + 1);
        SelectObject(dc, ob);
        SelectObject(dc, op);
        DeleteObject(brush);
    }

    // A value of the status, or a dash where the service says nothing of it.
    std::wstring value_of(const json& o, const char* name)
    {
        if (!o.is_object() || !o.contains(name)) return L"\u2014";
        const json& v = o[name];
        if (v.is_string()) return widen(v.as_string());
        return widen(v.dump());
    }

    void paint_rail(HDC dc, HWND h)
    {
        RECT c = {};
        GetClientRect(h, &c);
        RECT r = {0, 0, rail_width(h), c.bottom};
        const HBRUSH brush = CreateSolidBrush(color_rail);
        FillRect(dc, &r, brush);
        DeleteObject(brush);
        const HPEN pen = CreatePen(PS_SOLID, 1, RGB(226, 229, 236));
        const HGDIOBJ op = SelectObject(dc, pen);
        MoveToEx(dc, r.right - 1, 0, nullptr);
        LineTo(dc, r.right - 1, c.bottom);
        SelectObject(dc, op);
        DeleteObject(pen);

        const int icon = sc(h, 30);
        const HICON mark = static_cast<HICON>(LoadImageW(GetModuleHandleW(nullptr), MAKEINTRESOURCEW(IDI_APP),
            IMAGE_ICON, icon, icon, LR_DEFAULTCOLOR));
        if (mark)
        {
            DrawIconEx(dc, sc(h, 16), sc(h, 18), mark, icon, icon, 0, nullptr, DI_NORMAL);
            DestroyIcon(mark);
        }
        RECT t = {sc(h, 56), sc(h, 18), rail_width(h) - sc(h, 8), sc(h, 36)};
        write(dc, L"Albireo-Training", t, color_ink, ui::font_kind::bold);
        RECT v = {sc(h, 56), sc(h, 36), rail_width(h) - sc(h, 8), sc(h, 52)};
        write(dc, widen(ALBIREO_TRAINING_VERSION), v, color_dim, ui::font_kind::note);

        for (int i : shown_tabs())
        {
            const RECT item = rail_item(h, i);
            if (i == current_page)
                card(dc, item, color_card, RGB(224, 227, 234), 7);
            else if (i == hovered_page)
                card(dc, item, RGB(232, 235, 240), RGB(232, 235, 240), 7);
            RECT label = {item.left + sc(h, 12), item.top, item.right - sc(h, 8), item.bottom};
            write(dc, tr(window_model::page_key(static_cast<window_model::page>(i))), label,
                i == current_page ? color_ink : RGB(43, 50, 66),
                i == current_page ? ui::font_kind::bold : ui::font_kind::normal, DT_VCENTER | DT_SINGLELINE);
        }
    }

    // The title of the page and the line that says what it is for.
    int paint_header(HDC dc, HWND h, const RECT& c)
    {
        const window_model::page shown = static_cast<window_model::page>(current_page);
        RECT t = {c.left, c.top, c.right, c.top + sc(h, 30)};
        write(dc, tr(window_model::page_key(shown)), t, color_ink, ui::font_kind::title);
        RECT n = {c.left, c.top + sc(h, 30), c.right, c.top + sc(h, 50)};
        write(dc, tr(window_model::page_note_key(shown)), n, color_dim, ui::font_kind::note);
        return c.top + sc(h, 62);
    }

    // One line of a card: its name on the left, its value on the right.
    void card_line(HDC dc, HWND h, const RECT& box, int row, const std::wstring& name, const std::wstring& value)
    {
        const int top = box.top + sc(h, 44) + row * sc(h, 22);
        RECT k = {box.left + sc(h, 14), top, box.left + (box.right - box.left) / 2, top + sc(h, 20)};
        RECT v = {k.right, top, box.right - sc(h, 14), top + sc(h, 20)};
        write(dc, name, k, color_dim, ui::font_kind::note, DT_SINGLELINE | DT_VCENTER);
        write(dc, value, v, color_ink, ui::font_kind::normal, DT_SINGLELINE | DT_VCENTER | DT_RIGHT);
    }

    void paint_role_card(HDC dc, HWND h, const RECT& box, bool master, const json& s)
    {
        card(dc, box, color_card, color_edge);
        dot(dc, box.left + sc(h, 20), box.top + sc(h, 22), sc(h, 5), master ? color_master : color_student);
        RECT t = {box.left + sc(h, 32), box.top + sc(h, 12), box.right - sc(h, 14), box.top + sc(h, 34)};
        write(dc, tr(master ? "role_master" : "role_student"), t, color_ink, ui::font_kind::subtitle);
        const json& roles = s["roles"];
        const json& role = roles.is_object() ? (master ? roles["master"] : roles["student"]) : json();
        if (!role.is_object())
        {
            RECT e = {box.left + sc(h, 14), box.top + sc(h, 46), box.right - sc(h, 14), box.bottom - sc(h, 12)};
            write(dc, tr(master ? "no_master" : "no_student"), e, color_dim, ui::font_kind::normal, DT_WORDBREAK);
            return;
        }
        if (master)
        {
            card_line(dc, h, box, 0, tr("field_session"), value_of(role, "title"));
            card_line(dc, h, box, 1, tr("field_identity"),
                widen(last_status["roles"]["role"]["fingerprint"].as_string().substr(0, 16)));
            card_line(dc, h, box, 2, tr("field_objective"), value_of(role, "objective"));
            card_line(dc, h, box, 3, tr("field_iteration"), value_of(role, "rounds") + L" / " +
                value_of(role, "rounds_planned"));
            card_line(dc, h, box, 4, tr("field_students"), value_of(role, "members"));
            card_line(dc, h, box, 5, tr("field_architecture"), value_of(role, "architecture"));
        }
        else
        {
            card_line(dc, h, box, 0, tr("field_session"), value_of(role, "session"));
            card_line(dc, h, box, 1, tr("field_iteration"), value_of(role, "round"));
            card_line(dc, h, box, 2, tr("field_documents"), value_of(role, "documents"));
            card_line(dc, h, box, 3, tr("field_share"), value_of(role, "data_bytes"));
            card_line(dc, h, box, 4, tr("field_frozen"), value_of(role, "frozen_policy"));
            card_line(dc, h, box, 5, tr("field_last_error"), value_of(role, "last_error"));
        }
    }

    int state_footer(HWND h, const RECT& c);

    void paint_state_page(HDC dc, HWND h, const RECT& c, int top)
    {
        const int footer = state_footer(h, c);
        const RECT line = {c.left, c.bottom - footer, c.right, c.bottom - footer + 1};
        HBRUSH bar = CreateSolidBrush(RGB(228, 231, 238));
        FillRect(dc, &line, bar);
        DeleteObject(bar);
        const json& s = last_status;
        if (!s.is_object() || !s.contains("compute"))
        {
            RECT box = {c.left, top, c.right, top + sc(h, 70)};
            card(dc, box, color_card, color_edge);
            RECT t = {box.left + sc(h, 14), box.top + sc(h, 14), box.right - sc(h, 14), box.bottom};
            write(dc, tr("no_service"), t, color_dim, ui::font_kind::normal, DT_WORDBREAK);
            return;
        }
        const int gap = sc(h, 14), half = (c.right - c.left - gap) / 2, tall = sc(h, 196);
        RECT left = {c.left, top, c.left + half, top + tall};
        RECT right = {c.left + half + gap, top, c.right, top + tall};
        paint_role_card(dc, h, left, true, s);
        paint_role_card(dc, h, right, false, s);

        const int row = top + tall + gap, band = sc(h, 92), third = (c.right - c.left - 2 * gap) / 3;
        const json& r = s["readings"];
        for (int i = 0; i < 3; ++i)
        {
            RECT box = {c.left + i * (third + gap), row, c.left + i * (third + gap) + third, row + band};
            card(dc, box, color_card, color_edge);
            RECT k = {box.left + sc(h, 14), box.top + sc(h, 12), box.right - sc(h, 14), box.top + sc(h, 28)};
            RECT v = {box.left + sc(h, 14), box.top + sc(h, 30), box.right - sc(h, 14), box.top + sc(h, 58)};
            RECT n = {box.left + sc(h, 14), box.top + sc(h, 60), box.right - sc(h, 14), box.bottom - sc(h, 8)};
            if (i == 0)
            {
                write(dc, tr("tab_workspace"), k, color_dim, ui::font_kind::note);
                write(dc, widen(ui::format_size(static_cast<unsigned long long>(
                    std::max(0.0, s["budget"].as_double())))), v, color_ink, ui::font_kind::subtitle);
                write(dc, tr("reserve") + L" " + widen(ui::format_size(static_cast<unsigned long long>(
                    std::max(0.0, s["reserve"].as_double())))), n, color_dim, ui::font_kind::note);
            }
            else if (i == 1)
            {
                write(dc, tr("compute_state"), k, color_dim, ui::font_kind::note);
                const bool on = s["compute"].as_bool();
                write(dc, on ? tr("computing") : (s["enabled"].as_bool() ? tr("paused") : tr("disabled")), v,
                    on ? color_good : color_ink, ui::font_kind::subtitle);
                std::wstring why;
                const json& reasons = s["reasons"];
                for (const json& x : reasons.elements())
                    why += (why.empty() ? L"" : L", ") + tr(x.as_string());
                write(dc, why.empty() ? tr("cap") + L" " + std::to_wstring(s["cpu_cap"].as_int()) + L" %" : why, n,
                    color_dim, ui::font_kind::note);
            }
            else
            {
                write(dc, tr("readings"), k, color_dim, ui::font_kind::note);
                write(dc, number(r["cpu_celsius"].as_double(-1), "\xC2\xB0" "C"), v, color_ink,
                    ui::font_kind::subtitle);
                const double memory = r["memory_available"].as_double(-1);
                write(dc, L"GPU " + number(r["gpu_celsius"].as_double(-1), "\xC2\xB0" "C") + L"   " +
                    tr("memory_available") + L" " + number(memory < 0 ? -1 : memory * 100, "%"), n, color_dim,
                    ui::font_kind::note);
            }
        }
    }

    // The height a row takes: a folder carries its field under its name, the others beside it.
    int row_height(HWND h, const field& f)
    {
        return sc(h, f.kind == row_kind::folder || f.kind == row_kind::file ? 76 : 52);
    }

    /*
        The height the status of a page takes above its cards: what the service says of the roles on the
        pages that lead them, of the policy and of the relay on the others.  A page without rows gives it
        everything it has.
    */
    // How far the cards of the page are scrolled, and what they take in all; a page change starts over.
    int scroll = 0, page_height = 0;

    /*
        What a page gives to each of its parts: the status of the service on its card, the cards of the
        settings between it and the bar of the actions, and that bar.  A window too short for all three
        takes from the status first, and leaves the cards nothing rather than a band turned inside out.
    */
    struct page_space
    {
        int status = 0;         // the height of the card of the status
        int footer = 0;         // the height of the bar of the actions
        int cards_top = 0;      // the band the cards of the settings are drawn and placed in
        int cards_bottom = 0;
    };

    int footer_height(HWND h, const RECT& c);

    page_space space_of_page(HWND h, const RECT& c, int top, bool has_rows)
    {
        page_space p;
        p.footer = footer_height(h, c);
        const int whole = std::max(0, static_cast<int>(c.bottom - top) - p.footer);
        const bool roles = current_page == tab_master || current_page == tab_student;
        // The status takes a share of the page, between a floor and a ceiling: the roles say the most.
        const int wanted = std::max<int>(sc(h, roles ? 150 : 96),
            std::min<int>(sc(h, roles ? 300 : 190), whole * (roles ? 38 : 28) / 100));
        if (!has_rows)
        {
            p.status = whole;
            p.cards_top = p.cards_bottom = c.bottom - p.footer;
            return p;
        }
        // The cards keep room for one of them at least; what is left over goes to the status.
        p.status = std::max(sc(h, 60), std::min(wanted, whole - sc(h, 120)));
        p.cards_top = top + p.status + sc(h, 16);
        p.cards_bottom = c.bottom - p.footer;
        if (p.cards_bottom - p.cards_top < sc(h, 60))
        {
            // A window too short for both: the status keeps what the cards cannot use.
            p.cards_top = p.cards_bottom = c.bottom - p.footer;
            p.status = whole;
        }
        return p;
    }

    /*
        The actions of the page in their bar: each takes the width of its text, and the bar wraps onto
        another row when the next one would leave the page.  The places are given from the top of the bar.
    */
    std::vector<RECT> wrapped_places(HWND h, const RECT& c, const std::vector<HWND>& buttons, int& rows);

    std::vector<RECT> action_places(HWND h, const RECT& c, int& rows)
    {
        std::vector<HWND> buttons;
        for (const action& a : actions)
            if (a.tab == current_page) buttons.push_back(a.button);
        return wrapped_places(h, c, buttons, rows);
    }


    // The card a group of rows makes: its heading, its rows and the place it takes.
    struct group_box
    {
        const char* heading;
        std::vector<size_t> rows;   // the rows of the page, by their rank among the fields
        RECT box;                   // the card itself, under its heading
    };

    /*
        The cards of a page: the rows of the page gathered by their heading, in the order they are
        declared, laid out in one or two columns according to the width, the shorter column taking the
        next card.  The place of each row is kept in the field it belongs to.
    */
    std::vector<group_box> page_groups(HWND h, const RECT& c, const page_space& room)
    {
        std::vector<group_box> groups;
        for (size_t i = 0; i < fields.size(); ++i)
        {
            if (fields[i].tab != current_page) continue;
            if (groups.empty() || std::string(groups.back().heading) != fields[i].group)
            {
                group_box g;
                g.heading = fields[i].group;
                g.box = RECT{0, 0, 0, 0};
                groups.push_back(g);
            }
            groups.back().rows.push_back(i);
        }
        if (groups.empty())
        {
            // A page without rows scrolls nothing: the wheel is left to what it holds.
            page_height = 0;
            return groups;
        }
        const int pad = sc(h, 14), head = sc(h, 26);
        const int inner = c.right - c.left;
        const int columns = inner >= sc(h, 620) ? 2 : 1;
        const int width = (inner - (columns - 1) * pad) / columns;
        std::vector<int> height(static_cast<size_t>(columns), room.cards_top);
        const int started = room.cards_top;
        for (group_box& g : groups)
        {
            size_t column = 0;
            for (size_t k = 1; k < height.size(); ++k)
                if (height[k] < height[column]) column = k;
            int rows_height = sc(h, 10);
            for (size_t i : g.rows) rows_height += row_height(h, fields[i]);
            const int left = c.left + static_cast<int>(column) * (width + pad);
            g.box = RECT{left, height[column] + head, left + width, height[column] + head + rows_height};
            int y = g.box.top + sc(h, 5);
            for (size_t i : g.rows)
            {
                fields[i].box = RECT{g.box.left, y, g.box.right, y + row_height(h, fields[i])};
                y = fields[i].box.bottom;
            }
            height[column] = g.box.bottom + sc(h, 16);
        }
        int lowest = started;
        for (size_t k = 0; k < height.size(); ++k) lowest = std::max(lowest, height[k]);
        page_height = lowest - started;
        // What the window shows of the cards, once the page is scrolled.
        for (group_box& g : groups)
        {
            g.box.top -= scroll;
            g.box.bottom -= scroll;
            for (size_t i : g.rows)
            {
                fields[i].box.top -= scroll;
                fields[i].box.bottom -= scroll;
            }
        }
        return groups;
    }

    // The places of a bar of buttons, wrapped onto as many rows as the width of the page needs.
    std::vector<RECT> wrapped_places(HWND h, const RECT& c, const std::vector<HWND>& buttons, int& rows)
    {
        std::vector<RECT> places;
        const int height = sc(h, 32), gap = sc(h, 8);
        int x = c.left, y = 0;
        rows = 0;
        for (HWND b : buttons)
        {
            const int width = ui::button_width(b, sc(h, 104));
            if (rows == 0) rows = 1;
            else if (x + width > c.right)
            {
                x = c.left;
                y += height + gap;
                ++rows;
            }
            places.push_back(RECT{x, y, x + width, y + height});
            x += width + gap;
        }
        return places;
    }

    int bar_height(HWND h, int rows)
    {
        return rows == 0 ? 0 : rows * sc(h, 32) + (rows - 1) * sc(h, 8) + sc(h, 26);
    }

    int footer_height(HWND h, const RECT& c)
    {
        int rows = 0;
        action_places(h, c, rows);
        return bar_height(h, rows);
    }

    std::vector<RECT> state_places(HWND h, const RECT& c, int& rows)
    {
        return wrapped_places(h, c, {enable_button, disable_button, selftest_button}, rows);
    }

    int state_footer(HWND h, const RECT& c)
    {
        int rows = 0;
        state_places(h, c, rows);
        return bar_height(h, rows);
    }

    // A switch: the navy of the component when it is on, grey when it is off, with its knob.
    void paint_switch(HDC dc, HWND h, const RECT& where, bool on)
    {
        const int width = sc(h, 38), height = sc(h, 21);
        const RECT box = {where.right - width, (where.top + where.bottom) / 2 - height / 2, where.right,
            (where.top + where.bottom) / 2 + height - height / 2};
        card(dc, box, on ? RGB(22, 36, 79) : RGB(201, 206, 219), on ? RGB(22, 36, 79) : RGB(201, 206, 219),
            12);
        const int knob = sc(h, 16), margin = sc(h, 3);
        const int left = on ? box.right - knob - margin : box.left + margin;
        const RECT round = {left, box.top + margin, left + knob, box.top + margin + knob};
        card(dc, round, RGB(255, 255, 255), RGB(255, 255, 255), 10);
    }

    // The cards of a page of rows, each row with its name, the line that explains it and its value.
    void paint_form_page(HDC dc, HWND h, const RECT& c, int top)
    {
        int rows_here = 0;
        for (const field& f : fields)
            if (f.tab == current_page) ++rows_here;
        const page_space room = space_of_page(h, c, top, rows_here > 0);
        const std::vector<group_box> groups = page_groups(h, c, room);
        RECT status = {c.left, top, c.right, top + room.status};
        card(dc, status, color_card, color_edge);
        if (groups.empty() || room.cards_bottom - room.cards_top <= 0)
        {
            if (room.footer == 0) return;
            const RECT only = {c.left, c.bottom - room.footer, c.right, c.bottom - room.footer + 1};
            HBRUSH line = CreateSolidBrush(RGB(228, 231, 238));
            FillRect(dc, &only, line);
            DeleteObject(line);
            return;
        }
        // Nothing of the cards is drawn over the status of the page or over the bar of its actions.
        const int saved = SaveDC(dc);
        IntersectClipRect(dc, c.left, room.cards_top, c.right, room.cards_bottom);
        for (const group_box& g : groups)
        {
            RECT heading = {g.box.left + sc(h, 2), g.box.top - sc(h, 22), g.box.right, g.box.top - sc(h, 2)};
            write(dc, tr(g.heading), heading, color_ink, ui::font_kind::bold, DT_SINGLELINE | DT_BOTTOM);
            card(dc, g.box, color_card, color_edge);
            bool first = true;
            for (size_t i : g.rows)
            {
                const field& f = fields[i];
                if (!first)
                {
                    const RECT line = {f.box.left + sc(h, 1), f.box.top, f.box.right - sc(h, 1),
                        f.box.top + 1};
                    HBRUSH edge = CreateSolidBrush(RGB(240, 241, 245));
                    FillRect(dc, &line, edge);
                    DeleteObject(edge);
                }
                first = false;
                // What the value of the row takes on the right, which its name and its line stop at.
                const int value = f.kind == row_kind::folder || f.kind == row_kind::file ? 0
                    : f.kind == row_kind::number ? sc(h, 150)
                    : f.kind == row_kind::choice ? sc(h, 170)
                    : f.kind == row_kind::toggle ? sc(h, 60) : sc(h, 200);
                const int wide = f.box.right - f.box.left - sc(h, 28) - value;
                RECT name = {f.box.left + sc(h, 14), f.box.top + sc(h, 11),
                    f.box.left + sc(h, 14) + std::max(sc(h, 60), wide), f.box.top + sc(h, 29)};
                write(dc, tr(f.label), name, color_ink, ui::font_kind::normal, DT_SINGLELINE);
                RECT hint = {name.left, name.bottom, name.right, name.bottom + sc(h, 18)};
                write(dc, tr(std::string(f.label) + "_hint"), hint, color_dim, ui::font_kind::note,
                    DT_SINGLELINE | DT_END_ELLIPSIS);
                if (f.kind == row_kind::toggle)
                {
                    RECT where = {f.box.left, f.box.top, f.box.right - sc(h, 14), f.box.bottom};
                    paint_switch(dc, h, where, typed_choice(f.label) != "no");
                }
                else if (f.kind == row_kind::number && *f.unit)
                {
                    RECT where = {f.box.right - sc(h, 68), f.box.top, f.box.right - sc(h, 14), f.box.bottom};
                    write(dc, tr(f.unit), where, color_dim, ui::font_kind::note,
                        DT_SINGLELINE | DT_VCENTER | DT_RIGHT);
                }
            }
        }
        RestoreDC(dc, saved);
        if (room.footer == 0) return;
        const RECT line = {c.left, c.bottom - room.footer, c.right, c.bottom - room.footer + 1};
        HBRUSH edge = CreateSolidBrush(RGB(228, 231, 238));
        FillRect(dc, &line, edge);
        DeleteObject(edge);
    }

    // ------------------------------------------------------------------------------------------
    // The page of observation, which the window draws whole.

    // Where the moving parts of the page stand: one step every fiftieth of a second.
    int phase = 0;

    void bar(HDC dc, HWND h, const RECT& where, double part, COLORREF color)
    {
        card(dc, where, RGB(236, 238, 242), RGB(236, 238, 242), 3);
        const int width = static_cast<int>((where.right - where.left) *
            std::max(0.0, std::min(1.0, part)));
        if (width <= 0) return;
        const RECT filled = {where.left, where.top, where.left + width, where.bottom};
        card(dc, filled, color, color, 3);
        (void)h;
    }

    void line_between(HDC dc, int x1, int y1, int x2, int y2, COLORREF color, int width, bool dashed)
    {
        HPEN pen = CreatePen(dashed ? PS_DOT : PS_SOLID, width, color);
        const HGDIOBJ old = SelectObject(dc, pen);
        MoveToEx(dc, x1, y1, nullptr);
        LineTo(dc, x2, y2);
        SelectObject(dc, old);
        DeleteObject(pen);
    }

    // A node of the session drawn as a rounded box: a count, what it counts, and its own figures under it.
    void pool_node(HDC dc, HWND h, const RECT& box, const std::wstring& count, const std::wstring& what,
        COLORREF ink, COLORREF fill, COLORREF edge, bool dashed)
    {
        const int radius = sc(h, 10);
        if (dashed)
        {
            HPEN pen = CreatePen(PS_DOT, sc(h, 2), edge);
            const HGDIOBJ old_pen = SelectObject(dc, pen);
            const HGDIOBJ old_brush = SelectObject(dc, GetStockObject(NULL_BRUSH));
            RoundRect(dc, box.left, box.top, box.right, box.bottom, radius, radius);
            SelectObject(dc, old_brush);
            SelectObject(dc, old_pen);
            DeleteObject(pen);
        }
        else
        {
            card(dc, box, fill, edge, 10);
        }
        RECT figure = {box.left, box.top + sc(h, 8), box.right, box.top + sc(h, 34)};
        write(dc, count, figure, ink, ui::font_kind::title, DT_SINGLELINE | DT_CENTER);
        RECT under = {box.left + sc(h, 4), box.top + sc(h, 34), box.right - sc(h, 4), box.bottom - sc(h, 4)};
        write(dc, what, under, color_dim, ui::font_kind::note, DT_CENTER | DT_WORDBREAK);
    }

    /*
        The session: its master, then its students gathered in one node of their own and those waiting to
        join in another, so that a session of two students and a session of two hundred read the same.
        The node of the students carries what the round under way heard of them, which is what a master
        watches: how many it drew for the round and how many have already sent their update.  With a
        subscription alone, this computer is the one student of a master it does not lead.
    */
    void paint_session_card(HDC dc, HWND h, const RECT& box, const json& s)
    {
        card(dc, box, color_card, color_edge);
        RECT heading = {box.left + sc(h, 16), box.top + sc(h, 12), box.right - sc(h, 16), box.top + sc(h, 32)};
        write(dc, tr("card_session"), heading, color_ink, ui::font_kind::bold, DT_SINGLELINE);
        const json& roles = s["roles"];
        const bool leads = roles.is_object() && roles.contains("master");
        const bool joined = roles.is_object() && roles.contains("student");
        if (!leads && !joined)
        {
            RECT where = {box.left + sc(h, 16), box.top + sc(h, 44), box.right - sc(h, 16),
                box.bottom - sc(h, 16)};
            write(dc, tr("no_session_yet"), where, color_dim, ui::font_kind::note, DT_WORDBREAK);
            return;
        }
        // What the pool of the session holds, from the members the master reports one by one.
        int at_work = 0, waiting = 0, in_cohort = 0, contributed = 0;
        if (leads)
        {
            const json& master = roles["master"];
            if (master["pool"].is_array())
                for (const json& m : master["pool"].elements())
                {
                    if (m["joining"].as_bool(false)) { ++waiting; continue; }
                    ++at_work;
                    if (m["in_cohort"].as_bool(false)) ++in_cohort;
                    if (m["contributed"].as_bool(false)) ++contributed;
                }
            else
            {
                at_work = static_cast<int>(master["members"].as_int(0));
            }
            if (master["pending"].is_array())
                waiting += static_cast<int>(master["pending"].size());
        }
        else
        {
            at_work = 1;
        }
        const int cx = (box.left + box.right) / 2;
        const int top = box.top + sc(h, 48);
        const int master_y = top + sc(h, 24);
        // The master breathes while the session runs, at the top of the drawing.
        const int breath = sc(h, 15) + static_cast<int>(sc(h, 3) * (1.0 + std::sin(phase / 24.0)) / 2.0);
        const int node_width = std::min<int>(box.right - box.left - sc(h, 64), sc(h, 212));
        const int node_left = cx - node_width / 2, node_right = cx + node_width / 2;
        const RECT work = {node_left, master_y + sc(h, 58), node_right, master_y + sc(h, 126)};
        const RECT wait = {node_left + sc(h, 30), work.bottom + sc(h, 16), node_right - sc(h, 30),
            work.bottom + sc(h, 62)};
        // The link from the master to the node of its students, with the pulse of what travels it.
        line_between(dc, cx, master_y + breath, cx, work.top, RGB(207, 224, 247), sc(h, 3), false);
        if (at_work > 0)
            for (int i = 0; i < 2; ++i)
            {
                const double at = std::fmod(phase / 90.0 + i * 0.5, 1.0);
                const int y = work.top - static_cast<int>((work.top - master_y - breath) * at);
                dot(dc, cx, y, sc(h, 3), color_student);
            }
        if (waiting > 0)
            line_between(dc, cx, work.bottom, cx, wait.top, RGB(201, 206, 219), sc(h, 2), true);
        dot(dc, cx, master_y, breath, leads ? color_master : color_student);
        dot(dc, cx, master_y, sc(h, 6), RGB(255, 255, 255));
        RECT named = {cx - sc(h, 70), master_y + breath + sc(h, 4), cx + sc(h, 70), master_y + breath + sc(h, 22)};
        write(dc, leads ? tr("label_master") : tr("label_their_master"), named, color_dim,
            ui::font_kind::note, DT_SINGLELINE | DT_CENTER);
        // The students, gathered: their number, and what the round under way heard of them.
        pool_node(dc, h, work, std::to_wstring(at_work),
            leads ? tr("pool_at_work") : tr("label_here"), color_ink, RGB(246, 249, 254),
            RGB(207, 224, 247), false);
        if (leads)
        {
            RECT figures = {work.left + sc(h, 10), work.bottom - sc(h, 22), work.right - sc(h, 10),
                work.bottom - sc(h, 4)};
            write(dc, std::to_wstring(in_cohort) + L" " + tr("pool_drawn") + L"   " +
                std::to_wstring(contributed) + L" " + tr("pool_sent"), figures, color_dim,
                ui::font_kind::note, DT_SINGLELINE | DT_CENTER);
        }
        if (waiting > 0)
            pool_node(dc, h, wait, std::to_wstring(waiting), tr("pool_waiting"), color_dim,
                color_card, RGB(201, 206, 219), true);
        // What the session counts, under a line.
        const RECT rule = {box.left + sc(h, 16), box.bottom - sc(h, 48), box.right - sc(h, 16),
            box.bottom - sc(h, 47)};
        HBRUSH edge = CreateSolidBrush(RGB(240, 241, 245));
        FillRect(dc, &rule, edge);
        DeleteObject(edge);
        const int third = (box.right - box.left - sc(h, 32)) / 3;
        const std::wstring values[3] = {
            std::to_wstring(at_work + waiting) + L" " + tr("word_members"),
            std::to_wstring(leads ? roles["master"]["queued"].as_int(0)
                : roles["student"]["queued"].as_int(0)) + L" " + tr("word_queued"),
            tr("iteration") + L" " + std::to_wstring(leads ? roles["master"]["rounds"].as_int(0)
                : roles["student"]["round"].as_int(0))};
        for (int i = 0; i < 3; ++i)
        {
            RECT where = {box.left + sc(h, 16) + i * third, box.bottom - sc(h, 38),
                box.left + sc(h, 16) + (i + 1) * third, box.bottom - sc(h, 16)};
            write(dc, values[i], where, i == 2 ? color_ink : color_dim, ui::font_kind::note, DT_WORDBREAK);
        }
    }

    // The validated loss of the iterations, its curve, and the strip that says how each one went.
    void paint_loss_card(HDC dc, HWND h, const RECT& box, const json& roles)
    {
        card(dc, box, color_card, color_edge);
        RECT heading = {box.left + sc(h, 16), box.top + sc(h, 12), box.right - sc(h, 16), box.top + sc(h, 32)};
        write(dc, tr("card_loss"), heading, color_ink, ui::font_kind::bold, DT_SINGLELINE);
        std::vector<double> losses;
        std::vector<bool> accepted;
        if (roles.is_object() && roles.contains("master"))
            for (const json& r : roles["master"]["last_rounds"].elements())
            {
                accepted.push_back(r["accepted"].as_bool(false));
                if (r.contains("validated")) losses.push_back(r["validated"].as_double());
            }
        else if (roles.is_object() && roles.contains("student") && roles["student"].contains("local_loss"))
        {
            losses.push_back(roles["student"]["local_loss"].as_double());
            accepted.push_back(true);
        }
        if (losses.empty())
        {
            RECT where = {box.left + sc(h, 16), box.top + sc(h, 40), box.right - sc(h, 16),
                box.bottom - sc(h, 16)};
            write(dc, tr("no_loss_yet"), where, color_dim, ui::font_kind::note, DT_WORDBREAK);
            return;
        }
        const double last = losses.back();
        RECT value = {box.left + sc(h, 16), box.top + sc(h, 32), box.right - sc(h, 16), box.top + sc(h, 62)};
        write(dc, widen(ui::format_decimal(last, 3)), value, color_ink, ui::font_kind::subtitle,
            DT_SINGLELINE);
        if (losses.size() > 1)
        {
            const double delta = last - losses[losses.size() - 2];
            RECT where = {box.left + sc(h, 90), box.top + sc(h, 40), box.right - sc(h, 16),
                box.top + sc(h, 60)};
            write(dc, (delta <= 0 ? std::wstring(L"\x2212 ") : std::wstring(L"+ ")) +
                widen(ui::format_decimal(std::fabs(delta), 3)) + L" " + tr("since_last"), where,
                delta <= 0 ? color_good : color_dim, ui::font_kind::note, DT_SINGLELINE);
        }
        // The curve, from the oldest iteration to the newest, over the room the card leaves.
        const RECT plot = {box.left + sc(h, 16), box.top + sc(h, 68), box.right - sc(h, 16),
            box.bottom - sc(h, 44)};
        double low = losses[0], high = losses[0];
        for (double v : losses)
        {
            low = std::min(low, v);
            high = std::max(high, v);
        }
        if (high - low < 1e-6) high = low + 1.0;
        for (int i = 0; i < 3; ++i)
        {
            const int y = plot.top + (plot.bottom - plot.top) * i / 2;
            const RECT rule = {plot.left, y, plot.right, y + 1};
            HBRUSH grid = CreateSolidBrush(i == 2 ? RGB(236, 238, 242) : RGB(244, 245, 247));
            FillRect(dc, &rule, grid);
            DeleteObject(grid);
        }
        std::vector<POINT> points;
        for (size_t i = 0; i < losses.size(); ++i)
        {
            POINT p;
            p.x = plot.left + static_cast<int>((plot.right - plot.left) *
                (losses.size() == 1 ? 0.5 : static_cast<double>(i) / static_cast<double>(losses.size() - 1)));
            p.y = plot.bottom - static_cast<int>((plot.bottom - plot.top) * (losses[i] - low) / (high - low));
            points.push_back(p);
        }
        HPEN pen = CreatePen(PS_SOLID, sc(h, 2), RGB(22, 36, 79));
        const HGDIOBJ old = SelectObject(dc, pen);
        if (points.size() > 1) Polyline(dc, &points[0], static_cast<int>(points.size()));
        SelectObject(dc, old);
        DeleteObject(pen);
        dot(dc, points.back().x, points.back().y, sc(h, 4), RGB(22, 36, 79));
        // The strip of the iterations: one mark each, green when it was accepted.
        const int strip = box.bottom - sc(h, 34), wide = box.right - box.left - sc(h, 32);
        const size_t marks = std::max<size_t>(accepted.size(), 1);
        int taken = 0;
        for (size_t i = 0; i < accepted.size(); ++i)
        {
            const int width = wide / static_cast<int>(marks) - sc(h, 3);
            const RECT mark = {box.left + sc(h, 16) + taken, strip, box.left + sc(h, 16) + taken + width,
                strip + sc(h, 8)};
            card(dc, mark, accepted[i] ? color_good : RGB(217, 178, 58),
                accepted[i] ? color_good : RGB(217, 178, 58), 2);
            taken += width + sc(h, 3);
        }
        int kept = 0;
        for (size_t i = 0; i < accepted.size(); ++i)
            if (accepted[i]) ++kept;
        RECT caption = {box.left + sc(h, 16), box.bottom - sc(h, 22), box.right - sc(h, 16),
            box.bottom - sc(h, 6)};
        write(dc, std::to_wstring(accepted.size()) + L" " + tr("word_iterations") + L", " +
            std::to_wstring(kept) + L" " + tr("word_accepted"), caption, color_dim, ui::font_kind::note,
            DT_SINGLELINE);
    }

    // What the generation of the dialogues of a distillation has done, and where it stands.
    void paint_generation_card(HDC dc, HWND h, const RECT& box, const json& d)
    {
        card(dc, box, color_card, color_edge);
        RECT heading = {box.left + sc(h, 16), box.top + sc(h, 12), box.right - sc(h, 16), box.top + sc(h, 32)};
        write(dc, tr("card_generation"), heading, color_ink, ui::font_kind::bold, DT_SINGLELINE);
        if (!d.is_object() || !d.contains("step"))
        {
            RECT where = {box.left + sc(h, 16), box.top + sc(h, 36), box.right - sc(h, 16),
                box.bottom - sc(h, 12)};
            write(dc, tr("no_generation"), where, color_dim, ui::font_kind::note, DT_WORDBREAK);
            return;
        }
        const std::string step = d["step"].as_string();
        static const std::vector<std::string> steps = {"preparing", "reading", "downloading", "loading",
            "generating", "done", "stopped", "failed"};
        std::wstring where_it_is = std::find(steps.begin(), steps.end(), step) != steps.end()
            ? tr("step_" + step) : widen(step);
        if (d["teacher"].as_int(0) > 0)
            where_it_is += L", " + tr("teacher_rank") + L" " + std::to_wstring(d["teacher"].as_int()) +
                L" " + tr("of") + L" " + std::to_wstring(d["teachers"].as_int());
        RECT line = {box.left + sc(h, 16), box.top + sc(h, 34), box.right - sc(h, 16), box.top + sc(h, 52)};
        write(dc, where_it_is, line, color_ink, ui::font_kind::normal, DT_SINGLELINE | DT_END_ELLIPSIS);
        const int kept = d["counts"].is_object() ? static_cast<int>(d["counts"]["kept"].as_int(0)) : 0;
        const int target = std::max<int>(1, static_cast<int>(d["target"].as_int(0)));
        const RECT gauge = {box.left + sc(h, 16), box.top + sc(h, 58), box.right - sc(h, 16),
            box.top + sc(h, 64)};
        bar(dc, h, gauge, static_cast<double>(kept) / target, color_master);
        RECT counts = {box.left + sc(h, 16), box.top + sc(h, 68), box.right - sc(h, 16), box.top + sc(h, 86)};
        write(dc, tr("kept") + L" " + std::to_wstring(kept) + L" " + tr("of") + L" " +
            std::to_wstring(d["target"].as_int(0)) + L", " + std::to_wstring(d["held"].as_int(0)) + L" " +
            tr("held"), counts, color_dim, ui::font_kind::note, DT_SINGLELINE | DT_END_ELLIPSIS);
    }

    /*
        What a subscription has spent of its privacy budget: the epsilon the student counts against the
        bound its policy set, which stops its contribution when it is reached.  Nothing is drawn where
        this computer leads alone or where the policy sets no bound.
    */
    // Whether a subscription of this computer counts a budget, which gives it a column of the readings.
    bool roles_hold_budget(const json& roles)
    {
        if (!roles.is_object() || !roles.contains("student")) return false;
        const json& st = roles["student"];
        return st["epsilon_max"].as_double(0) > 0 && st["epsilon"].as_double(-1) >= 0;
    }

    bool paint_budget(HDC dc, HWND h, const RECT& box, const json& roles)
    {
        if (!roles.is_object() || !roles.contains("student")) return false;
        const json& st = roles["student"];
        const double max = st["epsilon_max"].as_double(0), spent = st["epsilon"].as_double(-1);
        if (!(max > 0) || spent < 0) return false;
        RECT name = {box.left, box.top, box.right, box.top + sc(h, 16)};
        write(dc, tr("word_budget"), name, color_dim, ui::font_kind::note, DT_SINGLELINE);
        RECT value = {box.left, box.top + sc(h, 16), box.right, box.top + sc(h, 38)};
        write(dc, std::to_wstring(static_cast<int>(std::lround(std::min(100.0, 100 * spent / max)))) + L" %", value,
            color_ink, ui::font_kind::bold, DT_SINGLELINE);
        const RECT gauge = {box.left, box.top + sc(h, 42), box.right, box.top + sc(h, 48)};
        const double part = spent / max;
        bar(dc, h, gauge, part, part > 0.8 ? RGB(217, 178, 58) : color_student);
        return true;
    }

    /*
        What a subscription exchanged with the relay today, against the daily quota of the policy of this
        computer (D31), which holds its sendings and its downloads until the next day once reached.  Nothing
        is drawn where the policy sets no quota.
    */
    bool roles_hold_transfer(const json& roles)
    {
        if (!roles.is_object() || !roles.contains("student")) return false;
        return roles["student"]["transfer"]["quota"].as_int(0) > 0;
    }

    bool paint_transfer(HDC dc, HWND h, const RECT& box, const json& roles)
    {
        if (!roles_hold_transfer(roles)) return false;
        const json& t = roles["student"]["transfer"];
        const double quota = static_cast<double>(t["quota"].as_int(0));
        const double used = static_cast<double>(std::max<long long>(0, t["bytes"].as_int(0)));
        const double part = std::min(1.0, used / quota);
        RECT name = {box.left, box.top, box.right, box.top + sc(h, 16)};
        write(dc, tr("word_transfer"), name, color_dim, ui::font_kind::note, DT_SINGLELINE);
        RECT value = {box.left, box.top + sc(h, 16), box.right, box.top + sc(h, 38)};
        write(dc, std::to_wstring(static_cast<int>(std::lround(100 * part))) + L" %", value, color_ink,
            ui::font_kind::bold, DT_SINGLELINE);
        const RECT gauge = {box.left, box.top + sc(h, 42), box.right, box.top + sc(h, 48)};
        bar(dc, h, gauge, part, part > 0.8 ? RGB(217, 178, 58) : color_student);
        return true;
    }

    // What this computer gives to the session: its computation and the readings that bound it.
    void paint_gauges_card(HDC dc, HWND h, const RECT& box, const json& s)
    {
        card(dc, box, color_card, color_edge);
        RECT heading = {box.left + sc(h, 16), box.top + sc(h, 12), box.right - sc(h, 16), box.top + sc(h, 32)};
        write(dc, tr("card_gauges"), heading, color_ink, ui::font_kind::bold, DT_SINGLELINE);
        const json& r = s["readings"];
        const double cpu = r["cpu_celsius"].as_double(-1), gpu = r["gpu_celsius"].as_double(-1);
        const double memory = r["memory_available"].as_double(-1);
        const int cap = static_cast<int>(s["cpu_cap"].as_int(0));
        const std::wstring names[3] = {tr("word_intensity"), tr("word_processor"),
            gpu > 0 ? tr("word_card") : tr("word_memory")};
        const std::wstring values[3] = {std::to_wstring(cap) + L" %",
            cpu > 0 ? widen(ui::format_decimal(cpu, 0)) + L"\x00B0" L"C" : L"-",
            gpu > 0 ? widen(ui::format_decimal(gpu, 0)) + L"\x00B0" L"C"
                : (memory >= 0 ? widen(ui::format_decimal(memory * 100, 0)) + L" %" : L"-")};
        const double parts[3] = {cap / 100.0, cpu > 0 ? cpu / 100.0 : 0.0,
            gpu > 0 ? gpu / 100.0 : (memory >= 0 ? memory : 0.0)};
        const COLORREF colors[3] = {color_student, cpu > 75 ? RGB(217, 178, 58) : color_good,
            gpu > 75 ? RGB(217, 178, 58) : color_good};
        // The budget of a subscription, and what it exchanged today under a quota, take a column each beside the
        // readings.
        const bool budget = roles_hold_budget(s["roles"]), transfer = roles_hold_transfer(s["roles"]);
        const int columns = 3 + (budget ? 1 : 0) + (transfer ? 1 : 0);
        const int third = (box.right - box.left - sc(h, 32)) / columns;
        int column = 3;
        const auto place = [&](int at) {
            const int left = box.left + sc(h, 16) + at * third;
            return RECT{left, box.top + sc(h, 36), at + 1 == columns ? box.right - sc(h, 16) :
                left + third - sc(h, 10), box.top + sc(h, 90)};
        };
        if (budget)
            paint_budget(dc, h, place(column++), s["roles"]);
        if (transfer)
            paint_transfer(dc, h, place(column), s["roles"]);
        for (int i = 0; i < 3; ++i)
        {
            const int left = box.left + sc(h, 16) + i * third;
            RECT name = {left, box.top + sc(h, 36), left + third - sc(h, 10), box.top + sc(h, 52)};
            write(dc, names[i], name, color_dim, ui::font_kind::note, DT_SINGLELINE);
            RECT value = {left, box.top + sc(h, 52), left + third - sc(h, 10), box.top + sc(h, 74)};
            write(dc, values[i], value, color_ink, ui::font_kind::bold, DT_SINGLELINE);
            const RECT gauge = {left, box.top + sc(h, 78), left + third - sc(h, 10), box.top + sc(h, 84)};
            bar(dc, h, gauge, parts[i], colors[i]);
        }
    }

    // What the roles did, the newest first.
    void paint_events_card(HDC dc, HWND h, const RECT& box, const json& roles)
    {
        card(dc, box, color_card, color_edge);
        RECT heading = {box.left + sc(h, 16), box.top + sc(h, 12), box.right - sc(h, 16), box.top + sc(h, 32)};
        write(dc, tr("card_events"), heading, color_ink, ui::font_kind::bold, DT_SINGLELINE);
        const json& events = roles.is_object() ? roles["events"] : json();
        int y = box.top + sc(h, 38);
        int shown_here = 0;
        for (size_t k = events.size(); k > 0 && y + sc(h, 20) < box.bottom; --k)
        {
            RECT where = {box.left + sc(h, 16), y, box.right - sc(h, 16), y + sc(h, 20)};
            write(dc, widen(events[k - 1].as_string()), where, color_ink, ui::font_kind::note,
                DT_SINGLELINE | DT_END_ELLIPSIS);
            y += sc(h, 20);
            ++shown_here;
        }
        if (shown_here == 0)
        {
            RECT where = {box.left + sc(h, 16), box.top + sc(h, 38), box.right - sc(h, 16),
                box.bottom - sc(h, 12)};
            write(dc, tr("no_events"), where, color_dim, ui::font_kind::note, DT_WORDBREAK);
        }
    }

    void paint_observation_page(HDC dc, HWND h, const RECT& c, int top)
    {
        const json& s = last_status;
        if (!s.is_object() || !s.contains("compute"))
        {
            RECT box = {c.left, top, c.right, c.bottom};
            card(dc, box, color_card, color_edge);
            RECT where = {c.left + sc(h, 16), top + sc(h, 16), c.right - sc(h, 16), top + sc(h, 60)};
            write(dc, tr("no_service"), where, color_dim, ui::font_kind::normal, DT_WORDBREAK);
            return;
        }
        const int gap = sc(h, 14);
        const int left_width = std::min<int>((c.right - c.left) * 45 / 100, sc(h, 360));
        /*
            The upper row takes what it needs and leaves the events the rest, a short window giving the
            row less: the three cards of the right column share its height, and the session faces them.
        */
        const int tall = std::max<int>(sc(h, 290),
            std::min<int>(sc(h, 404), static_cast<int>(c.bottom - top - sc(h, 120))));
        const RECT session = {c.left, top, c.left + left_width, top + tall};
        const int right = c.left + left_width + gap;
        const int loss_tall = (tall - 2 * gap) * 42 / 100, generation_tall = (tall - 2 * gap) * 24 / 100;
        const RECT loss = {right, top, c.right, top + loss_tall};
        const RECT generation = {right, loss.bottom + gap, c.right, loss.bottom + gap + generation_tall};
        const RECT gauges = {right, generation.bottom + gap, c.right, session.bottom};
        const RECT events = {c.left, session.bottom + gap, c.right, c.bottom};
        paint_session_card(dc, h, session, s);
        paint_loss_card(dc, h, loss, s["roles"]);
        paint_generation_card(dc, h, generation, s["distillation"]);
        paint_gauges_card(dc, h, gauges, s);
        paint_events_card(dc, h, events, s["roles"]);
    }

    void paint_window(HDC dc, HWND h)
    {
        RECT c = {};
        GetClientRect(h, &c);
        RECT page = {rail_width(h), 0, c.right, c.bottom};
        const HBRUSH brush = CreateSolidBrush(color_page);
        FillRect(dc, &page, brush);
        DeleteObject(brush);
        paint_rail(dc, h);
        const RECT area = content_rect(h);
        const int top = paint_header(dc, h, area);
        if (current_page == tab_state)
            paint_state_page(dc, h, area, top);
        else if (current_page == tab_observation)
            paint_observation_page(dc, h, area, top);
        else
            paint_form_page(dc, h, area, top);
    }

    // ------------------------------------------------------------------------------------------
    // Where everything goes.

    void layout(int w, int hh)
    {
        const HWND h = window;
        if (!h) return;
        (void)w;
        (void)hh;
        const RECT c = content_rect(h);
        const int top = c.top + sc(h, 62), pad = sc(h, 12);
        const bool state = current_page == tab_state;
        for (HWND b : {enable_button, disable_button, selftest_button})
            ShowWindow(b, state ? SW_SHOW : SW_HIDE);
        const WPARAM normal = reinterpret_cast<WPARAM>(ui::font(h, ui::font_kind::normal));
        const WPARAM mono = reinterpret_cast<WPARAM>(ui::font(h, ui::font_kind::mono));
        // The fonts first: what measures a button reads the font it carries.
        for (HWND b : {enable_button, disable_button, selftest_button})
            SendMessageW(b, WM_SETFONT, normal, TRUE);
        for (action& a : actions)
            if (a.tab == current_page) SendMessageW(a.button, WM_SETFONT, normal, TRUE);
        if (state)
        {
            // The State page has its own cards: the text of the other pages stays out of it.
            ShowWindow(text, SW_HIDE);
            int rows = 0;
            const std::vector<RECT> places = state_places(h, c, rows);
            const int bar = c.bottom - state_footer(h, c) + sc(h, 16);
            size_t at = 0;
            for (HWND b : {enable_button, disable_button, selftest_button})
            {
                if (at >= places.size()) break;
                const RECT& where = places[at++];
                ui::place(b, where.left, bar + where.top, where.right - where.left,
                    where.bottom - where.top);
            }
            return;
        }
        int fields_here = 0;
        for (const field& f : fields)
            if (f.tab == current_page) ++fields_here;
        const page_space room = space_of_page(h, c, top, fields_here > 0);
        const int footer = room.footer;
        /*
            What the service says of the page: on a card of its own above the cards of the settings, or
            over the whole page when it has none.
        */
        // The State page has its cards and the page of observation is drawn whole: neither keeps a text.
        ShowWindow(text, current_page == tab_observation ? SW_HIDE : SW_SHOW);
        SendMessageW(text, WM_SETFONT, current_page == tab_resources ? mono : normal, TRUE);
        ui::place(text, c.left + pad, top + pad, c.right - c.left - 2 * pad,
            std::max<int>(sc(h, 40), room.status - 2 * pad));
        const int cards_top = room.cards_top, cards_bottom = room.cards_bottom;
        /*
            The cards are laid out once to know what the page takes, which bounds the scrolling; a scroll
            that the bound moved lays them out again, so that what is placed is what is painted.
        */
        const int band = std::max(0, cards_bottom - cards_top);
        std::vector<group_box> groups = page_groups(h, c, room);
        const int reach = std::max(0, page_height - band);
        const int wanted = std::max(0, std::min(scroll, reach));
        if (wanted != scroll)
        {
            scroll = wanted;
            groups = page_groups(h, c, room);
        }
        for (field& f : fields)
        {
            if (f.tab != current_page) continue;
            // A row shows its controls once it is whole inside the band: half a row would place them
            // over the status of the page or over its actions, which no clipping of the painting holds.
            const bool seen = band > 0 && f.box.top >= cards_top && f.box.bottom <= cards_bottom;
            ShowWindow(f.edit, seen && f.kind != row_kind::toggle ? SW_SHOW : SW_HIDE);
            if (f.pick) ShowWindow(f.pick, seen ? SW_SHOW : SW_HIDE);
            if (!seen) continue;
            if (f.kind == row_kind::toggle)
            {
                // The switch is a button the window draws: the keyboard reaches it like any other.
                const int wide = sc(h, 38), high = sc(h, 21);
                ui::place(f.pick, f.box.right - sc(h, 14) - wide,
                    (f.box.top + f.box.bottom) / 2 - high / 2, wide, high);
                continue;
            }
            SendMessageW(f.edit, WM_SETFONT, normal, TRUE);
            const int right = f.box.right - sc(h, 14), height = sc(h, 26);
            if (f.kind == row_kind::folder || f.kind == row_kind::file)
            {
                const int button = sc(h, 92), y = f.box.bottom - sc(h, 36);
                ui::place(f.edit, f.box.left + sc(h, 14), y,
                    right - f.box.left - sc(h, 28) - button - sc(h, 8), height);
                ui::place(f.pick, right - button, y - sc(h, 1), button, sc(h, 28));
            }
            else
            {
                const int width = f.kind == row_kind::number ? sc(h, 82)
                    : f.kind == row_kind::choice ? sc(h, 156) : sc(h, 186);
                const int unit = f.kind == row_kind::number && *f.unit ? sc(h, 54) : 0;
                const int y = (f.box.top + f.box.bottom) / 2 - height / 2;
                // A list opens downwards: the height given to it is the one of its list.
                ui::place(f.edit, right - width - unit, y, width,
                    f.kind == row_kind::choice ? sc(h, 140) : height);
            }
        }
        int rows = 0;
        const std::vector<RECT> places = action_places(h, c, rows);
        const int bar = c.bottom - footer + sc(h, 16);
        size_t at = 0;
        for (action& a : actions)
        {
            if (a.tab != current_page || at >= places.size()) continue;
            const RECT& where = places[at++];
            ui::place(a.button, where.left, bar + where.top, where.right - where.left,
                where.bottom - where.top);
        }
        /*
            The bar of the scrolling at the end: showing or hiding it changes the frame of the window,
            which lays the page out again from inside this call, and whatever follows would work from a
            client rectangle that no longer holds.
        */
        SCROLLINFO info = {sizeof(info)};
        info.fMask = SIF_RANGE | SIF_PAGE | SIF_POS;
        info.nMin = 0;
        info.nMax = std::max(0, page_height - 1);
        info.nPage = static_cast<UINT>(std::max(1, band));
        info.nPos = scroll;
        SetScrollInfo(h, SB_VERT, &info, TRUE);
        ShowScrollBar(h, SB_VERT, fields_here > 0 && band > 0 && page_height > band);
    }

    // The timer of the moving parts: on with the page of observation shown, off everywhere else.
    void set_motion(HWND h)
    {
        if (current_page == tab_observation && IsWindowVisible(h)) SetTimer(h, motion_timer, 50, nullptr);
        else KillTimer(h, motion_timer);
    }

    void select_page(HWND h, int which)
    {
        if (which < 0 || which >= tab_count || which == current_page) return;
        current_page = which;
        scroll = 0;
        set_motion(h);
        show_tab_controls(current_page);
        RECT c = {};
        GetClientRect(h, &c);
        layout(c.right, c.bottom);
        if (current_page == tab_data) policy_filled = false;
        shown.clear();
        InvalidateRect(h, nullptr, FALSE);
        refresh();
    }

    LRESULT CALLBACK window_proc(HWND h, UINT msg, WPARAM wp, LPARAM lp)
    {
        switch (msg)
        {
            case WM_CREATE:
            {
                text = CreateWindowExW(0, L"EDIT", L"",
                    WS_CHILD | WS_VISIBLE | WS_VSCROLL | ES_MULTILINE | ES_READONLY, 0, 0, 0, 0, h,
                    reinterpret_cast<HMENU>(id_text), nullptr, nullptr);
                enable_button = ui::button(h, tr("enable"), id_enable, BS_OWNERDRAW);
                disable_button = ui::button(h, tr("disable"), id_disable, BS_OWNERDRAW);
                selftest_button = ui::button(h, tr("selftest"), id_selftest, BS_OWNERDRAW);
                for (size_t i = 0; i < fields.size(); ++i)
                {
                    field& f = fields[i];
                    const int id = static_cast<int>(id_field0 + static_cast<int>(i));
                    if (f.kind == row_kind::choice)
                    {
                        f.edit = ui::combo(h, id);
                        if (std::string(f.label) == "protection")
                            for (const char* level : {"protection_0", "protection_1", "protection_2", "protection_3"})
                                SendMessageW(f.edit, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(tr(level).c_str()));
                        for (const std::wstring& value : typed_list(widen(f.values)))
                            SendMessageW(f.edit, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(value.c_str()));
                        SendMessageW(f.edit, CB_SELECTSTRING, static_cast<WPARAM>(-1),
                            reinterpret_cast<LPARAM>(widen(f.initial).c_str()));
                    }
                    else
                    {
                        f.edit = ui::edit(h, widen(f.initial), id);
                    }
                    if (f.kind == row_kind::folder || f.kind == row_kind::file || f.kind == row_kind::toggle)
                    {
                        f.pick = ui::button(h, f.kind == row_kind::toggle ? L"" : tr("choose"),
                            static_cast<int>(id_pick0 + static_cast<int>(i)), BS_OWNERDRAW);
                        ShowWindow(f.pick, SW_HIDE);
                    }
                    ShowWindow(f.edit, SW_HIDE);
                }
                for (size_t i = 0; i < actions.size(); ++i)
                {
                    action& a = actions[i];
                    a.button = ui::button(h, tr(a.label), static_cast<int>(id_action0 + static_cast<int>(i)),
                        BS_OWNERDRAW);
                    ShowWindow(a.button, SW_HIDE);
                }
                show_tab_controls(current_page);
                SetTimer(h, refresh_timer, 1000, nullptr);
                return 0;
            }
            case WM_SIZE:
                layout(LOWORD(lp), HIWORD(lp));
                InvalidateRect(h, nullptr, FALSE);
                return 0;
            case WM_ERASEBKGND:
                return 1;
            case WM_PAINT:
            {
                PAINTSTRUCT ps = {};
                const HDC dc0 = BeginPaint(h, &ps);
                RECT c = {};
                GetClientRect(h, &c);
                // Painted on a bitmap of its own, so that a resizing shows no flicker.
                const HDC dc = CreateCompatibleDC(dc0);
                const HBITMAP bmp = CreateCompatibleBitmap(dc0, c.right, c.bottom);
                const HGDIOBJ old = SelectObject(dc, bmp);
                paint_window(dc, h);
                BitBlt(dc0, 0, 0, c.right, c.bottom, dc, 0, 0, SRCCOPY);
                SelectObject(dc, old);
                DeleteObject(bmp);
                DeleteDC(dc);
                EndPaint(h, &ps);
                return 0;
            }
            case WM_LBUTTONDOWN:
            {
                const int x = GET_X_LPARAM(lp), y = GET_Y_LPARAM(lp);
                if (x < rail_width(h))
                {
                    for (int i : shown_tabs())
                    {
                        const RECT r = rail_item(h, i);
                        if (y >= r.top && y < r.bottom) { select_page(h, i); break; }
                    }
                    return 0;
                }
                return 0;
            }
            case WM_MOUSEWHEEL:
            {
                // A page that scrolls nothing leaves the wheel to the text it holds.
                if (page_height <= 0) break;
                scroll -= GET_WHEEL_DELTA_WPARAM(wp) * sc(h, 48) / WHEEL_DELTA;
                RECT c = {};
                GetClientRect(h, &c);
                layout(c.right, c.bottom);
                InvalidateRect(h, nullptr, FALSE);
                return 0;
            }
            case WM_VSCROLL:
            {
                SCROLLINFO info = {sizeof(info)};
                info.fMask = SIF_ALL;
                GetScrollInfo(h, SB_VERT, &info);
                const int step = static_cast<int>(info.nPage) / 8;
                switch (LOWORD(wp))
                {
                    case SB_LINEUP: scroll -= step; break;
                    case SB_LINEDOWN: scroll += step; break;
                    case SB_PAGEUP: scroll -= static_cast<int>(info.nPage); break;
                    case SB_PAGEDOWN: scroll += static_cast<int>(info.nPage); break;
                    case SB_TOP: scroll = 0; break;
                    case SB_BOTTOM: scroll = page_height; break;
                    case SB_THUMBTRACK:
                    case SB_THUMBPOSITION: scroll = info.nTrackPos; break;
                    default: return 0;
                }
                RECT c = {};
                GetClientRect(h, &c);
                layout(c.right, c.bottom);
                InvalidateRect(h, nullptr, FALSE);
                return 0;
            }
            case WM_MOUSEMOVE:
            {
                const int x = GET_X_LPARAM(lp), y = GET_Y_LPARAM(lp);
                int over = -1;
                if (x < rail_width(h))
                    for (int i : shown_tabs())
                    {
                        const RECT r = rail_item(h, i);
                        if (y >= r.top && y < r.bottom) { over = i; break; }
                    }
                if (over != hovered_page)
                {
                    hovered_page = over;
                    RECT rail = {0, 0, rail_width(h), 10000};
                    InvalidateRect(h, &rail, FALSE);
                }
                if (!tracking_mouse)
                {
                    TRACKMOUSEEVENT t = {sizeof(t), TME_LEAVE, h, 0};
                    tracking_mouse = TrackMouseEvent(&t) != FALSE;
                }
                return 0;
            }
            case WM_MOUSELEAVE:
                tracking_mouse = false;
                if (hovered_page != -1)
                {
                    hovered_page = -1;
                    RECT rail = {0, 0, rail_width(h), 10000};
                    InvalidateRect(h, &rail, FALSE);
                }
                return 0;
            case WM_CTLCOLORBTN:
            {
                // What a drawn button erases with, outside the rounded face the window paints.
                if (!card_brush) card_brush = CreateSolidBrush(color_card);
                SetBkColor(reinterpret_cast<HDC>(wp), color_card);
                return reinterpret_cast<LRESULT>(card_brush);
            }
            case WM_CTLCOLORSTATIC:
            case WM_CTLCOLOREDIT:
            {
                // The fields and the texts sit on the card of their page.
                if (!card_brush) card_brush = CreateSolidBrush(color_card);
                SetBkColor(reinterpret_cast<HDC>(wp), color_card);
                SetTextColor(reinterpret_cast<HDC>(wp), color_ink);
                return reinterpret_cast<LRESULT>(card_brush);
            }
            case WM_COMMAND:
                if (LOWORD(wp) == id_enable) admin(L"enable on");
                else if (LOWORD(wp) == id_disable) admin(L"enable off");
                else if (LOWORD(wp) == id_selftest) admin(L"selftest");
                else if (LOWORD(wp) >= id_action0 && LOWORD(wp) < id_action0 + static_cast<int>(actions.size()) &&
                         HIWORD(wp) == BN_CLICKED)
                    on_action(actions[static_cast<size_t>(LOWORD(wp) - id_action0)].label);
                // A teacher is taken when its list closes on it, never while the arrows go through a closed list.
                else if (LOWORD(wp) >= id_field0 && LOWORD(wp) < id_field0 + static_cast<int>(fields.size()) &&
                         HIWORD(wp) == CBN_CLOSEUP &&
                         std::string(fields[static_cast<size_t>(LOWORD(wp) - id_field0)].label) == "teacher_pick")
                    add_teacher(fields[static_cast<size_t>(LOWORD(wp) - id_field0)]);
                // The arrows going through the closed list leave it showing no teacher, which none was taken.
                else if (LOWORD(wp) >= id_field0 && LOWORD(wp) < id_field0 + static_cast<int>(fields.size()) &&
                         HIWORD(wp) == CBN_SELCHANGE &&
                         std::string(fields[static_cast<size_t>(LOWORD(wp) - id_field0)].label) == "teacher_pick" &&
                         !SendMessageW(reinterpret_cast<HWND>(lp), CB_GETDROPPEDSTATE, 0, 0))
                    SendMessageW(reinterpret_cast<HWND>(lp), CB_SETCURSEL, static_cast<WPARAM>(-1), 0);
                // A schema the user chose, the new one included, stays chosen while the list moves (fill_schemas()).
                else if (LOWORD(wp) >= id_field0 && LOWORD(wp) < id_field0 + static_cast<int>(fields.size()) &&
                         HIWORD(wp) == CBN_SELCHANGE &&
                         std::string(fields[static_cast<size_t>(LOWORD(wp) - id_field0)].label) == "schema")
                    schema_picked = true;
                else if (LOWORD(wp) >= id_pick0 && LOWORD(wp) < id_pick0 + static_cast<int>(fields.size()) &&
                         HIWORD(wp) == BN_CLICKED &&
                         fields[static_cast<size_t>(LOWORD(wp) - id_pick0)].kind == row_kind::toggle)
                {
                    // The switch of the row: its field holds the value the requests read.
                    field& f = fields[static_cast<size_t>(LOWORD(wp) - id_pick0)];
                    const bool on = typed_choice(f.label) != "no";
                    SetWindowTextW(f.edit, on ? L"no" : L"yes");
                    SendMessageW(f.edit, EM_SETMODIFY, TRUE, 0);
                    InvalidateRect(h, nullptr, FALSE);
                }
                else if (LOWORD(wp) >= id_pick0 && LOWORD(wp) < id_pick0 + static_cast<int>(fields.size()) &&
                         HIWORD(wp) == BN_CLICKED)
                {
                    /*
                        A folder chosen is added to what the row holds: a row that names one folder takes
                        its place, a row that names a list keeps the folders it already has.
                    */
                    field& f = fields[static_cast<size_t>(LOWORD(wp) - id_pick0)];
                    if (f.kind == row_kind::file)
                    {
                        // The file of a model taken up: the dialog of Windows, under the folder it holds.
                        wchar_t chosen[1024] = L"";
                        const std::wstring held = field_text(f.label);
                        if (held.size() < 1000) wcscpy_s(chosen, 1024, held.c_str());
                        OPENFILENAMEW open = {};
                        open.lStructSize = sizeof(open);
                        open.hwndOwner = h;
                        open.lpstrFilter = L"parameters.bin\0parameters.bin\0*.bin\0*.bin\0\0";
                        open.lpstrFile = chosen;
                        open.nMaxFile = 1024;
                        open.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
                        if (GetOpenFileNameW(&open))
                        {
                            SetWindowTextW(f.edit, chosen);
                            SendMessageW(f.edit, EM_SETMODIFY, TRUE, 0);
                        }
                        return 0;
                    }
                    const std::wstring current = field_text(f.label);
                    const std::wstring picked = ui::choose_folder(h, typed_list(current).empty()
                        ? std::wstring() : typed_list(current).front());
                    if (picked.empty()) return 0;
                    const bool one = f.single;
                    std::wstring value = picked;
                    if (!one && !current.empty())
                    {
                        value = current;
                        bool already = false;
                        for (const std::wstring& folder : typed_list(current))
                            if (_wcsicmp(folder.c_str(), picked.c_str()) == 0) already = true;
                        if (!already) value += L"; " + picked;
                    }
                    SetWindowTextW(f.edit, value.c_str());
                    SendMessageW(f.edit, EM_SETMODIFY, TRUE, 0);
                }
                return 0;
            case WM_DRAWITEM:
            {
                const DRAWITEMSTRUCT* d = reinterpret_cast<const DRAWITEMSTRUCT*>(lp);
                if (d->CtlType != ODT_BUTTON) break;
                // The button of a switch is the switch: the window paints it from the value of its row.
                if (d->CtlID >= static_cast<UINT>(id_pick0) &&
                    d->CtlID < static_cast<UINT>(id_pick0) + fields.size() &&
                    fields[d->CtlID - static_cast<UINT>(id_pick0)].kind == row_kind::toggle)
                {
                    const field& f = fields[d->CtlID - static_cast<UINT>(id_pick0)];
                    RECT where = d->rcItem;
                    HBRUSH page = CreateSolidBrush(color_card);
                    FillRect(d->hDC, &where, page);
                    DeleteObject(page);
                    paint_switch(d->hDC, h, where, typed_choice(f.label) != "no");
                    if ((d->itemState & ODS_FOCUS) != 0)
                    {
                        RECT ring = {where.left - sc(h, 3), where.top - sc(h, 3), where.right + sc(h, 3),
                            where.bottom + sc(h, 3)};
                        DrawFocusRect(d->hDC, &ring);
                    }
                    return TRUE;
                }
                /*
                    The first action of a page is the one it is there for: it carries the navy of the
                    component, the others a white face and a thin edge.  A button pressed or under the
                    mouse darkens.
                */
                // The action a page is there for: the first of its own, and the computation on the State page.
                const bool first = d->CtlID == static_cast<UINT>(id_enable) ||
                    d->CtlID == static_cast<UINT>(id_action0) ||
                    (d->CtlID > static_cast<UINT>(id_action0) &&
                     d->CtlID < static_cast<UINT>(id_action0 + static_cast<int>(actions.size())) &&
                     actions[d->CtlID - static_cast<UINT>(id_action0)].tab !=
                         actions[d->CtlID - static_cast<UINT>(id_action0) - 1].tab);
                const bool pressed = (d->itemState & ODS_SELECTED) != 0;
                const bool off = (d->itemState & ODS_DISABLED) != 0;
                COLORREF face = first ? RGB(22, 36, 79) : RGB(253, 253, 254);
                COLORREF edge = first ? RGB(22, 36, 79) : RGB(211, 215, 224);
                COLORREF ink = first ? RGB(255, 255, 255) : RGB(31, 36, 48);
                if (pressed)
                {
                    face = first ? RGB(14, 25, 58) : RGB(240, 242, 246);
                    edge = first ? RGB(14, 25, 58) : RGB(190, 196, 208);
                }
                if (off)
                {
                    face = first ? RGB(148, 157, 177) : RGB(248, 249, 251);
                    edge = RGB(219, 223, 231);
                    ink = first ? RGB(255, 255, 255) : RGB(146, 154, 169);
                }
                card(d->hDC, d->rcItem, face, edge, 7);
                const int length = GetWindowTextLengthW(d->hwndItem);
                std::wstring label(static_cast<size_t>(length) + 1, L'\0');
                label.resize(static_cast<size_t>(GetWindowTextW(d->hwndItem, &label[0], length + 1)));
                RECT where = d->rcItem;
                write(d->hDC, label, where, ink, ui::font_kind::normal,
                    DT_SINGLELINE | DT_CENTER | DT_VCENTER);
                if ((d->itemState & ODS_FOCUS) != 0)
                {
                    RECT ring = {d->rcItem.left + sc(h, 3), d->rcItem.top + sc(h, 3),
                        d->rcItem.right - sc(h, 3), d->rcItem.bottom - sc(h, 3)};
                    DrawFocusRect(d->hDC, &ring);
                }
                return TRUE;
            }
            case WM_GETMINMAXINFO:
            {
                // Under this size a page has no room for its status, its cards and its actions at once.
                MINMAXINFO* mm = reinterpret_cast<MINMAXINFO*>(lp);
                RECT want = {0, 0, sc(h, 820), sc(h, 560)};
                AdjustWindowRectEx(&want, static_cast<DWORD>(GetWindowLongPtrW(h, GWL_STYLE)), FALSE,
                    static_cast<DWORD>(GetWindowLongPtrW(h, GWL_EXSTYLE)));
                mm->ptMinTrackSize.x = want.right - want.left;
                mm->ptMinTrackSize.y = want.bottom - want.top;
                return 0;
            }
            case WM_DPICHANGED:
            {
                const RECT* r = reinterpret_cast<const RECT*>(lp);
                SetWindowPos(h, nullptr, r->left, r->top, r->right - r->left, r->bottom - r->top,
                    SWP_NOZORDER | SWP_NOACTIVATE);
                return 0;
            }
            case WM_TIMER:
                if (wp == motion_timer)
                {
                    ++phase;
                    if (current_page == tab_observation && IsWindowVisible(h))
                    {
                        const RECT area = content_rect(h);
                        RECT moving = {area.left, area.top, area.right, area.bottom};
                        InvalidateRect(h, &moving, FALSE);
                    }
                    return 0;
                }
                refresh();
                return 0;
            case WM_SHOWWINDOW:
                set_motion(h);
                return 0;
            case WM_CLOSE:
                ShowWindow(h, SW_HIDE);
                KillTimer(h, motion_timer);
                return 0;
        }
        return DefWindowProcW(h, msg, wp, lp);
    }

    void show_window(HINSTANCE instance)
    {
        if (!window)
        {
            WNDCLASSW wc = {};
            wc.lpfnWndProc = window_proc;
            wc.hInstance = instance;
            wc.hIcon = LoadIconW(instance, MAKEINTRESOURCEW(IDI_APP));
            wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
            wc.hbrBackground = nullptr;
            wc.lpszClassName = L"AlbireoTrainingWindow";
            RegisterClassW(&wc);
            window = CreateWindowExW(0, wc.lpszClassName, L"Albireo-Training",
                WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN, CW_USEDEFAULT, CW_USEDEFAULT, 1000, 700, nullptr, nullptr,
                instance, nullptr);
            // The icon of the title bar and of the list of windows.
            const HICON big = static_cast<HICON>(LoadImageW(instance, MAKEINTRESOURCEW(IDI_APP), IMAGE_ICON,
                GetSystemMetrics(SM_CXICON), GetSystemMetrics(SM_CYICON), LR_DEFAULTCOLOR));
            const HICON small_icon = static_cast<HICON>(LoadImageW(instance, MAKEINTRESOURCEW(IDI_APP), IMAGE_ICON,
                GetSystemMetrics(SM_CXSMICON), GetSystemMetrics(SM_CYSMICON), LR_DEFAULTCOLOR));
            if (big) SendMessageW(window, WM_SETICON, ICON_BIG, reinterpret_cast<LPARAM>(big));
            if (small_icon) SendMessageW(window, WM_SETICON, ICON_SMALL, reinterpret_cast<LPARAM>(small_icon));
        }
        ShowWindow(window, IsIconic(window) ? SW_RESTORE : SW_SHOW);
        SetForegroundWindow(window);
        shown.clear();
        policy_filled = false;
        refresh();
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
        std::string check, check_error;   // what the last check of the updates says (window_model::icon_view)
        std::string download;         // the version whose download waits for a connection that is not metered
        ULONGLONG fast_until = 0;     // after a check asked from the menu, the service read every second until then
    } icon;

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
            t = say("tip_installing", {{L"{v}", widen(v.version)}, {L"{s}", step}});
        }
        else if (v.state == "update_installing")
        {
            t = say("update_installing", {{L"{v}", widen(v.version)}});
        }
        else
        {
            t = tr(v.state);
        }
        if (!v.ready.empty())
            t += L"\n" + say(v.ready_automatic ? "update_ready" : "update_ready_menu", {{L"{v}", widen(v.ready)}});
        return t;
    }

    // The service as the icon tells it, an update under way while the service is away, and an update of the program,
    // which the new icon takes over.
    void read_state()
    {
        if (!icon.added)
            add_icon(icon.nid.hWnd);
        json request = json::object(), s;
        request["type"] = "status";
        // A service that answers without the state of the computation is starting: an update may still be under way.
        const bool answered = ask_service(request, s) && s.contains("compute");
        bool runs = false;
        const json progress = answered ? json() : read_update_progress(runs);
        const albireo::training::window_model::icon_view view = albireo::training::window_model::view_of_icon(
            answered ? s : json(), progress, static_cast<long long>(std::time(nullptr)), runs);
        icon.ready = view.ready;
        icon.check = view.check;
        icon.check_error = view.check_error;
        icon.download = view.download;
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

    /*
        The window of the component: the window of WinUI 3 that the installer places beside the icon
        (window\AlbireoTraining.exe), which brings back the one already open in the session, or the window of the
        icon when that one is absent, does not start, or is being replaced by an installation.
    */
    void open_window()
    {
        const std::wstring folder = widen(join_path(executable_dir(), "window"));
        const std::wstring program = folder + L"\\AlbireoTraining.exe";
        const DWORD attributes = GetFileAttributesW(program.c_str());
        // An installation under way replaces the files of that window: the icon shows its own meanwhile.
        if (attributes != INVALID_FILE_ATTRIBUTES && !(attributes & FILE_ATTRIBUTE_DIRECTORY) &&
            !installation_under_way())
        {
            std::wstring line = L"\"" + program + L"\"";
            std::vector<wchar_t> buffer(line.begin(), line.end());
            buffer.push_back(L'\0');
            STARTUPINFOW start = {};
            start.cb = sizeof(start);
            PROCESS_INFORMATION process = {};
            // The window started on a request of the user takes the foreground the icon holds.
            AllowSetForegroundWindow(ASFW_ANY);
            if (CreateProcessW(program.c_str(), buffer.data(), nullptr, nullptr, FALSE, 0, nullptr, folder.c_str(),
                    &start, &process))
            {
                CloseHandle(process.hThread);
                CloseHandle(process.hProcess);
                return;
            }
        }
        show_window(GetModuleHandleW(nullptr));
    }

    /*
        The installer of the folder of the service runs a command of the service (/service start, stop or
        restart) with the consent of an administrator, and the icon waits for it, three minutes at most; false when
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
        if (ShellExecuteExW(&info) && info.hProcess)
        {
            WaitForSingleObject(info.hProcess, 3 * 60 * 1000);
            CloseHandle(info.hProcess);
        }
        if (SUCCEEDED(com))
            CoUninitialize();
        return true;
    }

    // One command of the service at a time, from the menu of the icon.
    std::atomic<bool> service_command_running{false};

    /*
        Starts, stops or restarts the service through its manager, which the installer lets the interactive users
        do. Without that right, as with a registration made before the installer gave it, or when the service does
        not stop within half a minute, the installer of the folder of the service does it with the consent of an
        administrator, ending a service that does not stop. On a thread of its own, so that the icon answers
        meanwhile; the icon is told the outcome: 0 done or handed to the installer, 1 no installer to hand it to,
        2 a service an administrator disabled.
    */
    void control_service(const std::string& action, HWND h)
    {
        if (service_command_running.exchange(true))
            return;
        std::thread([action, h]() {
            bool done = false, disabled = false;
            const SC_HANDLE scm = OpenSCManagerW(nullptr, nullptr, SC_MANAGER_CONNECT);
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

    // Opens a link of the window About, the two it names alone.
    HRESULT CALLBACK about_callback(HWND, UINT note, WPARAM, LPARAM lp, LONG_PTR)
    {
        if (note == TDN_HYPERLINK_CLICKED && lp)
        {
            const std::wstring link = reinterpret_cast<const wchar_t*>(lp);
            if (link == widen(ALBIREO_TRAINING_WEBSITE_URL) || link == widen(ALBIREO_TRAINING_PROJECT_URL))
                ShellExecuteW(nullptr, L"open", link.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
        }
        return S_OK;
    }

    // The window About: the version, what the component does, its publisher and the repository of its sources.
    void show_about()
    {
        static bool shown = false;
        if (shown)
            return;
        shown = true;
        const std::wstring title = tr("about"), version = widen(std::string(ALBIREO_TRAINING_PRODUCT_NAME) + " " +
            ALBIREO_TRAINING_VERSION), text = tr("about_text"), website = widen(ALBIREO_TRAINING_WEBSITE_URL),
            project = widen(ALBIREO_TRAINING_PROJECT_URL);
        const std::wstring footer = widen(ALBIREO_TRAINING_COPYRIGHT) + L"\n<a href=\"" + website + L"\">" +
            website.substr(8) + L"</a>    <a href=\"" + project + L"\">" + project.substr(8) + L"</a>";
        TASKDIALOGCONFIG config = {};
        config.cbSize = sizeof(config);
        config.hInstance = GetModuleHandleW(nullptr);
        config.dwFlags = TDF_ENABLE_HYPERLINKS | TDF_ALLOW_DIALOG_CANCELLATION | TDF_USE_HICON_MAIN |
            TDF_POSITION_RELATIVE_TO_WINDOW;
        config.dwCommonButtons = TDCBF_CLOSE_BUTTON;
        config.pszWindowTitle = title.c_str();
        config.hMainIcon = static_cast<HICON>(LoadImageW(config.hInstance, MAKEINTRESOURCEW(IDI_APP), IMAGE_ICON,
            GetSystemMetrics(SM_CXICON), GetSystemMetrics(SM_CYICON), LR_DEFAULTCOLOR));
        config.pszMainInstruction = version.c_str();
        config.pszContent = text.c_str();
        config.pszFooter = footer.c_str();
        config.pfCallback = about_callback;
        TaskDialogIndirect(&config, nullptr, nullptr, nullptr);
        if (config.hMainIcon)
            DestroyIcon(config.hMainIcon);
        shown = false;
    }

    LRESULT CALLBACK tray_proc(HWND h, UINT msg, WPARAM wp, LPARAM lp)
    {
        if (msg == open_message)
        {
            open_window();
            return 0;
        }
        if (msg == service_message)
        {
            if (wp == 1)
                MessageBoxW(nullptr, tr("service_no_installer").c_str(), L"Albireo-Training", MB_ICONWARNING);
            else if (wp == 2)
                MessageBoxW(nullptr, tr("service_disabled").c_str(), L"Albireo-Training", MB_ICONWARNING);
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
                AppendMenuW(menu, MF_STRING, id_update, say("install_update", {{L"{v}", widen(offered)}}).c_str());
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
                        (L"      " + say("download_metered", {{L"{v}", widen(metered)}})).c_str());
            }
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
            else if (cmd == id_service_start) control_service("start", h);
            else if (cmd == id_service_stop) control_service("stop", h);
            else if (cmd == id_service_restart) control_service("restart", h);
            else if (cmd == id_about) show_about();
            else if (cmd == id_check)
            {
                // Any user asks: the service reads the feed once a minute at most, and the icon says the outcome.
                json q = json::object(), answer;
                q["type"] = "update_check";
                if (!ask_service(q, answer))
                {
                    MessageBoxW(nullptr, tr("no_service").c_str(), L"Albireo-Training", MB_ICONERROR);
                }
                else
                {
                    icon.fast_until = GetTickCount64() + 30000;
                    SetTimer(h, state_timer, 1000, nullptr);
                }
            }
            else if (cmd == id_check_failure && !failure.empty())
            {
                MessageBoxW(nullptr, widen(failure).c_str(), tr("update_error").c_str(), MB_ICONWARNING);
            }
            else if (cmd == id_download)
            {
                // Through the elevated copy too: no check downloads on its own while the connection is metered.
                json requests = json::array(), q = json::object();
                q["type"] = "update_download";
                q["version"] = metered;
                requests.push_back(q);
                elevated(requests);
            }
            else if (cmd == id_update)
            {
                // Through the elevated copy, which shows the request and sends it once confirmed: the service
                // installs the version named, if it is the one staged.
                json requests = json::array(), q = json::object();
                q["type"] = "update_apply";
                q["version"] = offered;
                requests.push_back(q);
                elevated(requests);
            }
            return 0;
        }
        return DefWindowProcW(h, msg, wp, lp);
    }

    // Copies a secret to the clipboard, kept out of the history of the clipboard, of its synchronization with the
    // cloud and of the programs that watch it; false when it could not be copied.
    bool to_clipboard(const std::string& value)
    {
        const std::wstring w = widen(value);
        if (!OpenClipboard(nullptr))
            return false;
        EmptyClipboard();
        bool copied = false;
        HGLOBAL g = GlobalAlloc(GMEM_MOVEABLE, (w.size() + 1) * sizeof(wchar_t));
        if (g)
        {
            void* p = GlobalLock(g);
            std::memcpy(p, w.c_str(), (w.size() + 1) * sizeof(wchar_t));
            GlobalUnlock(g);
            copied = SetClipboardData(CF_UNICODETEXT, g) != nullptr;
            if (!copied)
                GlobalFree(g);
        }
        const auto mark = [](const wchar_t* format) {
            const UINT id = RegisterClipboardFormatW(format);
            HGLOBAL d = id ? GlobalAlloc(GMEM_MOVEABLE, sizeof(DWORD)) : nullptr;
            if (!d)
                return;
            *static_cast<DWORD*>(GlobalLock(d)) = 0;
            GlobalUnlock(d);
            if (!SetClipboardData(id, d))
                GlobalFree(d);
        };
        if (copied)
        {
            mark(L"ExcludeClipboardContentFromMonitorProcessing");
            mark(L"CanIncludeInClipboardHistory");
            mark(L"CanUploadToCloudClipboard");
        }
        CloseClipboard();
        return copied;
    }

    // The button of the window that makes each request, which the confirmation names.
    /*
        The requests the window sends through the elevated copy, the label of their button and the members each
        one carries besides its type, and no other: what the confirmation shows is all that is sent, a request
        whose button never sends a member, as "force", being refused.
    */
    struct request_form
    {
        const char* label;
        std::set<std::string> members;
    };

    const request_form* form_of(const std::string& type)
    {
        static const std::map<std::string, request_form> forms = {
            {"policy", {"save_policy", {"fields", "read"}}}, {"master_create", {"create", {"master"}}},
            {"master_accept", {"assign", {"key"}}}, {"master_exclude", {"exclude", {"key"}}},
            {"master_readmit", {"readmit", {"identity"}}}, {"master_pause", {"pause", {"session"}}},
            {"master_resume", {"resume", {"session"}}}, {"master_become", {"lead", {}}},
            {"master_version", {"new_version", {"session", "master"}}},
            {"master_assign", {"assign", {"identity", "session"}}}, {"master_destroy", {"destroy_schema", {"session"}}},
            {"master_teacher", {"assign_teacher", {"key", "rank"}}},
            {"master_pin", {"follow", {"fingerprint"}}}, {"student_computer", {"save_computer", {"name", "available"}}},
            {"update_apply", {"apply_update", {"version"}}}, {"update_download", {"download_update", {"version"}}},
            {"master_key", {"show_key", {}}},
            {"master_dissolve", {"dissolve", {"session"}}}, {"master_export", {"export", {"folder", "session"}}},
            {"master_purge", {"purge", {"session"}}}, {"student_join", {"join", {"student"}}},
            {"student_leave", {"leave", {}}},
            {"inventory", {"inventory", {}}}, {"relay", {"save", {"settings"}}},
            {"distillation_start", {"generate", {"teachers", "settings", "data_folder"}}},
            {"distillation_stop", {"stop_generation", {}}}, {"distillation_clear", {"clear_generation", {}}},
        };
        const auto it = forms.find(type);
        return it == forms.end() ? nullptr : &it->second;
    }

    const char* label_of(const std::string& type)
    {
        const request_form* form = form_of(type);
        return form ? form->label : nullptr;
    }

    // Whether a request carries the members of its form alone, a subscription asked without any setting and the
    // settings of a relay its address and its grant alone.
    bool in_form(const json& q)
    {
        const request_form* form = form_of(q["type"].as_string());
        if (!form)
            return false;
        for (const auto& kv : q.items())
            if (kv.first != "type" && !form->members.count(kv.first))
                return false;
        if (q.contains("student") && !(q["student"].is_object() && q["student"].size() == 0))
            return false;
        if (q.contains("settings") && q["type"].as_string() == "relay")
            for (const auto& kv : q["settings"].items())
                if (kv.first != "url" && kv.first != "grant")
                    return false;
        return true;
    }

    int run_requests(const std::wstring& name)
    {
        // The pipe the window named: its prefix and 32 hexadecimal digits.
        const std::wstring prefix = L"\\\\.\\pipe\\albireo-training-elevated-";
        if (name.size() != prefix.size() + 32 || name.compare(0, prefix.size(), prefix) != 0 ||
                name.find_first_not_of(L"0123456789abcdef", prefix.size()) != std::wstring::npos)
            return 2;
        HANDLE pipe = CreateFileW(name.c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING,
            SECURITY_SQOS_PRESENT | SECURITY_IDENTIFICATION, nullptr);
        if (pipe == INVALID_HANDLE_VALUE)
            return 2;
        std::string payload;
        char buffer[65536];
        DWORD n = 0;
        while (payload.size() < (1u << 20) && ReadFile(pipe, buffer, sizeof(buffer), &n, nullptr) && n > 0)
            payload.append(buffer, n);
        CloseHandle(pipe);
        const json requests = json::parse_or_null(payload);
        // One request of a button, or the acceptances of the requests a master keeps.
        if (!requests.is_array() || requests.size() == 0 || requests.size() > 64)
            return 2;
        /*
            The computers the requests name, by their keys or their identities, as the service lists them to this
            administrator: what the confirmation shows of them comes from there, never from the window that wrote
            the requests. A computer the service no longer lists is refused.
        */
        json listing;
        for (const json& q : requests.elements())
        {
            const std::string type = q["type"].as_string();
            if (listing.is_null() && (type == "master_accept" || type == "master_exclude" || type == "master_readmit" ||
                    type == "master_assign" || type == "master_teacher" || q.contains("session")))
            {
                json status = json::object();
                status["type"] = "status";
                if (!ask_service(status, listing))
                {
                    MessageBoxW(nullptr, tr("no_service").c_str(), L"Albireo-Training", MB_ICONERROR);
                    return 1;
                }
            }
        }
        const json& read = listing;
        const json& roles = read["roles"];
        const auto listed = [&roles](const json& q) -> const json* {
            if (q["type"].as_string() == "master_readmit")
            {
                for (const json& k : roles["students"].elements())
                    if (k["excluded"].as_bool(false) && k["identity"].as_string() == q["identity"].as_string())
                        return &k;
                return nullptr;
            }
            // A computer assigned to a schema: one the pool knows, or one whose request waits in a session of it.
            if (q["type"].as_string() == "master_assign")
            {
                for (const json& k : roles["students"].elements())
                    if (!k["excluded"].as_bool(false) && k["identity"].as_string() == q["identity"].as_string())
                        return &k;
                for (const json& s : roles["schemas"].elements())
                    for (const json& p : s["pending"].elements())
                        if (p["identity"].as_string() == q["identity"].as_string())
                            return &p;
                return nullptr;
            }
            const std::string key = q["key"].as_string();
            for (const json& s : roles["schemas"].elements())
                for (const char* list : {"pending", "pool"})
                    for (const json& p : s[list].elements())
                        if (!key.empty() && p["key"].as_string() == key)
                            return &p;
            return nullptr;
        };
        // The schema a request names by its session, as the service lists it.
        const auto schema_named = [&roles](const json& q) -> std::string {
            for (const json& s : roles["schemas"].elements())
                if (s["session"].as_string() == q["session"].as_string())
                    return s["schema"].as_string() + ", " +
                        narrow(say("schema_version", {{L"{n}", std::to_wstring(s["version"].as_int(1))}})) + ", " +
                        s["session"].as_string().substr(0, 8) +
                        (s["destroyed"].as_bool(false) ? ", " + narrow(tr("schema_destroyed")) : std::string());
            return std::string();
        };
        std::wstring summary;
        for (const json& q : requests.elements())
        {
            const std::string type = q["type"].as_string();
            if (!q.is_object() || !in_form(q) || (requests.size() > 1 && type != "master_accept"))
                return 2;
            summary += L"\r\n\r\n" + tr(label_of(type));
            // What the request carries, and what a grant names.
            json shown_values = json::object();
            if (type == "policy")
                shown_values = q["fields"];
            else if (type == "master_create" || type == "master_version")
                shown_values = q["master"];
            else if (type == "master_pin")
                shown_values["master_fingerprint"] = q["fingerprint"].as_string();
            else if (type == "master_accept" || type == "master_exclude" || type == "master_readmit" ||
                     type == "master_assign" || type == "master_teacher")
            {
                const json* who = listed(q);
                if (who == nullptr)
                {
                    MessageBoxW(nullptr, tr("student_gone").c_str(), L"Albireo-Training", MB_ICONERROR);
                    return 1;
                }
                shown_values["name"] = (*who)["name"].as_string();
                shown_values["identity"] = (*who)["identity"].as_string();
                if (type != "master_readmit" && type != "master_assign")
                    shown_values["key"] = q["key"].as_string();
                // The teacher by its rank in the list of the schema of the member, from 1, or the draw.
                if (type == "master_teacher")
                    shown_values["teacher"] = q["rank"].as_int(-1) < 0 ? narrow(tr("teacher_draw")) :
                        std::to_string(q["rank"].as_int(0) + 1);
            }
            // The schema a request acts on, which the service has to list, beside what the request shows besides.
            if (q.contains("session"))
            {
                const std::string named = schema_named(q);
                if (named.empty())
                {
                    MessageBoxW(nullptr, tr("schema_gone").c_str(), L"Albireo-Training", MB_ICONERROR);
                    return 1;
                }
                shown_values["schema"] = named;
            }
            if (type == "update_apply" || type == "update_download")
                shown_values["version"] = q["version"].as_string();
            else if (type == "student_computer")
            {
                shown_values["name"] = q["name"].as_string();
                shown_values["available"] = q["available"].as_bool(true);
            }
            else if (type == "relay")
            {
                shown_values["url"] = q["settings"]["url"].as_string();
                const std::string grant = q["settings"]["grant"].as_string();
                if (grant.empty())
                    shown_values["grant"] = "-";
                else
                {
                    // What the grant holds, read without its signature, which the relay checks.
                    try
                    {
                        const relay_grant g = read_grant(grant);
                        shown_values["grant"] = g.name + ", installation " + g.installation + ", relay " + g.relay +
                            ", until " + iso_time(g.expires);
                    }
                    catch (const std::exception&)
                    {
                        shown_values["grant"] = "(not a grant)";
                    }
                }
            }
            else if (type == "master_export")
                shown_values["folder"] = q["folder"].as_string();
            else if (type == "distillation_start")
            {
                shown_values["teachers"] = q["teachers"];
                shown_values["settings"] = q["settings"];
                if (q.contains("data_folder"))
                    shown_values["data_folder"] = q["data_folder"];
            }
            for (const auto& kv : shown_values.items())
                summary += L"\r\n  " + widen(kv.first) + L": " +
                    widen(kv.second.is_string() ? kv.second.as_string() : kv.second.dump());
        }
        if (MessageBoxW(nullptr, (tr("confirm") + summary).c_str(), L"Albireo-Training",
                MB_OKCANCEL | MB_ICONQUESTION | MB_DEFBUTTON2) != IDOK)
            return 1;
        std::wstring message;
        int code = 0;
        for (json q : requests.elements())
        {
            if (q["type"].as_string() == "policy")
            {
                // The fields of the window over the current policy, which an administrator reads whole.
                json status = json::object(), current, request = json::object();
                status["type"] = "status";
                if (!ask_service(status, current))
                {
                    MessageBoxW(nullptr, tr("no_service").c_str(), L"Albireo-Training", MB_ICONERROR);
                    return 1;
                }
                // Without the current policy, read whole by this administrator, nothing is saved; nor over a policy
                // that changed since the window read it, which the window shows again.
                if (!current["policy"].is_object() || !current["policy"]["included_folders"].is_array())
                {
                    MessageBoxW(nullptr, tr("no_service").c_str(), L"Albireo-Training", MB_ICONERROR);
                    return 1;
                }
                // The window read the whole policy when it sends the folders, and the form the service gives the
                // accounts of other users otherwise: the same form is fingerprinted here.
                const json& whole = current["policy"];
                const json read = q["fields"].contains("included_folders") ? whole : policy_seen_by_accounts(whole);
                if (q["read"].as_string() != sha256_hex(read.dump()))
                {
                    MessageBoxW(nullptr, tr("policy_changed").c_str(), L"Albireo-Training", MB_ICONERROR);
                    return 1;
                }
                json policy = current["policy"];
                for (const auto& kv : q["fields"].items())
                    policy[kv.first] = kv.second;
                if (policy["import_folder"].as_string().empty())
                    policy.erase("import_folder");
                request["type"] = "policy";
                request["policy"] = policy;
                q = request;
            }
            json reply;
            if (!ask_service(q, reply))
            {
                MessageBoxW(nullptr, tr("no_service").c_str(), L"Albireo-Training", MB_ICONERROR);
                return 1;
            }
            if (reply.contains("error") && reply["force_possible"].as_bool(false) &&
                    MessageBoxW(nullptr, (widen(reply["error"].as_string()) + L"\r\n\r\n" + tr("force")).c_str(),
                        L"Albireo-Training", MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2) == IDYES)
            {
                q["force"] = true;
                if (!ask_service(q, reply))
                {
                    MessageBoxW(nullptr, tr("no_service").c_str(), L"Albireo-Training", MB_ICONERROR);
                    return 1;
                }
            }
            if (reply.contains("error"))
            {
                message += widen(reply["error"].as_string()) + L"\r\n";
                code = 1;
            }
            else if (reply.contains("fingerprint") && !reply["fingerprint"].as_string().empty())
            {
                // The fingerprint of the identity just drawn: what every student of this infrastructure
                // pins, and what the master publishes beside its component.
                const std::string named = reply["fingerprint"].as_string();
                message += to_clipboard(named) ? tr("key_copied") + L"\r\n" :
                    tr("key_not_copied") + L"\r\n" + widen(named) + L"\r\n";
            }
        }
        MessageBoxW(nullptr, (message.empty() ? tr("done") : message).c_str(), L"Albireo-Training",
            code ? MB_ICONERROR : MB_ICONINFORMATION);
        return code;
    }

    int run_admin(const std::wstring& what)
    {
        if (what.compare(0, 6, L"-pipe ") == 0)
            return run_requests(what.substr(6));
        json request = json::object(), reply;
        if (what == L"enable on" || what == L"enable off")
        {
            request["type"] = "enable";
            request["on"] = what == L"enable on";
        }
        else if (what == L"selftest")
        {
            request["type"] = "selftest";
        }
        else
        {
            return 2;
        }
        if (!ask_service(request, reply))
        {
            MessageBoxW(nullptr, tr("no_service").c_str(), L"Albireo-Training", MB_ICONERROR);
            return 1;
        }
        if (what == L"selftest")
            MessageBoxW(nullptr, widen(reply.dump()).c_str(), L"Albireo-Training", MB_ICONINFORMATION);
        return reply.contains("error") ? 1 : 0;
    }
}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR command_line, int)
{
    SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32 | LOAD_LIBRARY_SEARCH_APPLICATION_DIR);
    const std::wstring args = command_line ? command_line : L"";
    if (args.compare(0, 8, L"--admin ") == 0)
        return run_admin(args.substr(8));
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
            return 0;
        }
    }
    else if (single == nullptr || GetLastError() == ERROR_ALREADY_EXISTS)
    {
        /*
            The icon is already at work in this session: it shows its window where this start asks for it,
            so that the installer and a start by hand reach the window of the instance that holds the icon.
            A mutex that cannot be taken says the same: one icon to a session, whatever its rights. The
            instance at work takes its mutex before it creates its window, so the window is waited for.
        */
        if (single != nullptr) CloseHandle(single);
        for (int wait = 0; open && wait < 30; ++wait)
        {
            const HWND running = find_tray();
            if (running != nullptr)
            {
                AllowSetForegroundWindow(ASFW_ANY);
                PostMessageW(running, open_message, 0, 0);
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        return 0;
    }
    ui::init();
    albireo::set_ui_language(language_code());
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
    read_state();
    SetTimer(tray, state_timer, state_ms, nullptr);
    std::thread a(agent);
    // The window opens from the loop of messages, which answers the service while it fills.
    if (open)
        PostMessageW(tray, open_message, 0, 0);
    MSG msg;
    while (GetMessageW(&msg, nullptr, 0, 0) > 0)
    {
        // The keyboard goes through the pages: the tabulation moves from one control to the next, the
        // space turns a switch over and presses a button.
        if (window != nullptr && IsDialogMessageW(window, &msg)) continue;
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    ending = true;
    a.join();
    Shell_NotifyIconW(NIM_DELETE, &icon.nid);
    if (single)
    {
        ReleaseMutex(single);
        CloseHandle(single);
    }
    return 0;
}
