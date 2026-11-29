// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    albireo-training: the icon of the component in the notification area, its window and the agent of
    the session.
        albireo-training                 the icon, started in every session by the Run key
        albireo-training --admin <what>  an elevated action sent to the service: "enable on",
                                         "enable off" or "selftest"; started by the window through
                                         the elevation prompt of Windows
    The agent reports to the service, every 500 ms, the age of the last input of the session
    (GetLastInputInfo) and whether a program runs in full screen or a presentation is shown
    (SHQueryUserNotificationState). Closing the icon ends the agent: the service then counts the
    session as active and computes nothing while it stays open.
    The window shows the tabs State, Workspace, Resources and Role in the language of Windows among
    English, French, German, Italian and Spanish, refreshed every second while it is visible, a text
    being replaced only when it changes.
*/
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <commctrl.h>
#include <shellapi.h>
#include <array>
#include <atomic>
#include <map>
#include <string>
#include <thread>
#include "../../albireo/common/json.h"
#include "../../albireo/common/platform.h"
#include "../common/version.h"
#include "service_pipe.h"
#include "../core/channel.h"

using namespace albireo;
using namespace albireo::training;

namespace
{
    const UINT tray_message = WM_APP + 1;
    const UINT_PTR refresh_timer = 1;
    enum { id_open = 100, id_quit, id_tab, id_text, id_enable, id_disable, id_selftest };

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
        static const std::map<std::string, std::array<const char*, 5>> texts = {
            {"open", {"Open Albireo-Training", "Ouvrir Albireo-Training", "Albireo-Training \xC3\xB6" "ffnen",
                      "Apri Albireo-Training", "Abrir Albireo-Training"}},
            {"quit", {"Quit (no computation while this session stays open)",
                      "Quitter (aucun calcul tant que cette session reste ouverte)",
                      "Beenden (keine Berechnung, solange diese Sitzung ge\xC3\xB6" "ffnet bleibt)",
                      "Esci (nessun calcolo finch\xC3\xA9 questa sessione resta aperta)",
                      "Salir (ning\xC3\xBAn c\xC3\xA1lculo mientras esta sesi\xC3\xB3n siga abierta)"}},
            {"tab_state", {"State", "\xC3\x89tat", "Status", "Stato", "Estado"}},
            {"tab_workspace", {"Workspace", "Espace de travail", "Arbeitsbereich", "Spazio di lavoro",
                               "Espacio de trabajo"}},
            {"tab_resources", {"Resources", "Ressources", "Ressourcen", "Risorse", "Recursos"}},
            {"tab_role", {"Role", "R\xC3\xB4le", "Rolle", "Ruolo", "Rol"}},
            {"enable", {"Turn on", "Activer", "Einschalten", "Attiva", "Activar"}},
            {"disable", {"Turn off", "D\xC3\xA9sactiver", "Ausschalten", "Disattiva", "Desactivar"}},
            {"selftest", {"Check the confinement", "V\xC3\xA9rifier le confinement", "Isolierung pr\xC3\xBC" "fen",
                          "Verifica l'isolamento", "Comprobar el aislamiento"}},
            {"no_service", {"The service AlbireoTraining does not answer.",
                            "Le service AlbireoTraining ne r\xC3\xA9pond pas.",
                            "Der Dienst AlbireoTraining antwortet nicht.",
                            "Il servizio AlbireoTraining non risponde.",
                            "El servicio AlbireoTraining no responde."}},
            {"computing", {"Computing", "Calcul en cours", "Berechnung l\xC3\xA4uft", "Calcolo in corso",
                           "Calculando"}},
            {"paused", {"Paused", "En pause", "Pausiert", "In pausa", "En pausa"}},
            {"disabled", {"Turned off", "D\xC3\xA9sactiv\xC3\xA9", "Ausgeschaltet", "Disattivato",
                          "Desactivado"}},
            {"waiting", {"Waiting for every condition to hold", "En attente de toutes les conditions",
                         "Warten, bis alle Bedingungen erf\xC3\xBCllt sind", "In attesa di tutte le condizioni",
                         "Esperando que se cumplan todas las condiciones"}},
            {"reasons", {"Reasons", "Raisons", "Gr\xC3\xBCnde", "Motivi", "Motivos"}},
            {"user_active", {"Activity of a user", "Activit\xC3\xA9 d'un utilisateur",
                             "Aktivit\xC3\xA4t eines Benutzers",
                             "Attivit\xC3\xA0 di un utente", "Actividad de un usuario"}},
            {"busy_display", {"Full screen or presentation", "Plein \xC3\xA9" "cran ou pr\xC3\xA9sentation",
                              "Vollbild oder Pr\xC3\xA4sentation", "Schermo intero o presentazione",
                              "Pantalla completa o presentaci\xC3\xB3n"}},
            {"on_battery", {"On battery", "Sur batterie", "Akkubetrieb", "A batteria", "Con bater\xC3\xAD" "a"}},
            {"battery_saver", {"Battery saver", "\xC3\x89" "conomiseur de batterie", "Energiesparmodus",
                               "Risparmio batteria", "Ahorro de bater\xC3\xAD" "a"}},
            {"albireo_busy", {"Albireo is answering", "Albireo r\xC3\xA9pond", "Albireo antwortet",
                              "Albireo sta rispondendo", "Albireo est\xC3\xA1 respondiendo"}},
            {"other_programs", {"Other programs use the processor", "D'autres programmes occupent le processeur",
                                "Andere Programme nutzen den Prozessor", "Altri programmi usano il processore",
                                "Otros programas usan el procesador"}},
            {"memory", {"Memory is short", "M\xC3\xA9moire insuffisante", "Zu wenig Arbeitsspeicher",
                        "Memoria insufficiente", "Memoria insuficiente"}},
            {"gpu_heat", {"Graphics card near its limit", "Carte graphique proche de sa limite",
                          "Grafikkarte nahe ihrer Grenze", "Scheda grafica vicina al limite",
                          "Tarjeta gr\xC3\xA1" "fica cerca de su l\xC3\xADmite"}},
            {"cpu_heat", {"Processor too hot", "Processeur trop chaud", "Prozessor zu hei\xC3\x9F",
                          "Processore troppo caldo", "Procesador demasiado caliente"}},
            {"rest", {"Rest after a long computation", "Repos apr\xC3\xA8s un long calcul",
                      "Pause nach langer Berechnung", "Riposo dopo un lungo calcolo",
                      "Descanso tras un c\xC3\xA1lculo largo"}},
            {"disk_reserve", {"Disk reserve reached", "R\xC3\xA9serve du disque atteinte",
                              "Datentr\xC3\xA4gerreserve erreicht", "Riserva del disco raggiunta",
                              "Reserva del disco alcanzada"}},
            {"schedule", {"Outside the schedule", "Hors des plages horaires", "Au\xC3\x9F" "erhalb der Zeitfenster",
                          "Fuori dalle fasce orarie", "Fuera del horario"}},
            {"cap", {"Processor cap", "Plafond du processeur", "Prozessorgrenze", "Limite del processore",
                     "L\xC3\xADmite del procesador"}},
            {"folder", {"Folder", "Dossier", "Ordner", "Cartella", "Carpeta"}},
            {"budget", {"Budget", "Budget", "Budget", "Budget", "Presupuesto"}},
            {"reserve", {"Free space kept", "Espace libre r\xC3\xA9serv\xC3\xA9", "Freier Speicher als Reserve",
                         "Spazio libero riservato", "Espacio libre reservado"}},
            {"role_none", {"Role: none. The roles of master and student come with release R2.",
                           "R\xC3\xB4le : aucun. Les r\xC3\xB4les de ma\xC3\xAEtre et d'\xC3\xA9l\xC3\xA8ve "
                           "arrivent avec la R2.",
                           "Rolle: keine. Die Rollen Master und Sch\xC3\xBCler kommen mit Release R2.",
                           "Ruolo: nessuno. I ruoli di master e studente arrivano con la release R2.",
                           "Rol: ninguno. Los roles de maestro y alumno llegan con la versi\xC3\xB3n R2."}},
        };
        const auto it = texts.find(key);
        if (it == texts.end()) return widen(key);
        return widen(it->second[static_cast<size_t>(language())]);
    }

    // ------------------------------------------------------------------------------------------
    // The service.

    bool ask_service(const json& request, json& reply)
    {
        HANDLE pipe = win::open_service_pipe(L"\\\\.\\pipe\\albireo-training", GENERIC_READ | GENERIC_WRITE);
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

    HWND window = nullptr, tabs = nullptr, text = nullptr, enable_button = nullptr, disable_button = nullptr,
         selftest_button = nullptr;
    std::wstring shown;

    std::wstring number(double v, const char* unit)
    {
        if (v < 0) return L"-";
        wchar_t b[64];
        swprintf(b, 64, L"%.1f %S", v, unit);
        return b;
    }

    std::wstring tab_text(int tab, const json& s)
    {
        std::wstring t;
        if (!s.is_object() || !s.contains("compute")) return tr("no_service");
        if (tab == 0)
        {
            t = s["compute"].as_bool() ? tr("computing") : (s["enabled"].as_bool() ? tr("paused") : tr("disabled"));
            t += L"\r\n\r\n";
            const json& reasons = s["reasons"];
            if (!s["compute"].as_bool())
            {
                if (reasons.size() == 0) t += tr("waiting") + L"\r\n";
                else
                {
                    t += tr("reasons") + L":\r\n";
                    for (const json& r : reasons.elements()) t += L"  - " + tr(r.as_string()) + L"\r\n";
                }
            }
            const json& r = s["readings"];
            t += L"\r\n" + tr("cap") + L": " + std::to_wstring(s["cpu_cap"].as_int()) + L" %\r\n";
            t += L"CPU: " + number(r["cpu_celsius"].as_double(-1), "C") + L"   GPU: " +
                 number(r["gpu_celsius"].as_double(-1), "C") + L"\r\n";
            t += L"Memory: " + number(r["memory_available"].as_double(-1) * 100, "%") + L"\r\n";
        }
        else if (tab == 1)
        {
            t = tr("folder") + L": " + widen(s["workspace"].as_string()) + L"\r\n";
            t += tr("budget") + L": " + number(s["budget"].as_double() / (1 << 30), "GiB") + L"\r\n";
            t += tr("reserve") + L": " + number(s["reserve"].as_double() / (1 << 30), "GiB") + L"\r\n";
        }
        else if (tab == 2)
        {
            for (const auto& kv : s["resources"].items())
                t += widen(kv.first) + L": " + widen(kv.second.dump()) + L"\r\n";
        }
        else
        {
            t = tr("role_none");
        }
        return t;
    }

    void refresh()
    {
        if (!window || !IsWindowVisible(window)) return;
        json s, request = json::object();
        request["type"] = "status";
        if (!ask_service(request, s)) s = json();
        const std::wstring t = tab_text(TabCtrl_GetCurSel(tabs), s);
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

    LRESULT CALLBACK window_proc(HWND h, UINT msg, WPARAM wp, LPARAM lp)
    {
        switch (msg)
        {
            case WM_CREATE:
            {
                tabs = CreateWindowExW(0, WC_TABCONTROLW, L"", WS_CHILD | WS_VISIBLE | WS_CLIPSIBLINGS, 0, 0, 0, 0, h,
                    reinterpret_cast<HMENU>(id_tab), nullptr, nullptr);
                const char* names[] = {"tab_state", "tab_workspace", "tab_resources", "tab_role"};
                for (int i = 0; i < 4; ++i)
                {
                    std::wstring n = tr(names[i]);
                    TCITEMW item = {};
                    item.mask = TCIF_TEXT;
                    item.pszText = &n[0];
                    SendMessageW(tabs, TCM_INSERTITEMW, i, reinterpret_cast<LPARAM>(&item));
                }
                text = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"",
                    WS_CHILD | WS_VISIBLE | WS_VSCROLL | ES_MULTILINE | ES_READONLY, 0, 0, 0, 0, h,
                    reinterpret_cast<HMENU>(id_text), nullptr, nullptr);
                enable_button = CreateWindowExW(0, L"BUTTON", tr("enable").c_str(), WS_CHILD | WS_VISIBLE, 0, 0, 0, 0,
                    h, reinterpret_cast<HMENU>(id_enable), nullptr, nullptr);
                disable_button = CreateWindowExW(0, L"BUTTON", tr("disable").c_str(), WS_CHILD | WS_VISIBLE, 0, 0, 0,
                    0, h, reinterpret_cast<HMENU>(id_disable), nullptr, nullptr);
                selftest_button = CreateWindowExW(0, L"BUTTON", tr("selftest").c_str(), WS_CHILD | WS_VISIBLE, 0, 0,
                    0, 0, h, reinterpret_cast<HMENU>(id_selftest), nullptr, nullptr);
                for (HWND c : {tabs, text, enable_button, disable_button, selftest_button})
                    SendMessageW(c, WM_SETFONT, reinterpret_cast<WPARAM>(GetStockObject(DEFAULT_GUI_FONT)), TRUE);
                SetTimer(h, refresh_timer, 1000, nullptr);
                return 0;
            }
            case WM_SIZE:
            {
                const int w = LOWORD(lp), hh = HIWORD(lp);
                MoveWindow(tabs, 8, 8, w - 16, hh - 56, TRUE);
                RECT r = {8, 8, w - 8, hh - 48};
                TabCtrl_AdjustRect(tabs, FALSE, &r);
                MoveWindow(text, r.left, r.top, r.right - r.left, r.bottom - r.top, TRUE);
                MoveWindow(enable_button, 8, hh - 40, 120, 30, TRUE);
                MoveWindow(disable_button, 136, hh - 40, 120, 30, TRUE);
                MoveWindow(selftest_button, 264, hh - 40, 200, 30, TRUE);
                return 0;
            }
            case WM_NOTIFY:
                if (reinterpret_cast<NMHDR*>(lp)->code == TCN_SELCHANGE)
                {
                    shown.clear();
                    refresh();
                }
                return 0;
            case WM_COMMAND:
                if (LOWORD(wp) == id_enable) admin(L"enable on");
                else if (LOWORD(wp) == id_disable) admin(L"enable off");
                else if (LOWORD(wp) == id_selftest) admin(L"selftest");
                return 0;
            case WM_TIMER:
                refresh();
                return 0;
            case WM_CLOSE:
                ShowWindow(h, SW_HIDE);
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
            wc.hIcon = LoadIconW(nullptr, IDI_APPLICATION);
            wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
            wc.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_BTNFACE + 1);
            wc.lpszClassName = L"AlbireoTrainingWindow";
            RegisterClassW(&wc);
            window = CreateWindowExW(0, wc.lpszClassName, L"Albireo-Training", WS_OVERLAPPEDWINDOW, CW_USEDEFAULT,
                CW_USEDEFAULT, 720, 520, nullptr, nullptr, instance, nullptr);
        }
        ShowWindow(window, SW_SHOW);
        SetForegroundWindow(window);
        shown.clear();
        refresh();
    }

    LRESULT CALLBACK tray_proc(HWND h, UINT msg, WPARAM wp, LPARAM lp)
    {
        if (msg == tray_message && (LOWORD(lp) == WM_RBUTTONUP || LOWORD(lp) == WM_LBUTTONDBLCLK))
        {
            if (LOWORD(lp) == WM_LBUTTONDBLCLK)
            {
                show_window(GetModuleHandleW(nullptr));
                return 0;
            }
            HMENU menu = CreatePopupMenu();
            AppendMenuW(menu, MF_STRING, id_open, tr("open").c_str());
            AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
            AppendMenuW(menu, MF_STRING, id_quit, tr("quit").c_str());
            POINT p;
            GetCursorPos(&p);
            SetForegroundWindow(h);
            const UINT cmd = TrackPopupMenu(menu, TPM_RETURNCMD | TPM_RIGHTBUTTON, p.x, p.y, 0, h, nullptr);
            DestroyMenu(menu);
            if (cmd == id_open) show_window(GetModuleHandleW(nullptr));
            else if (cmd == id_quit) PostQuitMessage(0);
            return 0;
        }
        return DefWindowProcW(h, msg, wp, lp);
    }

    int run_admin(const std::wstring& what)
    {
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
    HANDLE single = CreateMutexW(nullptr, TRUE, L"Local\\AlbireoTrainingTray");
    if (GetLastError() == ERROR_ALREADY_EXISTS) return 0;
    INITCOMMONCONTROLSEX icc = {sizeof(icc), ICC_TAB_CLASSES};
    InitCommonControlsEx(&icc);
    WNDCLASSW wc = {};
    wc.lpfnWndProc = tray_proc;
    wc.hInstance = instance;
    wc.lpszClassName = L"AlbireoTrainingTray";
    RegisterClassW(&wc);
    HWND tray = CreateWindowExW(0, wc.lpszClassName, L"", 0, 0, 0, 0, 0, HWND_MESSAGE, nullptr, instance, nullptr);
    NOTIFYICONDATAW icon = {};
    icon.cbSize = sizeof(icon);
    icon.hWnd = tray;
    icon.uID = 1;
    icon.uFlags = NIF_ICON | NIF_MESSAGE | NIF_TIP;
    icon.uCallbackMessage = tray_message;
    icon.hIcon = LoadIconW(nullptr, IDI_APPLICATION);
    wcscpy_s(icon.szTip, L"Albireo-Training");
    Shell_NotifyIconW(NIM_ADD, &icon);
    std::thread a(agent);
    MSG msg;
    while (GetMessageW(&msg, nullptr, 0, 0) > 0)
    {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    ending = true;
    a.join();
    Shell_NotifyIconW(NIM_DELETE, &icon);
    if (single) CloseHandle(single);
    return 0;
}
