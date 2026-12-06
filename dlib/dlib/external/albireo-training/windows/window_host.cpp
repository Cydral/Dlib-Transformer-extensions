// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "window_host.h"

#include <objbase.h>
#include <dwmapi.h>
#include <shellapi.h>
#include <shlobj.h>
#include <shobjidl.h>
#include <sddl.h>
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <set>
#include <thread>
#include <vector>
#include "WebView2.h"
#include "../../albireo/common/json.h"
#include "../../albireo/common/platform.h"
#include "../../albireo/host/crypto.h"
#include "../../albireo/windows/pe_version.h"
#include "../common/version.h"
#include "../core/keys.h"
#include "../core/staged.h"
#include "model/layout.h"
#include "model/lists.h"
#include "model/requests.h"
#include "model/texts.h"
#include "model/view.h"
#include "resource.h"
#include "service_ask.h"
#include "service_pipe.h"

namespace albireo
{
namespace training
{
namespace window_host
{
    namespace
    {
        namespace wm = window_model;

        const wchar_t* const user_class = L"AlbireoTrainingWindow";
        // The page is served under this name, which resolves nowhere else (RFC 2606).
        const wchar_t* const host_name = L"albireo-training.example";
        const char* const page_origin = "https://albireo-training.example/";
        // What the threads of the window hand to its thread: a new status, a message for the page, and the end of
        // a window whose program an update replaced.
        const UINT status_message = WM_APP + 20;
        const UINT page_message = WM_APP + 21;
        const UINT replace_message = WM_APP + 22;
        // A message of the page whose answer opens a dialog of Windows, handled after the event of WebView2 that
        // brought it: WebView2 takes no nested loop of messages in its events.
        const UINT dialog_message = WM_APP + 23;
        // WebView2 starts again once after its browser ended, outside the event that said so.
        const UINT restart_message = WM_APP + 24;
        // The start of WebView2 again, two seconds after its browser ended, so that the former browser lets its
        // profile go.
        const UINT_PTR restart_timer = 1;
        /*
            The consent of an administrator to a change (D20): the program of the component, elevated through the
            prompt of Windows, gives the administrator ten minutes at most to decide, the service refusing to begin
            the change later, then sends it once confirmed however long it runs; the window waits for that program an
            hour and ten minutes at most, the service keeping a change begun an hour.
        */
        const ULONGLONG decide_ms = 10ull * 60 * 1000;
        const ULONGLONG consent_wait_ms = 70ull * 60 * 1000;
#ifndef DWMWA_CLOAKED
        const DWORD DWMWA_CLOAKED = 14;
#endif
        // The longest path the page sends, in bytes of UTF-8: a longer one is refused, never cut, since a shorter path
        // would name another folder.
        const size_t path_bytes = 4096;
        // A later start asks the window open in the session to show a page and come forward (wParam: the page).
        UINT show_message()
        {
            static const UINT id = RegisterWindowMessageW(L"AlbireoTrainingShowPage");
            return id;
        }

        std::wstring long_path(const std::wstring& path);
        bool same_path(const std::wstring& a, const std::wstring& b);
        std::wstring installed_program();
        bool shown_by_us(HWND w);
        HWND tray_window();

        wm::language windows_language()
        {
            switch (PRIMARYLANGID(GetUserDefaultUILanguage()))
            {
                case LANG_FRENCH: return wm::language::french;
                case LANG_GERMAN: return wm::language::german;
                case LANG_ITALIAN: return wm::language::italian;
                case LANG_SPANISH: return wm::language::spanish;
                default: return wm::language::english;
            }
        }

        bool elevated()
        {
            HANDLE token = nullptr;
            if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token))
                return false;
            TOKEN_ELEVATION e = {};
            DWORD size = 0;
            const bool yes = GetTokenInformation(token, TokenElevation, &e, sizeof(e), &size) && e.TokenIsElevated;
            CloseHandle(token);
            return yes;
        }

        /*
            Whether the process runs with the full token of an administrator whose logon holds a limited one beside
            it (TokenElevationTypeFull), which the prompt of Windows gave: false when the prompt of Windows is turned
            off or for the account Administrator of Windows, whose programs all run with the one token they have.
        */
        bool split_elevated()
        {
            HANDLE token = nullptr;
            if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token))
                return false;
            TOKEN_ELEVATION_TYPE type = TokenElevationTypeDefault;
            DWORD size = 0;
            const bool full = GetTokenInformation(token, TokenElevationType, &type, sizeof(type), &size) &&
                type == TokenElevationTypeFull;
            CloseHandle(token);
            return full;
        }

        // A real handle of the calling thread, which a close of the window gives to CancelSynchronousIo().
        void* this_thread()
        {
            HANDLE h = nullptr;
            if (!DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &h, 0, FALSE,
                    DUPLICATE_SAME_ACCESS))
                return nullptr;
            return h;
        }

        int page_index(const std::string& name)
        {
            for (int p = 0; p < wm::page_count; ++p)
                if (name == wm::page_name(static_cast<wm::page>(p)))
                    return p;
            return -1;
        }

        // A web message the page sends: a string of JSON, bounded.
        json read_message(ICoreWebView2WebMessageReceivedEventArgs* args)
        {
            LPWSTR text = nullptr;
            if (FAILED(args->TryGetWebMessageAsString(&text)) || !text)
                return json();
            // Measured before it is copied.
            const size_t most = 1u << 20;
            if (wcsnlen(text, most + 1) > most)
            {
                CoTaskMemFree(text);
                return json();
            }
            std::wstring w(text);
            CoTaskMemFree(text);
            return json::parse_or_null(narrow(w));
        }

        // A text the page sends: a string of the message, bounded and without control characters but tabs.
        std::string field_text(const json& v, size_t most)
        {
            if (!v.is_string())
                return std::string();
            std::string s = v.as_string();
            if (s.size() > most)
            {
                // Cut before a character of UTF-8, never inside it.
                size_t at = most;
                while (at > 0 && (static_cast<unsigned char>(s[at]) & 0xC0) == 0x80)
                    --at;
                s.resize(at);
            }
            std::string out;
            for (const char c : s)
                if (static_cast<unsigned char>(c) >= 0x20 || c == '\t')
                    out += c;
            return out;
        }

        // Copies a value to the clipboard, kept out of its history, of its synchronization with the cloud and of the
        // programs that watch it.
        bool to_clipboard(HWND owner, const std::string& value)
        {
            const std::wstring w = widen(value);
            // The copy is made before the clipboard is emptied: a copy that fails leaves the clipboard as it was.
            HGLOBAL g = GlobalAlloc(GMEM_MOVEABLE, (w.size() + 1) * sizeof(wchar_t));
            void* p = g ? GlobalLock(g) : nullptr;
            if (!p)
            {
                if (g)
                    GlobalFree(g);
                return false;
            }
            std::memcpy(p, w.c_str(), (w.size() + 1) * sizeof(wchar_t));
            GlobalUnlock(g);
            if (!OpenClipboard(owner))
            {
                GlobalFree(g);
                return false;
            }
            EmptyClipboard();
            const bool copied = SetClipboardData(CF_UNICODETEXT, g) != nullptr;
            if (!copied)
                GlobalFree(g);
            const auto mark = [](const wchar_t* format) {
                const UINT id = RegisterClipboardFormatW(format);
                HGLOBAL d = id ? GlobalAlloc(GMEM_MOVEABLE, sizeof(DWORD)) : nullptr;
                DWORD* zero = d ? static_cast<DWORD*>(GlobalLock(d)) : nullptr;
                if (!zero)
                {
                    if (d)
                        GlobalFree(d);
                    return;
                }
                *zero = 0;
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

        // An object of COM that answers one event of WebView2 with a function.
        template <class Interface, class... Args>
        class handler : public Interface
        {
        public:
            handler(const wchar_t* iid, std::function<HRESULT(Args...)> f) : f_(std::move(f))
            {
                IIDFromString(iid, &iid_);
            }
            HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** out) override
            {
                if (!out)
                    return E_POINTER;
                if (IsEqualIID(riid, IID_IUnknown) || IsEqualIID(riid, iid_))
                {
                    *out = static_cast<Interface*>(this);
                    AddRef();
                    return S_OK;
                }
                *out = nullptr;
                return E_NOINTERFACE;
            }
            ULONG STDMETHODCALLTYPE AddRef() override { return ++references_; }
            ULONG STDMETHODCALLTYPE Release() override
            {
                const ULONG left = --references_;
                if (left == 0)
                    delete this;
                return left;
            }
            HRESULT STDMETHODCALLTYPE Invoke(Args... args) override { return f_(args...); }
        private:
            virtual ~handler() = default;
            std::atomic<ULONG> references_{1};
            IID iid_ = {};
            std::function<HRESULT(Args...)> f_;
        };

        // The function of a handler, its arguments named by the handler rather than deduced from a lambda.
        template <class T>
        struct given
        {
            typedef T type;
        };

        template <class Interface, class... Args>
        Interface* make_handler(const wchar_t* iid, typename given<std::function<HRESULT(Args...)>>::type f)
        {
            return new handler<Interface, Args...>(iid, std::move(f));
        }

        // The identifiers of the interfaces of WebView2 the window asks for, which its header declares without
        // defining them for every compiler.
        IID iid_of(const wchar_t* text)
        {
            IID id = {};
            IIDFromString(text, &id);
            return id;
        }

        const IID& IID_ICoreWebView2_3_of()
        {
            static const IID id = iid_of(L"{A0D6DF20-3B92-416D-AA0C-437A9C727857}");
            return id;
        }

        const IID& IID_ICoreWebView2Settings3_of()
        {
            static const IID id = iid_of(L"{fdb5ab74-af33-4854-84f0-0a631deb5eba}");
            return id;
        }

        const IID& IID_ICoreWebView2Controller2_of()
        {
            static const IID id = iid_of(L"{c979903e-d4ca-4228-92eb-47ee3fa96eab}");
            return id;
        }

        const IID& IID_ICoreWebView2Controller4_of()
        {
            static const IID id = iid_of(L"{97d418d5-a426-4e49-a151-e1a10f327d9e}");
            return id;
        }

        const IID& IID_ICoreWebView2Settings4_of()
        {
            static const IID id = iid_of(L"{cb56846c-4168-4d53-b04f-03b6d6796ff2}");
            return id;
        }

        const IID& IID_ICoreWebView2_4_of()
        {
            static const IID id = iid_of(L"{20d02d59-6df2-42dc-bd06-f98a694b1302}");
            return id;
        }

        const IID& IID_ICoreWebView2_18_of()
        {
            static const IID id = iid_of(L"{7a626017-28be-49b2-b865-3ba2b3522d90}");
            return id;
        }

        typedef HRESULT (STDAPICALLTYPE* create_environment_t)(PCWSTR, PCWSTR, ICoreWebView2EnvironmentOptions*,
            ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler*);

        struct window_state
        {
            HWND hwnd = nullptr;
            wm::language language = wm::language::english;
            std::string page = "overview";
            std::string schema;
            HMODULE loader = nullptr;
            ICoreWebView2Controller* controller = nullptr;
            ICoreWebView2* view = nullptr;
            bool failed = false;            // WebView2 could not start: the window says so
            const char* failure = "webview_missing";    // the key of the text it says it with
            bool restarted = false;         // WebView2 started again once after its browser ended
            int reloads = 0;                // the reloads of the page within the minute of the first one
            ULONGLONG reload_from = 0;
            bool ready = false;             // the page asked for its layout
            std::string sent;               // the last state sent to the page
            std::mutex m;                   // the status, which the thread of the readings writes
            json status;
            std::atomic<bool> ending{false};
            std::atomic<bool> refresh{false};   // an action ended: the status is read again at once
            bool replaced = false;          // an update replaced the program: the window gives its place
            HANDLE single = nullptr;        // the mutex of the window in the session
            bool owns_single = false;       // whether this window owns it, which it gives back at its end
            std::thread reader;
            // The actions run in their order, those an administrator confirms on a thread of their own, the others on
            // another (queue_action()).
            std::mutex actions_m;
            std::condition_variable actions_cv;
            std::deque<std::function<void()>> actions, changes;
            std::thread worker, changer;
            // The handles of the threads of the readings, of the actions and of the changes, whose requests to the
            // service a close of the window cancels, and whether each ended.
            std::atomic<void*> reader_handle{nullptr}, worker_handle{nullptr}, changer_handle{nullptr};
            std::atomic<bool> reader_done{false}, worker_done{false}, changer_done{false};
        };

        window_state* state = nullptr;

        void post_to_page(const std::string& text)
        {
            if (!state || !state->hwnd)
                return;
            std::string* copy = new std::string(text);
            if (!PostMessageW(state->hwnd, page_message, 0, reinterpret_cast<LPARAM>(copy)))
                delete copy;
        }

        void send_to_page(const json& message)
        {
            if (state && state->view)
                state->view->PostWebMessageAsString(widen(message.dump()).c_str());
        }

        json current_status()
        {
            std::lock_guard<std::mutex> lock(state->m);
            return state->status;
        }

        // The state of the page from the last status, sent when it changed.
        void send_state(bool always)
        {
            if (!state->ready)
                return;
            const json s = current_status();
            wm::view_choices choices;
            choices.schema = state->schema;
            json view = wm::state_json(s, choices, state->language);
            // The policy the page reads, by its fingerprint, which a saving sends back.
            view["policy_read"] = s["policy"].is_object() ? sha256_hex(s["policy"].dump()) : std::string();
            json message = json::object();
            message["type"] = "state";
            message["state"] = view;
            const std::string text = message.dump();
            if (!always && text == state->sent)
                return;
            state->sent = text;
            send_to_page(message);
        }

        json result(long long id, bool ok, const std::string& message)
        {
            json r = json::object();
            r["type"] = "result";
            r["id"] = id;
            r["ok"] = ok;
            r["message"] = message;
            return r;
        }

        std::string t(const std::string& key)
        {
            return wm::text(key, state->language);
        }

        // What the check of the confinement found, part by part.
        json selftest_report(const json& reply)
        {
            json facts = json::array();
            const auto line = [&facts](const std::string& label, bool ok, const std::string& yes,
                    const std::string& no) {
                json f = json::object();
                f["label"] = label;
                f["value"] = ok ? yes : no;
                f["tone"] = ok ? "good" : "caution";
                facts.push_back(f);
            };
            line(t("selftest_network"), reply["network_filters"].as_bool(false), t("selftest_ok"),
                t("selftest_not_ok"));
            line(t("selftest_workspace"), reply["workspace_prepared"].as_bool(false), t("selftest_ready"),
                t("selftest_not_ok"));
            for (const char* part : {"worker", "collector"})
            {
                const json& p = reply[part];
                line(t(std::string("selftest_") + part), p.is_object() && p["error"].as_string().empty() &&
                    p.contains("probe"), t("selftest_ok"), t("selftest_not_ok"));
            }
            return facts;
        }

        /*
            The members of the policy the window shows, over the policy the service holds now, and what it was built
            over (settings_base()); false when the policy changed since the page read it.
        */
        bool merged_policy(const json& fields, const std::string& read, json& policy, std::string& base,
            std::string& refusal)
        {
            json status = json::object(), current;
            status["type"] = "status";
            if (!win::ask_service(status, current) || !current["policy"].is_object())
            {
                refusal = "no_service";
                return false;
            }
            if (sha256_hex(current["policy"].dump()) != read)
            {
                refusal = "policy_changed";
                return false;
            }
            policy = current["policy"];
            base = settings_base(current["policy"]);
            for (const auto& kv : fields.items())
                policy[kv.first] = kv.second;
            return true;
        }

        /*
            What an elevated start of the window asks of the icon of the session (tray_open_window): to open the window
            with the rights of its user on a page, since the window runs without elevation (D20). The icon is the one
            of this program or of the installed one; false when none runs in the session.
        */
        bool ask_tray(UINT message, WPARAM what)
        {
            const HWND tray = tray_window();
            if (!tray)
                return false;
            // The icon passes the front on to what it opens.
            DWORD process = 0;
            if (GetWindowThreadProcessId(tray, &process))
                AllowSetForegroundWindow(process);
            return PostMessageW(tray, message, what, 0) != FALSE;
        }

        // What the dialog of a change holds: its text, when it closes on its own, and since when it shows.
        struct confirm_state
        {
            const wchar_t* text = nullptr;
            ULONGLONG until = 0;
            ULONGLONG shown = 0;
        };

        /*
            Whether a window of another program covers the dialog: a visible window above it that meets its rectangle,
            one that lets the clicks through and shows something else over its text included. A window that the
            manager of the desktop hides (cloaked) covers nothing.
        */
        bool covered(HWND dialog)
        {
            RECT r = {};
            if (!GetWindowRect(dialog, &r))
                return true;
            const DWORD own = GetCurrentProcessId();
            for (HWND w = GetWindow(dialog, GW_HWNDPREV); w; w = GetWindow(w, GW_HWNDPREV))
            {
                DWORD process = 0;
                GetWindowThreadProcessId(w, &process);
                if (process == own || !IsWindowVisible(w) || IsIconic(w))
                    continue;
                BOOL cloaked = FALSE;
                if (SUCCEEDED(DwmGetWindowAttribute(w, DWMWA_CLOAKED, &cloaked, sizeof(cloaked))) && cloaked)
                    continue;
                RECT o = {}, both = {};
                if (GetWindowRect(w, &o) && IntersectRect(&both, &r, &o))
                    return true;
            }
            return false;
        }

        /*
            The dialog of confirm_dialog(): its text in a field that scrolls, Cancel by default, in front of the
            windows. Its button of confirmation answers a second and a half after the dialog shows and while no
            window of another program covers it, and the dialog closes as a refusal at its time.
        */
        INT_PTR CALLBACK confirm_proc(HWND dialog, UINT message, WPARAM w, LPARAM l)
        {
            confirm_state* c = reinterpret_cast<confirm_state*>(GetWindowLongPtrW(dialog, DWLP_USER));
            if (message == WM_INITDIALOG)
            {
                c = reinterpret_cast<confirm_state*>(l);
                SetWindowLongPtrW(dialog, DWLP_USER, l);
                c->shown = GetTickCount64();
                SetDlgItemTextW(dialog, 100, c->text);
                EnableWindow(GetDlgItem(dialog, IDOK), FALSE);
                SetTimer(dialog, 1, 250, nullptr);
                SetFocus(GetDlgItem(dialog, IDCANCEL));
                SetForegroundWindow(dialog);
                return FALSE;
            }
            if (!c)
                return FALSE;
            const auto ready = [&] { return GetTickCount64() - c->shown >= 1500 && !covered(dialog); };
            if (message == WM_TIMER && w == 1)
            {
                if (c->until && GetTickCount64() >= c->until)
                {
                    KillTimer(dialog, 1);
                    EndDialog(dialog, IDCANCEL);
                    return TRUE;
                }
                const bool can = ready();
                const HWND yes = GetDlgItem(dialog, IDOK);
                if ((IsWindowEnabled(yes) != FALSE) != can)
                {
                    // The focus never stays on a button turned off.
                    if (!can && GetFocus() == yes)
                        SetFocus(GetDlgItem(dialog, IDCANCEL));
                    EnableWindow(yes, can ? TRUE : FALSE);
                }
                return TRUE;
            }
            if (message == WM_COMMAND && (LOWORD(w) == IDOK || LOWORD(w) == IDCANCEL))
            {
                // A confirmation counts only while nothing covers the dialog.
                if (LOWORD(w) == IDOK && !ready())
                {
                    MessageBeep(MB_ICONWARNING);
                    return TRUE;
                }
                KillTimer(dialog, 1);
                EndDialog(dialog, LOWORD(w));
                return TRUE;
            }
            return FALSE;
        }

        /*
            A dialog of this program, modal over owner (none: a window of its own, above the others), built in memory:
            text read whole in a read-only field that scrolls, and two buttons, yes and no, no being the default one
            that Enter and Escape answer; it closes as a no at until (GetTickCount64(), 0 for never). True for yes.
        */
        bool confirm_dialog(HWND owner, const std::wstring& title, const std::wstring& text, const std::wstring& yes,
            const std::wstring& no, ULONGLONG until)
        {
            std::vector<WORD> t;
            const auto word = [&t](unsigned v) { t.push_back(static_cast<WORD>(v)); };
            const auto dword = [&t](DWORD v) {
                t.push_back(LOWORD(v));
                t.push_back(HIWORD(v));
            };
            const auto str = [&t](const std::wstring& v) {
                for (const wchar_t c : v)
                    t.push_back(static_cast<WORD>(c));
                t.push_back(0);
            };
            // Each item of the template starts on a boundary of four bytes.
            const auto align = [&t] {
                if (t.size() % 2)
                    t.push_back(0);
            };
            dword(DS_SETFONT | DS_MODALFRAME | DS_CENTER | DS_SETFOREGROUND | WS_POPUP | WS_CAPTION | WS_SYSMENU);
            dword(owner ? 0 : WS_EX_TOPMOST);
            word(3);
            for (const unsigned v : {0u, 0u, 340u, 230u})
                word(v);
            word(0);
            word(0);
            str(title);
            word(9);
            str(L"Segoe UI");
            const auto item = [&](DWORD style, unsigned x, unsigned y, unsigned cx, unsigned cy, unsigned id,
                                  unsigned kind, const std::wstring& label) {
                align();
                dword(WS_CHILD | WS_VISIBLE | WS_TABSTOP | style);
                dword(0);
                for (const unsigned v : {x, y, cx, cy, id})
                    word(v);
                word(0xFFFF);
                word(kind);
                str(label);
                word(0);
            };
            item(WS_BORDER | WS_VSCROLL | ES_MULTILINE | ES_READONLY | ES_AUTOVSCROLL, 7, 7, 326, 194, 100, 0x0081,
                std::wstring());
            item(BS_PUSHBUTTON, 199, 208, 64, 15, IDOK, 0x0080, yes);
            item(BS_DEFPUSHBUTTON, 269, 208, 64, 15, IDCANCEL, 0x0080, no);
            confirm_state c;
            c.text = text.c_str();
            c.until = until;
            return DialogBoxIndirectParamW(GetModuleHandleW(nullptr), reinterpret_cast<LPCDLGTEMPLATEW>(t.data()),
                owner, confirm_proc, reinterpret_cast<LPARAM>(&c)) == IDOK;
        }

        /*
            A desktop of its own for the dialog of a change (D20): SYSTEM and the administrators alone open it, at a
            high integrity, under a name drawn at random that no program prepares, so that no program without
            elevation draws on it, covers the dialog or reads it; the input switches to it while the dialog shows,
            and back to the desktop the user had.
        */
        class private_desktop
        {
        public:
            private_desktop()
            {
                input_ = OpenInputDesktop(0, FALSE, DESKTOP_SWITCHDESKTOP);
                PSECURITY_DESCRIPTOR sd = nullptr;
                if (!input_ || !ConvertStringSecurityDescriptorToSecurityDescriptorW(
                        L"D:P(A;;GA;;;SY)(A;;GA;;;BA)S:(ML;;NWNRNX;;;HI)", SDDL_REVISION_1, &sd, nullptr))
                {
                    error_ = GetLastError();
                    return;
                }
                SECURITY_ATTRIBUTES sa = {sizeof(sa), sd, FALSE};
                const std::wstring name = L"AlbireoTraining-confirm-" + widen(to_hex(random_bytes(16)));
                SetLastError(ERROR_SUCCESS);
                desk_ = CreateDesktopW(name.c_str(), nullptr, nullptr, 0, GENERIC_ALL, &sa);
                error_ = GetLastError();
                // A desktop of that name made by another program before this one is never used.
                if (desk_ && error_ == ERROR_ALREADY_EXISTS)
                {
                    CloseDesktop(desk_);
                    desk_ = nullptr;
                }
                LocalFree(sd);
            }

            ~private_desktop()
            {
                leave();
                if (desk_)
                    CloseDesktop(desk_);
                if (input_)
                    CloseDesktop(input_);
            }

            private_desktop(const private_desktop&) = delete;
            private_desktop& operator=(const private_desktop&) = delete;

            // How a thread entered the desktop of its own.
            enum class entry { entered, later, never };

            /*
                Gives the calling thread, which has no window yet, the desktop of its own and switches the input to
                it: later when the input cannot switch now (a session locked, a screen saver), the thread keeping its
                desktop, and never when Windows gave no desktop of its own.
            */
            entry enter()
            {
                if (!desk_ || !input_)
                    return entry::never;
                const HDESK own = GetThreadDesktop(GetCurrentThreadId());
                if (!SetThreadDesktop(desk_))
                {
                    error_ = GetLastError();
                    return entry::never;
                }
                if (!SwitchDesktop(desk_))
                {
                    error_ = GetLastError();
                    SetThreadDesktop(own);
                    return entry::later;
                }
                switched_ = true;
                return entry::entered;
            }

            // The input back to the desktop the user had.
            void leave()
            {
                if (switched_ && SwitchDesktop(input_))
                    switched_ = false;
            }

            HDESK input() const { return input_; }
            bool usable() const { return input_ && desk_; }
            // The last error of Windows that kept the desktop away.
            DWORD error() const { return error_; }

        private:
            HDESK input_ = nullptr;
            HDESK desk_ = nullptr;
            bool switched_ = false;
            DWORD error_ = ERROR_SUCCESS;
        };

        // The desktop the input goes back to when the program fails while the dialog of a change shows.
        HDESK input_desktop = nullptr;

        LONG WINAPI back_to_input(EXCEPTION_POINTERS*)
        {
            if (input_desktop)
                SwitchDesktop(input_desktop);
            return EXCEPTION_CONTINUE_SEARCH;
        }

        // How the dialog of a change ended: confirmed, refused or closed at its time, or never shown.
        enum class decision { yes, no, no_desktop };

        /*
            The dialog of a change on a desktop of its own (private_desktop), never on the desktop of the user, where
            a program of the session could cover it; a window that covers it all the same holds its confirmation
            back (covered()), and it closes as a refusal at until. A session locked, or a screen saver, holds the
            input on a desktop of Windows: the dialog waits for the input to come back, and its time passing
            meanwhile closes it as a refusal too. no_desktop when Windows gave no desktop of its own, error naming
            why.
        */
        decision confirm_change(const std::wstring& text, ULONGLONG until, wm::language l, DWORD& error)
        {
            error = ERROR_SUCCESS;
            std::unique_ptr<private_desktop> desktop(new private_desktop());
            while (!desktop->input() && GetTickCount64() < until)
            {
                Sleep(500);
                desktop.reset(new private_desktop());
            }
            // The time to decide passed while the input stayed on a desktop of Windows: not confirmed.
            if (!desktop->input())
                return decision::no;
            if (!desktop->usable())
            {
                error = desktop->error();
                return decision::no_desktop;
            }
            input_desktop = desktop->input();
            const LPTOP_LEVEL_EXCEPTION_FILTER former = SetUnhandledExceptionFilter(back_to_input);
            decision result = decision::no;
            // A thread without any window yet, which the desktop of its own takes, and which ends on every way out.
            std::thread shown([&] {
                try
                {
                    private_desktop::entry e = desktop->enter();
                    while (e == private_desktop::entry::later && GetTickCount64() < until)
                    {
                        Sleep(500);
                        e = desktop->enter();
                    }
                    // Still later at its time: the input never came back, and the change was not confirmed.
                    if (e == private_desktop::entry::later)
                    {
                        result = decision::no;
                        return;
                    }
                    if (e != private_desktop::entry::entered)
                    {
                        result = decision::no_desktop;
                        error = desktop->error();
                        return;
                    }
                    result = confirm_dialog(nullptr, L"Albireo-Training", text,
                        widen(wm::text("admin_confirm_yes", l)), widen(wm::text("admin_confirm_no", l)), until) ?
                        decision::yes : decision::no;
                }
                catch (...)
                {
                    result = decision::no;
                }
                desktop->leave();
            });
            shown.join();
            SetUnhandledExceptionFilter(former);
            input_desktop = nullptr;
            return result;
        }

        /*
            What the elevated program shows the administrator before a change (D15, D20): the action, the account
            that asked for it, and every value of the requests it sends, none cut, a policy or resources by what
            changes against the values the service holds now (wm::request_lines()); empty when the requests change
            nothing (readings alone). befores: for each request, what the service holds now under its members, or a
            null value.
        */
        std::string confirmation_text(const std::string& action, const std::string& account, const json& requests,
            const json& befores, wm::language l)
        {
            static const std::set<std::string> reading = {"status", "update_check", "master_key"};
            std::string details;
            size_t k = 0;
            for (const json& q : requests.elements())
            {
                const std::string type = q["type"].as_string();
                const json& before = befores[k++];
                if (reading.count(type))
                    continue;
                details += "\r\n[" + type + "]\r\n";
                for (const std::string& line : wm::request_lines(q, l, before))
                    details += line + "\r\n";
            }
            if (details.empty())
                return std::string();
            // The folders of an account read under a name of their own, with what an import folder takes.
            const bool folders = action == "save_folders";
            std::string text = wm::say("admin_confirm", l, {{"{a}", wm::text(folders ? "admin_save_folders" : action,
                l)}});
            if (!account.empty())
                text += "\r\n" + wm::say("admin_confirm_account", l, {{"{u}", account}});
            if (folders)
                text += "\r\n" + wm::text("admin_import_folder", l);
            // What forgetting the folders of the former policy does, which the page said before.
            if (action == "forget_former")
                text += "\r\n" + wm::text("confirm_forget_former", l);
            return text + "\r\n\r\n" + wm::text("admin_confirm_detail", l) + "\r\n" + details;
        }

        /*
            Sends requests to the service in their order and gives their replies: the sending stops at the first one
            the service refused, or did not take but for a check of the updates already under way; false when the
            service does not answer.
        */
        bool send_requests(const json& requests, json& replies)
        {
            replies = json::array();
            for (const json& q : requests.elements())
            {
                json reply;
                if (!win::ask_service(q, reply))
                    return false;
                replies.push_back(reply);
                if (reply.contains("error"))
                    break;
                if (reply.contains("ok") && !reply["ok"].as_bool(true) && q["type"].as_string() != "update_check")
                    break;
            }
            return true;
        }

        // What came of the requests of an action, as the page shows it, from the replies of the service.
        json outcome_of(long long id, const json& requests, const json& replies, const std::string& note)
        {
            std::string said, detail;
            bool ok = true;
            size_t k = 0;
            for (const json& reply : replies.elements())
            {
                const std::string type = requests[k++]["type"].as_string();
                if (reply.contains("error"))
                {
                    ok = false;
                    detail = reply["error"].as_string();
                    if (reply["force_possible"].as_bool(false))
                    {
                        json answer = result(id, false, t("force"));
                        answer["detail"] = detail;
                        answer["force"] = true;
                        return answer;
                    }
                    break;
                }
                // A reply without success: a check of the updates asked within the minute is under way already; a
                // change the service took without writing its settings holds until the service stops.
                if (reply.contains("ok") && !reply["ok"].as_bool(true))
                {
                    if (type == "update_check")
                    {
                        said = t("check_asked");
                        continue;
                    }
                    ok = false;
                    detail = t("settings_unsaved");
                    break;
                }
                if (type == "selftest")
                {
                    json answer = result(id, true, t("selftest_done"));
                    answer["report"] = selftest_report(reply);
                    answer["detail"] = reply.dump_formatted(2);
                    return answer;
                }
                // The fingerprint of the identity a master leads: what every student pins.
                if (reply.contains("fingerprint") && !reply["fingerprint"].as_string().empty())
                {
                    const std::string fingerprint = reply["fingerprint"].as_string();
                    if (to_clipboard(state->hwnd, fingerprint))
                        said = t("key_copied");
                    else
                        said = t("key_not_copied"), detail = fingerprint;
                }
            }
            json answer;
            if (!ok)
            {
                answer = result(id, false, t("action_failed"));
                answer["detail"] = detail;
            }
            else
            {
                answer = result(id, true, !said.empty() ? said : !note.empty() ? t(note) : t("done"));
                if (!detail.empty())
                    answer["detail"] = detail;
            }
            return answer;
        }

        /*
            How a change that an administrator confirms ended for the window (through_administrator()): unfinished
            for a change confirmed and begun whose program ended, or whose wait ended, before its replies came back.
        */
        enum class consent { done, declined, cancelled, missing, unfinished, unavailable, refused, no_service };

        /*
            A change that needs the rights of an administrator (D20): the window stages its requests at the service,
            under a name the service draws and binds to the account of the window, then starts the program of the
            installed component through the prompt of Windows (--confirm <name>), which takes them, shows them whole
            to the administrator and sends them once confirmed, then waits for that program and reads the replies the
            service kept for this account. The window never runs elevated, and no request of the page reaches the
            service with those rights unless an administrator read it in a dialog of the elevated program, which no
            program without elevation can answer, send keys to or cover. On the thread of the changes; id is the
            action of the page, which its notice names; detail gives why the service refused the change
            (consent::refused).
        */
        consent through_administrator(long long id, const std::string& action, const json& requests, json& replies,
            std::string& detail)
        {
            const std::wstring program = installed_program();
            if (program.empty())
                return consent::unavailable;
            // Each request as the text of its JSON, which the service reads under the bounds of a request.
            json q = json::object(), staged, texts = json::array();
            for (const json& r : requests.elements())
                texts.push_back(r.dump());
            q["type"] = "stage";
            q["action"] = action;
            q["requests"] = texts;
            if (!win::ask_service(q, staged))
                return consent::no_service;
            const std::string name = staged["id"].as_string();
            if (staged.contains("error") || name.size() != 32 ||
                    name.find_first_not_of("0123456789abcdef") != std::string::npos)
            {
                detail = staged["error"].as_string();
                return consent::refused;
            }
            // The change waits; what the window asked of the service under that name, which only its account reads.
            const auto outcome = [&name](bool cancel) {
                json ask = json::object(), reply;
                ask["type"] = "staged_outcome";
                ask["id"] = name;
                if (cancel)
                    ask["cancel"] = true;
                if (!win::ask_service(ask, reply))
                    reply = json();
                return reply;
            };
            // The notice says what comes: the prompt of Windows, then the dialog of the change, which a reading lacks.
            static const std::set<std::string> reading = {"status", "update_check", "master_key"};
            bool shown = false;
            for (const json& r : requests.elements())
                shown = shown || !reading.count(r["type"].as_string());
            json notice = json::object();
            notice["type"] = "notice";
            notice["tone"] = "info";
            notice["message"] = t(shown ? "confirm_pending" : "consent_pending");
            notice["action"] = id;
            post_to_page(notice.dump());
            const std::wstring params = L"--confirm " + widen(name);
            SHELLEXECUTEINFOW info = {};
            info.cbSize = sizeof(info);
            info.fMask = SEE_MASK_NOCLOSEPROCESS | SEE_MASK_NOASYNC;
            // The prompt of the elevation belongs to the window that asks for it.
            info.hwnd = state->hwnd;
            info.lpVerb = L"runas";
            info.lpFile = program.c_str();
            info.lpParameters = params.c_str();
            info.nShow = SW_SHOWNORMAL;
            if (!ShellExecuteExW(&info) || !info.hProcess)
            {
                const DWORD error = GetLastError();
                outcome(true);
                return error == ERROR_CANCELLED ? consent::cancelled : consent::unavailable;
            }
            // The dialog of the elevated program takes the front the window holds: that program alone.
            AllowSetForegroundWindow(GetProcessId(info.hProcess));
            /*
                The program shows the change for ten minutes at most, then sends it once confirmed, however long it
                runs: the window waits for it, an hour and ten minutes at most, and a close of the window stops the
                wait.
            */
            const ULONGLONG until = GetTickCount64() + consent_wait_ms;
            json polled;
            ULONGLONG asked = GetTickCount64();
            while (!state->ending && GetTickCount64() < until &&
                    WaitForSingleObject(info.hProcess, 200) == WAIT_TIMEOUT)
            {
                /*
                    What came of the change, read every two seconds: a change the program ended ends the wait, while
                    the program still shows the administrator why it refused it.
                */
                if (GetTickCount64() - asked < 2000)
                    continue;
                asked = GetTickCount64();
                const json now = outcome(false);
                if (now["state"].as_string() == "done")
                {
                    polled = now;
                    break;
                }
            }
            // The program ends with 0 once it sent the change, whatever became of its replies.
            DWORD code = STILL_ACTIVE;
            const bool sent = GetExitCodeProcess(info.hProcess, &code) && code == 0;
            CloseHandle(info.hProcess);
            // Read through a constant: a member read never adds itself to an answer the service did not give.
            const json r = polled.is_object() ? polled : outcome(false);
            const std::string ended = r["state"].as_string();
            if (ended == "done")
            {
                // A decline says why when the elevated program refused the change unseen.
                if (r["declined"].as_bool(false))
                {
                    detail = r["reason"].as_string();
                    return consent::declined;
                }
                // The replies as the elevated program gave them back, each the text of its JSON.
                replies = json::array();
                for (const json& text : r["replies"].elements())
                    replies.push_back(json::parse_or_null(text.as_string()));
                return consent::done;
            }
            // A change the program did not take: the service forgets it.
            if (ended == "waiting")
                outcome(true);
            /*
                A change begun or sent whose replies did not come back, the service silent after a change sent among
                them: the state of the service says what came of it.
            */
            if (ended == "begun" || (sent && (ended == "missing" || !r.is_object())))
                return consent::unfinished;
            return r.is_object() ? consent::missing : consent::no_service;
        }

        // A change that an administrator confirms, on the thread of the changes, and what came of it for the page.
        void consent_and_answer(long long id, const std::string& action, const json& requests, const std::string& note)
        {
            json replies;
            std::string detail;
            const consent c = through_administrator(id, action, requests, replies, detail);
            if (c == consent::declined)
            {
                post_to_page(result(id, false, t(detail == "changed" ? "confirm_changed" : detail == "malformed" ?
                    "confirm_malformed" : detail == "no_desktop" ? "admin_no_desktop" : detail == "no_service" ?
                    "no_service" : "admin_declined")).dump());
                state->refresh = true;
                return;
            }
            if (c != consent::done)
            {
                json answer = result(id, false, t(c == consent::cancelled ? "elevation_cancelled" :
                    c == consent::unavailable ? "admin_unavailable" :
                    c == consent::no_service ? "no_service" : c == consent::refused ? "action_failed" :
                    c == consent::unfinished ? "confirm_unfinished" : "confirm_missing"));
                if (!detail.empty())
                    answer["detail"] = detail;
                post_to_page(answer.dump());
                state->refresh = true;
                return;
            }
            post_to_page(outcome_of(id, requests, replies, note).dump());
            // The state the change made shows at once.
            state->refresh = true;
        }

        void queue_change(std::function<void()> change);

        // An action of the page, on the thread of the actions: its requests to the service, then what came of them.
        void run_action(const json& m)
        {
            const long long id = m["id"].as_int(0);
            const std::string action = field_text(m["action"], 64);
            const json status = current_status();
            json answer = result(id, false, std::string());
            // The actions of the window alone.
            if (action == "copy_installation")
            {
                const std::string installation = status["roles"]["installations"]["master"].as_string();
                const bool copied = !installation.empty() && to_clipboard(state->hwnd, installation);
                answer = result(id, copied, copied ? t("installation_copied") : t("action_failed"));
                post_to_page(answer.dump());
                return;
            }
            if (action == "open_site" || action == "open_project")
            {
                const std::string address = action == "open_site" ? ALBIREO_TRAINING_WEBSITE_URL :
                    ALBIREO_TRAINING_PROJECT_URL;
                const bool opened = reinterpret_cast<INT_PTR>(ShellExecuteW(nullptr, L"open", widen(address).c_str(),
                    nullptr, nullptr, SW_SHOWNORMAL)) > 32;
                answer = result(id, opened, opened ? std::string() : t("link_not_opened"));
                if (!opened)
                    answer["detail"] = address;
                post_to_page(answer.dump());
                return;
            }
            bool administrator_only = true, known = false;
            for (const wm::action_spec& a : wm::actions())
                if (action == a.label)
                {
                    known = true;
                    administrator_only = a.reach == wm::action_reach::administrator;
                }
            if (!known)
            {
                post_to_page(result(id, false, t("action_failed")).dump());
                return;
            }
            // What the page holds, as the model reads it.
            wm::form f;
            for (const auto& kv : m["fields"].items())
            {
                // A value beyond the bound of a field is refused with its row, never cut.
                if (kv.second.is_string() && kv.second.as_string().size() > 16384)
                {
                    answer = result(id, false, t("ui_too_long"));
                    answer["row"] = field_text(json(kv.first), 64);
                    post_to_page(answer.dump());
                    return;
                }
                f.fields[kv.first.substr(0, 64)] = field_text(kv.second, 16384);
            }
            f.schema = field_text(m["schema"], 128);
            const std::string identity = field_text(m["identity"], 128), key = field_text(m["key"], 128);
            for (const wm::pool_entry& e : wm::pool_of(status["roles"]))
                if (!identity.empty() && e.identity == identity && e.key == key)
                    f.chosen = e;
            // The teacher chosen, by the value of its line: -1 for the draw, its rank from 0 otherwise.
            const std::string teacher = field_text(m["teacher"], 8);
            f.teacher_rank = -2;
            if (!teacher.empty() && teacher.find_first_not_of("-0123456789") == std::string::npos)
            {
                const long long rank = std::strtoll(teacher.c_str(), nullptr, 10);
                if (rank >= -1 && rank < 64)
                    f.teacher_rank = rank;
            }
            f.protection_level = static_cast<int>(m["protection"].as_int(-1));
            // A path beyond its bound is refused, never cut.
            if (m["folder"].is_string() && m["folder"].as_string().size() > path_bytes)
            {
                post_to_page(result(id, false, t("ui_too_long")).dump());
                return;
            }
            f.folder = field_text(m["folder"], path_bytes);
            f.policy_read = field_text(m["policy_read"], 128);
            const wm::action_requests a = wm::requests_of(action, f, status);
            if (!a.refusal.empty())
            {
                answer = result(id, false, t(a.refusal));
                if (!a.row.empty())
                    answer["row"] = a.row;
                post_to_page(answer.dump());
                return;
            }
            /*
                The requests as they go to the service: a policy over the one the service holds now, a policy and
                rules of the activity naming the settings they were built over, which the service refuses once they
                changed (settings_base(), D20).
            */
            json requests = json::array();
            for (json q : a.requests.elements())
            {
                const std::string type = q["type"].as_string();
                if (type == "policy")
                {
                    json policy;
                    std::string base, refusal;
                    if (!merged_policy(q["fields"], q["read"].as_string(), policy, base, refusal))
                    {
                        post_to_page(result(id, false, t(refusal)).dump());
                        return;
                    }
                    json p = json::object();
                    p["type"] = "policy";
                    p["policy"] = policy;
                    p["base"] = base;
                    q = p;
                }
                if (type == "resources" && status["resources"].is_object())
                    q["base"] = settings_base(status["resources"]);
                if (m["force"].as_bool(false) && (type == "master_purge" || type == "student_leave"))
                    q["force"] = true;
                requests.push_back(q);
            }
            if (administrator_only)
            {
                consent_and_answer(id, action, requests, a.note);
                return;
            }
            json replies;
            if (!send_requests(requests, replies))
            {
                post_to_page(result(id, false, t("no_service")).dump());
                return;
            }
            /*
                Folders whose import folder needs the consent of an administrator (D20): the service saved nothing,
                and the window stages them, waiting for that consent on the thread of the changes.
            */
            if (action == "save_folders" && replies.size() == 1 &&
                    replies.elements().front()["administrator"].as_bool(false))
            {
                const std::string note = a.note;
                queue_change([id, action, requests, note] { consent_and_answer(id, action, requests, note); });
                return;
            }
            post_to_page(outcome_of(id, requests, replies, a.note).dump());
            // The state the action changed shows at once.
            state->refresh = true;
        }

        /*
            The actions of the page run in their order on two threads (D20): the changes an administrator confirms,
            whose consent may take minutes, on one, every other action on the other, which none of them holds back.
        */
        void queue_action(const json& m)
        {
            const std::string action = field_text(m["action"], 64);
            bool change = false;
            for (const wm::action_spec& a : wm::actions())
                if (action == a.label)
                    change = a.reach == wm::action_reach::administrator;
            {
                std::lock_guard<std::mutex> lock(state->actions_m);
                (change ? state->changes : state->actions).push_back([m] { run_action(m); });
            }
            state->actions_cv.notify_all();
        }

        void queue_change(std::function<void()> change)
        {
            {
                std::lock_guard<std::mutex> lock(state->actions_m);
                state->changes.push_back(std::move(change));
            }
            state->actions_cv.notify_all();
        }

        // The actions of one queue, one at a time, on the thread whose handle and end it records.
        void actions_loop(std::deque<std::function<void()>>& queue, std::atomic<void*>& handle,
            std::atomic<bool>& done)
        {
            handle = this_thread();
            // The prompt of the elevation of a change (through_administrator()) and the links are work of the shell,
            // which asks for COM in a single-threaded apartment.
            const bool com = SUCCEEDED(CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE));
            for (;;)
            {
                std::function<void()> next;
                {
                    std::unique_lock<std::mutex> lock(state->actions_m);
                    state->actions_cv.wait(lock, [&] { return state->ending || !queue.empty(); });
                    if (state->ending)
                        break;
                    next = std::move(queue.front());
                    queue.pop_front();
                }
                next();
            }
            if (com)
                CoUninitialize();
            done = true;
        }

        /*
            The version the program file holds now, which an update replaces while the window runs: read in its bytes
            when the size or the time of writing of the file changed since the start of the window, on the thread of
            the readings alone.
        */
        std::string program_version()
        {
            static unsigned long long size_seen = 0, time_seen = 0;
            static std::string version_seen = ALBIREO_TRAINING_VERSION;
            WIN32_FILE_ATTRIBUTE_DATA a = {};
            if (!GetFileAttributesExW(widen(executable_path()).c_str(), GetFileExInfoStandard, &a))
                return version_seen;
            const unsigned long long size = static_cast<unsigned long long>(a.nFileSizeHigh) << 32 | a.nFileSizeLow,
                written = static_cast<unsigned long long>(a.ftLastWriteTime.dwHighDateTime) << 32 |
                    a.ftLastWriteTime.dwLowDateTime;
            if (time_seen == 0)
            {
                size_seen = size;
                time_seen = written;
                return version_seen;
            }
            if (size == size_seen && written == time_seen)
                return version_seen;
            // A file that cannot be read now (held by a scanner) is read again at the next reading.
            std::string bytes;
            if (!read_file(executable_path(), bytes, 64u << 20))
                return version_seen;
            size_seen = size;
            time_seen = written;
            version_seen = pe_file_version(bytes);
            return version_seen;
        }

        // The status of the service every second, and at once after an action.
        void reader_loop()
        {
            state->reader_handle = this_thread();
            program_version();
            ULONGLONG answered = 0;
            while (!state->ending)
            {
                json request = json::object(), reply;
                request["type"] = "status";
                if (!win::ask_service(request, reply))
                    reply = json();
                const ULONGLONG now_ms = GetTickCount64();
                if (reply.is_object())
                    answered = now_ms;
                // A reading the service misses while it starts, stops or answers late keeps the last state shown for
                // twenty seconds; a service that stopped is said so.
                const DWORD service = win::service_state();
                const bool between = service == SERVICE_START_PENDING || service == SERVICE_STOP_PENDING ||
                    service == SERVICE_RUNNING;
                {
                    std::lock_guard<std::mutex> lock(state->m);
                    if (reply.is_object() || !between || now_ms - answered > 20000)
                        state->status = reply;
                }
                PostMessageW(state->hwnd, status_message, 0, 0);
                // The window of a program an update replaced gives its place to the new program once the service of
                // that version answers, which says that the installation completed.
                const std::string serving = reply["version"].as_string();
                if (!state->replaced && compare_versions(serving, ALBIREO_TRAINING_VERSION) > 0 &&
                    compare_versions(program_version(), serving) == 0)
                {
                    state->replaced = true;
                    PostMessageW(state->hwnd, replace_message, 0, 0);
                }
                // Every second while the window shows, every ten seconds while it is minimized or hidden, at once
                // after an action.
                const bool shown = !IsIconic(state->hwnd) && IsWindowVisible(state->hwnd);
                for (int i = 0; i < (shown ? 10 : 100) && !state->ending && !state->refresh; ++i)
                    Sleep(100);
                state->refresh = false;
            }
            state->reader_done = true;
        }

        // A folder or a file chosen in the dialog of Windows, empty when none.
        std::string pick(bool folder, const std::string& initial)
        {
            IFileOpenDialog* dialog = nullptr;
            if (FAILED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER, IID_IFileOpenDialog,
                    reinterpret_cast<void**>(&dialog))))
                return std::string();
            FILEOPENDIALOGOPTIONS options = 0;
            dialog->GetOptions(&options);
            options |= FOS_FORCEFILESYSTEM | FOS_NOCHANGEDIR;
            if (folder)
                options |= FOS_PICKFOLDERS;
            dialog->SetOptions(options);
            // The folder it opens on: a path of a local drive alone, never a share the dialog would reach.
            const bool local = initial.size() >= 3 && ((initial[0] >= 'A' && initial[0] <= 'Z') ||
                (initial[0] >= 'a' && initial[0] <= 'z')) && initial[1] == ':' && initial[2] == '\\';
            if (local)
            {
                IShellItem* start = nullptr;
                const std::wstring w = widen(folder ? initial : parent_path(initial));
                if (SUCCEEDED(SHCreateItemFromParsingName(w.c_str(), nullptr, IID_IShellItem,
                        reinterpret_cast<void**>(&start))))
                {
                    dialog->SetFolder(start);
                    start->Release();
                }
            }
            std::string chosen;
            if (SUCCEEDED(dialog->Show(state->hwnd)))
            {
                IShellItem* item = nullptr;
                if (SUCCEEDED(dialog->GetResult(&item)))
                {
                    PWSTR path = nullptr;
                    if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &path)) && path)
                    {
                        chosen = narrow(path);
                        CoTaskMemFree(path);
                    }
                    item->Release();
                }
            }
            dialog->Release();
            return chosen;
        }

        // Whether path names a folder that is no link, nor a junction.
        bool plain_folder(const std::wstring& path);
        std::wstring known_folder(REFKNOWNFOLDERID id);

        /*
            The folder of the component in the folder of the account (%LOCALAPPDATA%\Albireo-Training), where the
            profile of WebView2 and the layout of the window live; empty when it cannot be made or a link stands on
            its way.
        */
        std::wstring account_folder()
        {
            std::wstring folder = known_folder(FOLDERID_LocalAppData);
            if (folder.empty())
                return std::wstring();
            folder += L"\\Albireo-Training";
            CreateDirectoryW(folder.c_str(), nullptr);
            return plain_folder(folder) ? folder : std::wstring();
        }

        /*
            The layout of the window kept from one opening to the next, whatever restarts the program or the computer:
            the cards the user folded, by page and key (window.json in the folder of the account), 256 at most, each a
            name of 96 bytes at most of small letters, digits, "_" and "/". A file that cannot be read gives none.
        */
        json folded_cards(const json& given)
        {
            json kept = json::array();
            for (const json& v : given.elements())
            {
                const std::string id = v.as_string();
                if (kept.size() >= 256 || id.empty() || id.size() > 96 ||
                        id.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_/") != std::string::npos)
                    continue;
                bool twice = false;
                for (const json& held : kept.elements())
                    twice = twice || held.as_string() == id;
                if (!twice)
                    kept.push_back(id);
            }
            return kept;
        }

        json read_folded()
        {
            const std::wstring folder = account_folder();
            std::string text;
            if (folder.empty() || !read_file(narrow(folder + L"\\window.json"), text, 64 << 10))
                return json::array();
            return folded_cards(json::parse_or_null(text)["folded"]);
        }

        // The layout the page gives, written whole or not at all (write_file_atomic()).
        void write_folded(const json& cards)
        {
            const std::wstring folder = account_folder();
            if (folder.empty())
                return;
            json layout = json::object();
            layout["folded"] = folded_cards(cards);
            write_file_atomic(narrow(folder + L"\\window.json"), layout.dump());
        }

        // A message of the page, on the thread of the window.
        void on_page_message(const json& m)
        {
            const std::string type = m["type"].as_string();
            if (type == "ready")
            {
                state->ready = true;
                // The cards folded at the last opening, before the page draws its first one.
                json ui = json::object();
                ui["type"] = "ui";
                ui["folded"] = read_folded();
                send_to_page(ui);
                json layout = json::object();
                layout["type"] = "layout";
                layout["layout"] = wm::layout_json(state->language);
                send_to_page(layout);
                send_state(true);
                json show = json::object();
                show["type"] = "show";
                show["page"] = state->page;
                send_to_page(show);
            }
            else if (type == "page")
            {
                const std::string page = field_text(m["page"], 32);
                if (page_index(page) >= 0)
                    state->page = page;
            }
            else if (type == "select")
            {
                state->schema = field_text(m["schema"], 128);
                send_state(false);
            }
            else if (type == "action")
            {
                queue_action(m);
            }
            else if (type == "folded")
            {
                write_folded(m["cards"]);
            }
            else if (type == "pick")
            {
                json* copy = new json(m);
                if (!PostMessageW(state->hwnd, dialog_message, 0, reinterpret_cast<LPARAM>(copy)))
                    delete copy;
            }
        }

        // A folder or a file the page asks for, chosen in the dialog of Windows on the thread of the window, outside
        // the events of WebView2.
        void on_dialog_message(const json& m)
        {
            json picked = json::object();
            picked["type"] = "picked";
            picked["id"] = m["id"].as_int(0);
            picked["path"] = pick(m["kind"].as_string() != "file", field_text(m["initial"], 1024));
            send_to_page(picked);
        }

        // Lets WebView2 go before its window, as its documentation asks.
        void close_view()
        {
            if (state->view)
            {
                state->view->Release();
                state->view = nullptr;
            }
            if (state->controller)
            {
                state->controller->Close();
                state->controller->Release();
                state->controller = nullptr;
            }
        }

        void resize_view()
        {
            if (!state->controller)
                return;
            RECT r = {};
            GetClientRect(state->hwnd, &r);
            state->controller->put_Bounds(r);
        }

        bool dark_theme()
        {
            DWORD light = 1, size = sizeof(light);
            RegGetValueW(HKEY_CURRENT_USER, L"Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize",
                L"AppsUseLightTheme", RRF_RT_REG_DWORD, nullptr, &light, &size);
            return light == 0;
        }

        void fail(const char* key);

        /*
            A creation of WebView2 that failed, which the browser of a window that just ended may cause while it still
            holds the profile: tried again once, two seconds later.
        */
        void retry_or_fail(const char* key)
        {
            if (!state)
                return;
            if (state->restarted)
            {
                fail(key);
                return;
            }
            state->restarted = true;
            SetTimer(state->hwnd, restart_timer, 2000, nullptr);
        }

        // A navigation of the page or of one of its frames: refused anywhere but the page of the window.
        HRESULT refuse_elsewhere(ICoreWebView2*, ICoreWebView2NavigationStartingEventArgs* args)
        {
            LPWSTR uri = nullptr;
            args->get_Uri(&uri);
            const std::string address = uri ? narrow(uri) : std::string();
            if (uri)
                CoTaskMemFree(uri);
            if (address.compare(0, std::string(page_origin).size(), page_origin) != 0)
                args->put_Cancel(TRUE);
            return S_OK;
        }

        // WebView2 that could not start or stopped, which the window says with the text of key.
        void fail(const char* key)
        {
            if (!state)
                return;
            state->failed = true;
            state->failure = key;
            // The view, blank or stopped, leaves the window to the words that say why.
            if (state->controller)
                state->controller->put_IsVisible(FALSE);
            InvalidateRect(state->hwnd, nullptr, TRUE);
        }

        // The page in WebView2, under its own host name, with nothing a browser offers beside it.
        HRESULT on_controller(HRESULT result, ICoreWebView2Controller* controller)
        {
            if (!state || state->ending)
                return S_OK;
            if (FAILED(result) || !controller)
            {
                retry_or_fail("webview_failed");
                return S_OK;
            }
            controller->AddRef();
            state->controller = controller;
            if (FAILED(controller->get_CoreWebView2(&state->view)) || !state->view)
            {
                fail("webview_failed");
                return S_OK;
            }
            ICoreWebView2Controller2* c2 = nullptr;
            if (SUCCEEDED(controller->QueryInterface(IID_ICoreWebView2Controller2_of(),
                    reinterpret_cast<void**>(&c2))) && c2)
            {
                COREWEBVIEW2_COLOR ground = dark_theme() ? COREWEBVIEW2_COLOR{255, 11, 16, 34} :
                    COREWEBVIEW2_COLOR{255, 246, 247, 251};
                c2->put_DefaultBackgroundColor(ground);
                c2->Release();
            }
            // Nothing a browser offers beside the page, or no page: the tools of development, the menus, the dialogs
            // of scripts, the keys of a browser (print, save, find), the forms it would fill or keep.
            bool locked = false;
            ICoreWebView2Settings* settings = nullptr;
            if (SUCCEEDED(state->view->get_Settings(&settings)) && settings)
            {
                locked = SUCCEEDED(settings->put_AreDevToolsEnabled(FALSE)) &&
                    SUCCEEDED(settings->put_AreDefaultContextMenusEnabled(FALSE)) &&
                    SUCCEEDED(settings->put_AreDefaultScriptDialogsEnabled(FALSE)) &&
                    SUCCEEDED(settings->put_IsStatusBarEnabled(FALSE)) &&
                    SUCCEEDED(settings->put_AreHostObjectsAllowed(FALSE)) &&
                    SUCCEEDED(settings->put_IsWebMessageEnabled(TRUE));
                ICoreWebView2Settings3* s3 = nullptr;
                locked = locked && SUCCEEDED(settings->QueryInterface(IID_ICoreWebView2Settings3_of(),
                    reinterpret_cast<void**>(&s3))) && s3 && SUCCEEDED(s3->put_AreBrowserAcceleratorKeysEnabled(FALSE));
                if (s3)
                    s3->Release();
                ICoreWebView2Settings4* s4 = nullptr;
                if (SUCCEEDED(settings->QueryInterface(IID_ICoreWebView2Settings4_of(),
                        reinterpret_cast<void**>(&s4))) && s4)
                {
                    s4->put_IsPasswordAutosaveEnabled(FALSE);
                    s4->put_IsGeneralAutofillEnabled(FALSE);
                    s4->Release();
                }
                settings->Release();
            }
            if (!locked)
            {
                fail("webview_failed");
                return S_OK;
            }
            // No file dropped on the view opens in it.
            ICoreWebView2Controller4* c4 = nullptr;
            if (SUCCEEDED(controller->QueryInterface(IID_ICoreWebView2Controller4_of(),
                    reinterpret_cast<void**>(&c4))) && c4)
            {
                c4->put_AllowExternalDrop(FALSE);
                c4->Release();
            }
            EventRegistrationToken token = {};
            // Every handler in place before the page loads, or no page at all.
            bool handled = true;
            // WebView2 holds each handler it is given: the window lets go of its own reference.
            const auto keep = [](IUnknown* h) {
                if (h)
                    h->Release();
            };
            // Nothing but the page of the window: another address, in the page or in a frame, a new window, a
            // permission, a download or a program of another scheme of address is refused.
            {
                auto* h = make_handler<ICoreWebView2NavigationStartingEventHandler,
                ICoreWebView2*, ICoreWebView2NavigationStartingEventArgs*>(
                L"{9adbe429-f36d-432b-9ddc-f8881fbd76e3}", refuse_elsewhere);
                handled = SUCCEEDED(state->view->add_NavigationStarting(h, &token)) && handled;
                keep(h);
            }
            {
                auto* h = make_handler<ICoreWebView2NavigationStartingEventHandler,
                ICoreWebView2*, ICoreWebView2NavigationStartingEventArgs*>(
                L"{9adbe429-f36d-432b-9ddc-f8881fbd76e3}", refuse_elsewhere);
                handled = SUCCEEDED(state->view->add_FrameNavigationStarting(h, &token)) && handled;
                keep(h);
            }
            {
                auto* h = make_handler<ICoreWebView2NewWindowRequestedEventHandler,
                ICoreWebView2*, ICoreWebView2NewWindowRequestedEventArgs*>(
                L"{d4c185fe-c81c-4989-97af-2d3fa7ab5651}",
                [](ICoreWebView2*, ICoreWebView2NewWindowRequestedEventArgs* args) -> HRESULT {
                    args->put_Handled(TRUE);
                    return S_OK;
                });
                handled = SUCCEEDED(state->view->add_NewWindowRequested(h, &token)) && handled;
                keep(h);
            }
            {
                auto* h = make_handler<ICoreWebView2PermissionRequestedEventHandler,
                ICoreWebView2*, ICoreWebView2PermissionRequestedEventArgs*>(
                L"{15e1c6a3-c72a-4df3-91d7-d097fbec6bfd}",
                [](ICoreWebView2*, ICoreWebView2PermissionRequestedEventArgs* args) -> HRESULT {
                    args->put_State(COREWEBVIEW2_PERMISSION_STATE_DENY);
                    return S_OK;
                });
                handled = SUCCEEDED(state->view->add_PermissionRequested(h, &token)) && handled;
                keep(h);
            }
            {
                ICoreWebView2_4* v4 = nullptr;
                if (SUCCEEDED(state->view->QueryInterface(IID_ICoreWebView2_4_of(), reinterpret_cast<void**>(&v4))) &&
                    v4)
                {
                    auto* h = make_handler<ICoreWebView2DownloadStartingEventHandler,
                    ICoreWebView2*, ICoreWebView2DownloadStartingEventArgs*>(
                    L"{efedc989-c396-41ca-83f7-07f845a55724}",
                    [](ICoreWebView2*, ICoreWebView2DownloadStartingEventArgs* args) -> HRESULT {
                        args->put_Cancel(TRUE);
                        return S_OK;
                    });
                    handled = SUCCEEDED(v4->add_DownloadStarting(h, &token)) && handled;
                    keep(h);
                    v4->Release();
                }
                else
                    handled = false;
            }
            {
                // A runtime without this event starts no program of another scheme either: its navigation goes
                // nowhere but the page of the window.
                ICoreWebView2_18* v18 = nullptr;
                if (SUCCEEDED(state->view->QueryInterface(IID_ICoreWebView2_18_of(),
                        reinterpret_cast<void**>(&v18))) && v18)
                {
                    auto* h = make_handler<ICoreWebView2LaunchingExternalUriSchemeEventHandler,
                    ICoreWebView2*, ICoreWebView2LaunchingExternalUriSchemeEventArgs*>(
                    L"{74f712e0-8165-43a9-a13f-0cce597e75df}",
                    [](ICoreWebView2*, ICoreWebView2LaunchingExternalUriSchemeEventArgs* args) -> HRESULT {
                        args->put_Cancel(TRUE);
                        return S_OK;
                    });
                    handled = SUCCEEDED(v18->add_LaunchingExternalUriScheme(h, &token)) && handled;
                    keep(h);
                    v18->Release();
                }
            }
            // A page whose process ended is loaded again.
            {
                auto* h = make_handler<ICoreWebView2ProcessFailedEventHandler, ICoreWebView2*,
                ICoreWebView2ProcessFailedEventArgs*>(L"{79e0aea4-990b-42d9-aa1d-0fcc2e5bc7f1}",
                [](ICoreWebView2* view, ICoreWebView2ProcessFailedEventArgs* args) -> HRESULT {
                    COREWEBVIEW2_PROCESS_FAILED_KIND kind = COREWEBVIEW2_PROCESS_FAILED_KIND_BROWSER_PROCESS_EXITED;
                    args->get_ProcessFailedKind(&kind);
                    if (kind == COREWEBVIEW2_PROCESS_FAILED_KIND_RENDER_PROCESS_EXITED ||
                        kind == COREWEBVIEW2_PROCESS_FAILED_KIND_RENDER_PROCESS_UNRESPONSIVE)
                    {
                        // Three reloads within a minute at most: a page that fails at every load is said so.
                        const ULONGLONG now_ms = GetTickCount64();
                        if (state->reloads == 0 || now_ms - state->reload_from > 60000)
                        {
                            state->reloads = 0;
                            state->reload_from = now_ms;
                        }
                        if (++state->reloads > 3)
                        {
                            fail("webview_failed");
                            return S_OK;
                        }
                        state->ready = false;
                        view->Reload();
                    }
                    else if (kind == COREWEBVIEW2_PROCESS_FAILED_KIND_BROWSER_PROCESS_EXITED)
                    {
                        // Its browser ended: WebView2 starts again once, after this event.
                        if (state->restarted)
                            fail("webview_failed");
                        else
                            PostMessageW(state->hwnd, restart_message, 0, 0);
                    }
                    return S_OK;
                });
                handled = SUCCEEDED(state->view->add_ProcessFailed(h, &token)) && handled;
                keep(h);
            }
            // The messages of the page, from its own address alone.
            {
                auto* h = make_handler<ICoreWebView2WebMessageReceivedEventHandler,
                ICoreWebView2*, ICoreWebView2WebMessageReceivedEventArgs*>(L"{57213f19-00e6-49fa-8e07-898ea01ecbd2}",
                [](ICoreWebView2*, ICoreWebView2WebMessageReceivedEventArgs* args) -> HRESULT {
                    LPWSTR source = nullptr;
                    args->get_Source(&source);
                    const std::string from = source ? narrow(source) : std::string();
                    if (source)
                        CoTaskMemFree(source);
                    if (from.compare(0, std::string(page_origin).size(), page_origin) != 0)
                        return S_OK;
                    const json m = read_message(args);
                    if (m.is_object())
                        on_page_message(m);
                    return S_OK;
                });
                handled = SUCCEEDED(state->view->add_WebMessageReceived(h, &token)) && handled;
                keep(h);
            }
            if (!handled)
            {
                fail("webview_failed");
                return S_OK;
            }
            ICoreWebView2_3* v3 = nullptr;
            const std::string web = join_path(executable_dir(), "web");
            if (!file_exists(join_path(web, "index.html")))
            {
                fail("page_missing");
                return S_OK;
            }
            if (FAILED(state->view->QueryInterface(IID_ICoreWebView2_3_of(), reinterpret_cast<void**>(&v3))) || !v3 ||
                FAILED(v3->SetVirtualHostNameToFolderMapping(host_name, widen(web).c_str(),
                    COREWEBVIEW2_HOST_RESOURCE_ACCESS_KIND_DENY_CORS)))
            {
                if (v3)
                    v3->Release();
                fail("webview_failed");
                return S_OK;
            }
            v3->Release();
            resize_view();
            if (FAILED(state->view->Navigate((std::wstring(L"https://") + host_name + L"/index.html").c_str())))
                fail("webview_failed");
            return S_OK;
        }

        HRESULT on_environment(HRESULT result, ICoreWebView2Environment* environment)
        {
            if (!state || state->ending)
                return S_OK;
            if (FAILED(result) || !environment)
            {
                retry_or_fail("webview_missing");
                return S_OK;
            }
            auto* h = make_handler<ICoreWebView2CreateCoreWebView2ControllerCompletedHandler, HRESULT,
                ICoreWebView2Controller*>(L"{6c4819f3-c9b7-4260-8127-c9f5bde7f68c}", on_controller);
            if (FAILED(environment->CreateCoreWebView2Controller(state->hwnd, h)))
                retry_or_fail("webview_failed");
            h->Release();
            return S_OK;
        }

        // Whether path names a folder that is no link, nor a junction.
        bool plain_folder(const std::wstring& path)
        {
            const DWORD a = GetFileAttributesW(path.c_str());
            return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY) &&
                !(a & FILE_ATTRIBUTE_REPARSE_POINT);
        }

        // A known folder of Windows, empty when it cannot be read.
        std::wstring known_folder(REFKNOWNFOLDERID id)
        {
            PWSTR path = nullptr;
            std::wstring folder;
            if (SUCCEEDED(SHGetKnownFolderPath(id, 0, nullptr, &path)) && path)
                folder = path;
            if (path)
                CoTaskMemFree(path);
            return folder;
        }

        /*
            The profile of WebView2, in the folder of the account: WebView2 runs its browser without elevation, under
            the account, as the window runs (D20), and the browser reads and writes its profile. Empty when it cannot be
            made or a link stands on its way.
        */
        std::wstring profile_folder()
        {
            std::wstring folder = account_folder();
            if (folder.empty())
                return std::wstring();
            folder += L"\\WebView2";
            CreateDirectoryW(folder.c_str(), nullptr);
            return plain_folder(folder) ? folder : std::wstring();
        }

        /*
            WebView2 through its loader, beside the program, loaded by its full path; its profile in its folder
            (profile_folder()), the runtime of WebView2 that the computer or the account holds.
        */
        void start_view()
        {
            const std::wstring loader = widen(join_path(executable_dir(), "WebView2Loader.dll"));
            if (!state->loader)
                state->loader = LoadLibraryExW(loader.c_str(), nullptr,
                    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
            const create_environment_t create = state->loader ? reinterpret_cast<create_environment_t>(
                reinterpret_cast<void*>(GetProcAddress(state->loader, "CreateCoreWebView2EnvironmentWithOptions"))) :
                nullptr;
            const std::wstring data = profile_folder();
            if (!create || data.empty())
            {
                fail("webview_missing");
                return;
            }
            auto* h = make_handler<ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler, HRESULT,
                ICoreWebView2Environment*>(L"{4e8a3389-c9d8-4bd2-b6b5-124fee6cc14d}", on_environment);
            if (FAILED(create(nullptr, data.c_str(), nullptr, h)))
                fail("webview_missing");
            h->Release();
        }

        // What the window says when WebView2 could not start.
        void paint_failure(HWND h)
        {
            PAINTSTRUCT ps;
            HDC dc = BeginPaint(h, &ps);
            RECT r = {};
            GetClientRect(h, &r);
            const bool dark = dark_theme();
            HBRUSH ground = CreateSolidBrush(dark ? RGB(11, 16, 34) : RGB(246, 247, 251));
            FillRect(dc, &r, ground);
            DeleteObject(ground);
            if (state && state->failed)
            {
                const int dpi = static_cast<int>(GetDpiForWindow(h));
                HFONT font = CreateFontW(-MulDiv(15, dpi, 96), 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                    DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH,
                    L"Segoe UI");
                const HGDIOBJ old = SelectObject(dc, font);
                SetBkMode(dc, TRANSPARENT);
                SetTextColor(dc, dark ? RGB(232, 235, 247) : RGB(23, 26, 43));
                RECT text = {r.left + MulDiv(48, dpi, 96), r.top + MulDiv(48, dpi, 96), r.right - MulDiv(48, dpi, 96),
                    r.bottom - MulDiv(48, dpi, 96)};
                const std::wstring words = widen(t(state->failure));
                DrawTextW(dc, words.c_str(), static_cast<int>(words.size()), &text, DT_WORDBREAK | DT_NOPREFIX);
                SelectObject(dc, old);
                DeleteObject(font);
            }
            EndPaint(h, &ps);
        }

        LRESULT CALLBACK window_proc(HWND h, UINT msg, WPARAM wp, LPARAM lp)
        {
            if (msg == show_message())
            {
                // A later start asks for a page: its rank among the pages, nothing else. The start that asks brings
                // the window to the front itself.
                const int page = static_cast<int>(wp);
                if (page >= 0 && page < wm::page_count && state)
                {
                    state->page = wm::page_name(static_cast<wm::page>(page));
                    if (state->ready)
                    {
                        json show = json::object();
                        show["type"] = "show";
                        show["page"] = state->page;
                        send_to_page(show);
                    }
                }
                if (IsIconic(h))
                    ShowWindow(h, SW_RESTORE);
                return 0;
            }
            switch (msg)
            {
                case WM_SIZE:
                    // A minimized window lets WebView2 rest, which draws and runs its page less; a failure leaves the
                    // window to its words.
                    if (state && state->controller)
                        state->controller->put_IsVisible(wp == SIZE_MINIMIZED || state->failed ? FALSE : TRUE);
                    resize_view();
                    return 0;
                case WM_GETMINMAXINFO:
                {
                    // The least size of the page, within the work area of the screen of the window.
                    MINMAXINFO* info = reinterpret_cast<MINMAXINFO*>(lp);
                    const int dpi = static_cast<int>(GetDpiForWindow(h));
                    MONITORINFO monitor = {};
                    monitor.cbSize = sizeof(monitor);
                    GetMonitorInfoW(MonitorFromWindow(h, MONITOR_DEFAULTTONEAREST), &monitor);
                    info->ptMinTrackSize.x = std::min<LONG>(MulDiv(940, dpi, 96),
                        monitor.rcWork.right - monitor.rcWork.left);
                    info->ptMinTrackSize.y = std::min<LONG>(MulDiv(620, dpi, 96),
                        monitor.rcWork.bottom - monitor.rcWork.top);
                    return 0;
                }
                case WM_TIMER:
                    if (wp == restart_timer)
                    {
                        // WebView2 started again, once, a moment after its browser ended.
                        KillTimer(h, restart_timer);
                        if (state && !state->ending)
                        {
                            state->ready = false;
                            state->failed = false;
                            InvalidateRect(h, nullptr, TRUE);
                            close_view();
                            start_view();
                        }
                    }
                    return 0;
                case WM_DPICHANGED:
                {
                    const RECT* r = reinterpret_cast<const RECT*>(lp);
                    SetWindowPos(h, nullptr, r->left, r->top, r->right - r->left, r->bottom - r->top,
                        SWP_NOZORDER | SWP_NOACTIVATE);
                    return 0;
                }
                case WM_SETFOCUS:
                    if (state && state->controller)
                        state->controller->MoveFocus(COREWEBVIEW2_MOVE_FOCUS_REASON_PROGRAMMATIC);
                    return 0;
                case WM_PAINT:
                    paint_failure(h);
                    return 0;
                case WM_ERASEBKGND:
                    return 1;
                case WM_CLOSE:
                    if (state)
                        close_view();
                    DestroyWindow(h);
                    return 0;
                case WM_DESTROY:
                    // The next start of the window needs not wait for this process to end.
                    if (state && state->owns_single)
                    {
                        ReleaseMutex(state->single);
                        state->owns_single = false;
                    }
                    PostQuitMessage(0);
                    return 0;
                default:
                    break;
            }
            if (msg == status_message && state)
            {
                send_state(wp == 1);
                return 0;
            }
            if (msg == restart_message && state && !state->ending)
            {
                // WebView2 starts again, once, two seconds after its browser ended, which lets its profile go.
                state->restarted = true;
                SetTimer(h, restart_timer, 2000, nullptr);
                return 0;
            }
            if (msg == replace_message && state)
            {
                // The window opens again from the new program on the page it showed.
                const std::string page = state->page;
                close_view();
                DestroyWindow(h);
                start(page);
                return 0;
            }
            if (msg == dialog_message)
            {
                std::unique_ptr<json> m(reinterpret_cast<json*>(lp));
                if (state && state->view && m)
                    on_dialog_message(*m);
                return 0;
            }
            if (msg == page_message)
            {
                std::unique_ptr<std::string> text(reinterpret_cast<std::string*>(lp));
                if (state && state->view && text)
                    state->view->PostWebMessageAsString(widen(*text).c_str());
                return 0;
            }
            return DefWindowProcW(h, msg, wp, lp);
        }

        // A path in its long form, for a comparison: the full path of path, its short names written out.
        std::wstring long_path(const std::wstring& path)
        {
            wchar_t full[MAX_PATH * 2] = {}, longer[MAX_PATH * 2] = {};
            const DWORD n = GetFullPathNameW(path.c_str(), MAX_PATH * 2, full, nullptr);
            if (n == 0 || n >= MAX_PATH * 2)
                return path;
            const DWORD m = GetLongPathNameW(full, longer, MAX_PATH * 2);
            return m == 0 || m >= MAX_PATH * 2 ? std::wstring(full) : std::wstring(longer);
        }

        bool same_path(const std::wstring& a, const std::wstring& b)
        {
            const std::wstring x = long_path(a), y = long_path(b);
            return !x.empty() && x.size() == y.size() && CompareStringOrdinal(x.c_str(), static_cast<int>(x.size()),
                y.c_str(), static_cast<int>(y.size()), TRUE) == CSTR_EQUAL;
        }

        // The program of the component in the folder of the service as its manager registered it, empty when the
        // component is not installed.
        std::wstring installed_program()
        {
            const std::wstring folder = win::service_folder();
            return folder.empty() ? std::wstring() : folder + L"\\albireo-training.exe";
        }

        // Whether w is shown by this program or by the installed one.
        bool shown_by_us(HWND w)
        {
            DWORD process = 0;
            if (!GetWindowThreadProcessId(w, &process))
                return false;
            const HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, process);
            if (!h)
                return false;
            wchar_t image[MAX_PATH * 2] = {};
            DWORD size = MAX_PATH * 2;
            const bool read = QueryFullProcessImageNameW(h, 0, image, &size) != FALSE;
            CloseHandle(h);
            if (!read)
                return false;
            const std::wstring installed = installed_program();
            return same_path(image, widen(executable_path())) || (!installed.empty() && same_path(image, installed));
        }

        // Whether the process of w runs elevated: 1 yes, 0 no, -1 when its token cannot be read.
        int elevated_window(HWND w)
        {
            DWORD process = 0;
            if (!GetWindowThreadProcessId(w, &process))
                return -1;
            const HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, process);
            if (!h)
                return -1;
            int answer = -1;
            HANDLE token = nullptr;
            if (OpenProcessToken(h, TOKEN_QUERY, &token))
            {
                TOKEN_ELEVATION e = {};
                DWORD size = 0;
                if (GetTokenInformation(token, TokenElevation, &e, sizeof(e), &size))
                    answer = e.TokenIsElevated ? 1 : 0;
                CloseHandle(token);
            }
            CloseHandle(h);
            return answer;
        }

        struct window_search
        {
            const wchar_t* name;
            int elevation;      // 1: the window of an elevated process alone, 0: of an unelevated one, -1: either
            HWND found;
        };

        // Whether w is a window of the class searched that this program or the installed one shows, at the level
        // searched.
        bool searched(HWND w, const window_search& search)
        {
            wchar_t name[64] = {};
            return GetClassNameW(w, name, 64) > 0 && std::wcscmp(name, search.name) == 0 && shown_by_us(w) &&
                (search.elevation < 0 || elevated_window(w) == search.elevation);
        }

        BOOL CALLBACK find_window(HWND w, LPARAM lp)
        {
            window_search* search = reinterpret_cast<window_search*>(lp);
            if (!searched(w, *search))
                return TRUE;
            search->found = w;
            return FALSE;
        }

        /*
            The window of a class that this program or the installed one shows at the level of this process, among
            every window of that class: without elevation, unless every program of the session runs with the one
            token of an administrator (split_elevated()); a window of another program that took the name of the class
            hides none of ours.
        */
        HWND window_of(const wchar_t* name)
        {
            window_search search = {name, elevated() && !split_elevated() ? 1 : 0, nullptr};
            EnumWindows(find_window, reinterpret_cast<LPARAM>(&search));
            return search.found;
        }

        /*
            The window of the icon of the session: one that this program or the installed one shows, in an unelevated
            process, so that what it opens runs with the rights of the user; at the top level, or among the windows of
            messages alone, where the first builds of the icon made it. Null when none runs.
        */
        HWND tray_window()
        {
            window_search search = {tray_class, 0, nullptr};
            EnumWindows(find_window, reinterpret_cast<LPARAM>(&search));
            for (HWND w = nullptr; !search.found && (w = FindWindowExW(HWND_MESSAGE, w, tray_class, nullptr));)
                if (searched(w, search))
                    search.found = w;
            return search.found;
        }
    }

    bool start(const std::string& page)
    {
        const std::wstring exe = widen(executable_path());
        const std::wstring params = L"--window" +
            (page_index(page) >= 0 ? L" --page " + widen(page) : std::wstring());
        SHELLEXECUTEINFOW info = {};
        info.cbSize = sizeof(info);
        info.fMask = SEE_MASK_NOASYNC;
        info.lpVerb = L"open";
        info.lpFile = exe.c_str();
        info.lpParameters = params.c_str();
        info.nShow = SW_SHOWNORMAL;
        /*
            The window started on a request of the user takes the foreground the caller holds: the process does not
            exist yet, so that the right goes to the next process that asks for it, which the start makes at once.
        */
        AllowSetForegroundWindow(ASFW_ANY);
        return ShellExecuteExW(&info) != FALSE;
    }

    bool elevated_outside()
    {
        if (!elevated())
            return false;
        const std::wstring installed = installed_program();
        return installed.empty() || !same_path(installed, widen(executable_path()));
    }

    int change_accelerator(const std::string& value, HWND owner)
    {
        const std::wstring exe = installed_program();
        if (exe.empty())
            return -1;
        const std::wstring params = L"--accelerator " + widen(value);
        // The prompt of the elevation is work of the shell, which asks for COM in a single-threaded apartment.
        const HRESULT com = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
        SHELLEXECUTEINFOW info = {};
        info.cbSize = sizeof(info);
        info.fMask = SEE_MASK_NOCLOSEPROCESS | SEE_MASK_NOASYNC;
        // The prompt of the elevation belongs to the window of the icon, which the menu just brought to the front.
        info.hwnd = owner;
        info.lpVerb = L"runas";
        info.lpFile = exe.c_str();
        info.lpParameters = params.c_str();
        info.nShow = SW_HIDE;
        int code = -1;
        if (ShellExecuteExW(&info) && info.hProcess)
        {
            DWORD ended = 1;
            if (WaitForSingleObject(info.hProcess, 3 * 60 * 1000) == WAIT_OBJECT_0 &&
                    GetExitCodeProcess(info.hProcess, &ended))
                code = static_cast<int>(ended);
            CloseHandle(info.hProcess);
        }
        if (SUCCEEDED(com))
            CoUninitialize();
        return code;
    }

    int set_accelerator(const std::wstring& value)
    {
        if (!elevated() || (value != L"auto" && value != L"cpu" && value != L"cpu-avx2" && value != L"cuda" &&
                value != L"openvino"))
            return 2;
        json q = json::object(), answer;
        q["type"] = "accelerator";
        q["value"] = narrow(value);
        if (!win::ask_service(q, answer))
            return 1;
        return answer["ok"].as_bool(false) ? 0 : 1;
    }

    int confirm(const std::wstring& name)
    {
        // The program of the folder of the installed component alone, elevated: wWinMain() refused a copy elsewhere.
        if (!elevated() || name.size() != 32 || name.find_first_not_of(L"0123456789abcdef") != std::wstring::npos)
            return 2;
        const wm::language l = windows_language();
        json ask = json::object(), taken;
        ask["type"] = "staged_take";
        ask["id"] = narrow(name);
        const bool reached = win::ask_service(ask, taken);
        const ULONGLONG taken_at = GetTickCount64();
        // What the administrator reads when the change cannot be shown: gone, or not one of the pages.
        const auto refuse = [&](const char* key, const std::string& why) {
            MessageBoxW(nullptr, widen(wm::text(key, l) + (why.empty() ? "" : "\n\n" + why)).c_str(),
                L"Albireo-Training", MB_OK | MB_ICONWARNING | MB_TOPMOST | MB_SETFOREGROUND);
            return 1;
        };
        if (!reached)
            return refuse("confirm_gone", wm::text("no_service", l));
        if (taken.contains("error"))
            return refuse("confirm_gone", taken["error"].as_string());
        // What the service ends the change with, once the administrator decided, and why it was refused unseen.
        const auto end = [&](bool declined, const json& replies, const std::string& reason) {
            json done = json::object(), reply;
            done["type"] = "staged_done";
            done["id"] = narrow(name);
            done["declined"] = declined;
            done["replies"] = replies;
            if (!reason.empty())
                done["reason"] = reason;
            return win::ask_service(done, reply) && !reply.contains("error");
        };
        /*
            An action of the pages that an administrator confirms, and requests of the types its window builds, no
            more of them than it sends (staged_actions()): anything else is declined unseen. The service checks each
            request again when it comes.
        */
        const std::string action = taken["action"].as_string();
        const json& requests = taken["requests"];
        const auto known = staged_actions().find(action);
        bool formed = known != staged_actions().end() && requests.is_array() && requests.size() >= 1 &&
            requests.size() <= known->second.most;
        for (const json& q : requests.elements())
            formed = formed && q.is_object() && known->second.types.count(q["type"].as_string()) > 0;
        if (!formed)
        {
            end(true, json::array(), "malformed");
            return refuse("confirm_malformed", std::string());
        }
        /*
            What the service holds now under the members of a policy or of the resources, and under the folders of the
            account or the address of the relay that the service gave with the change, against which the dialog says
            what changes. A policy or rules of the activity built over other settings than those shown, and values
            that do not fit their action (staged_values_fit()), are declined unseen: what the dialog shows is what the
            service applies.
        */
        json status = json::object(), current;
        status["type"] = "status";
        if (!win::ask_service(status, current))
        {
            end(true, json::array(), "no_service");
            return refuse("no_service", std::string());
        }
        json befores = json::array();
        bool changed = false, fitting = true;
        const json& given = taken;
        size_t k = 0;
        for (const json& q : requests.elements())
        {
            const std::string type = q["type"].as_string();
            json before = given["befores"][k++];
            if (type == "policy" || type == "resources")
            {
                const json& now = current[type == "policy" ? "policy" : "resources"];
                changed = changed || !now.is_object() || q["base"].as_string() != settings_base(now);
                before = json::object();
                before[type == "policy" ? "policy" : "settings"] = now;
            }
            else if (type == "account_folders" || type == "relay")
            {
                // The folders of the account or the address of the relay as the service holds them now.
                changed = changed || !before.is_object() || q["base"].as_string() != before["base"].as_string();
            }
            std::string why;
            fitting = fitting && staged_values_fit(action, q, current["relay"]["url"].as_string(), why);
            befores.push_back(before.is_object() ? before : json());
        }
        if (!fitting)
        {
            end(true, json::array(), "malformed");
            return refuse("confirm_malformed", std::string());
        }
        if (changed)
        {
            end(true, json::array(), "changed");
            return refuse("confirm_changed", std::string());
        }
        /*
            The administrator decides within the time the service gives, a quarter of a minute kept for the change to
            begin: the dialog closes as a refusal then.
        */
        const long long seconds = std::max(60LL, std::min(static_cast<long long>(decide_ms / 1000),
            taken["decide_seconds"].as_int(600))) - 15;
        const ULONGLONG until = taken_at + static_cast<ULONGLONG>(seconds) * 1000;
        const std::string text = confirmation_text(action, taken["account"].as_string(), requests, befores, l);
        DWORD desktop_error = ERROR_SUCCESS;
        const decision d = text.empty() ? decision::yes : confirm_change(widen(text), until, l, desktop_error);
        if (d == decision::no_desktop)
        {
            end(true, json::array(), "no_desktop");
            const std::string said = wm::say("confirm_no_desktop", l, {{"{e}", std::to_string(desktop_error)}});
            MessageBoxW(nullptr, widen(said).c_str(), L"Albireo-Training", MB_OK | MB_ICONWARNING | MB_TOPMOST |
                MB_SETFOREGROUND);
            return 1;
        }
        if (d == decision::no)
        {
            end(true, json::array(), std::string());
            return 1;
        }
        // Confirmed in time: the service begins the change, which it refuses once that time passed.
        json begin = json::object(), begun;
        begin["type"] = "staged_begin";
        begin["id"] = narrow(name);
        if (!win::ask_service(begin, begun))
            return refuse("confirm_gone", wm::text("no_service", l));
        // A change the service begins no more ends declined, so that the window does not wait for this message.
        if (begun.contains("error"))
        {
            end(true, json::array(), std::string());
            return refuse("confirm_gone", begun["error"].as_string());
        }
        // A request the service did not answer is said with the replies, so that no one reads the change as done.
        json replies;
        if (!send_requests(requests, replies))
        {
            json none = json::object();
            none["error"] = wm::text("no_service", l);
            replies.push_back(none);
        }
        /*
            The replies go back as the texts of their JSON, within what a request of the pipe carries (64 KiB): a reply
            too long, then every reply while the whole stays too long, keeps what the window reads of it, its error,
            its success, whether a forced end is possible and the fingerprint of a master.
        */
        const auto essential = [](const json& r) {
            json kept = json::object();
            for (const char* member : {"error", "ok", "force_possible", "fingerprint"})
                if (r.contains(member))
                    kept[member] = r[member];
            return kept;
        };
        const auto texts_of = [&](bool shortened) {
            json texts = json::array();
            for (const json& r : replies.elements())
                texts.push_back(shortened || r.dump().size() > 16384 ? essential(r).dump() : r.dump());
            return texts;
        };
        json texts = texts_of(false);
        if (texts.dump().size() > 60000)
            texts = texts_of(true);
        end(false, texts, std::string());
        return 0;
    }

    int run(HINSTANCE instance, const std::wstring& arguments)
    {
        std::string page = "overview";
        const size_t at = arguments.find(L"--page ");
        if (at != std::wstring::npos)
        {
            std::wstring w = arguments.substr(at + 7);
            const size_t end = w.find(L' ');
            if (end != std::wstring::npos)
                w = w.substr(0, end);
            if (page_index(narrow(w)) >= 0)
                page = narrow(w);
        }
        /*
            The window runs without elevation (D20): a start elevated by the prompt of Windows, whose logon holds a
            limited token beside, asks the icon of the session to open the window with the rights of its user, or
            says where to open it, and ends. With the prompt of Windows turned off, or for the account Administrator
            of Windows, whose programs all run with the one token they have, the window opens as it is, each change
            still shown to the administrator in the dialog of the elevated program. A change that needs the rights of
            an administrator asks for them when it is confirmed (through_administrator()).
        */
        if (elevated() && split_elevated())
        {
            if (!ask_tray(tray_open_window, static_cast<WPARAM>(page_index(page))))
                MessageBoxW(nullptr, widen(wm::text("window_unelevated", windows_language())).c_str(),
                    L"Albireo-Training", MB_OK | MB_ICONINFORMATION);
            return 0;
        }
        /*
            One window in a session, which owns its mutex until it ends: a start while another one holds it waits for
            its window, five seconds at most, and asks it for the page.
        */
        const HANDLE single = CreateMutexW(nullptr, TRUE, L"Local\\AlbireoTraining-window");
        bool owned = single && GetLastError() != ERROR_ALREADY_EXISTS;
        if (single && !owned)
        {
            const DWORD taken = WaitForSingleObject(single, 0);
            owned = taken == WAIT_OBJECT_0 || taken == WAIT_ABANDONED;
        }
        const auto let_go = [&]() {
            if (single)
            {
                if (owned)
                    ReleaseMutex(single);
                CloseHandle(single);
            }
        };
        if (single && !owned)
            for (int i = 0; i < 50; ++i)
            {
                if (window_of(user_class))
                    break;
                Sleep(100);
            }
        if (const HWND open = window_of(user_class))
        {
            DWORD process = 0;
            if (GetWindowThreadProcessId(open, &process))
                AllowSetForegroundWindow(process);
            PostMessageW(open, show_message(), static_cast<WPARAM>(page_index(page)), 0);
            SetForegroundWindow(open);
            let_go();
            return 0;
        }
        if (FAILED(CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE)))
        {
            let_go();
            return 1;
        }
        window_state ws;
        state = &ws;
        ws.language = windows_language();
        ws.page = page;
        ws.single = single;
        ws.owns_single = owned;
        WNDCLASSW wc = {};
        wc.style = CS_HREDRAW | CS_VREDRAW;
        wc.lpfnWndProc = window_proc;
        wc.hInstance = instance;
        wc.hIcon = LoadIconW(instance, MAKEINTRESOURCEW(IDI_APP));
        wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
        wc.lpszClassName = user_class;
        RegisterClassW(&wc);
        // Made on the screen of the pointer, whose scale it takes, then set to three quarters of its work area,
        // centered on it, the least size of the window kept.
        POINT cursor = {};
        GetCursorPos(&cursor);
        MONITORINFO monitor = {};
        monitor.cbSize = sizeof(monitor);
        GetMonitorInfoW(MonitorFromPoint(cursor, MONITOR_DEFAULTTONEAREST), &monitor);
        const RECT work = monitor.rcWork;
        const std::wstring title = widen(ALBIREO_TRAINING_PRODUCT_NAME);
        ws.hwnd = CreateWindowExW(0, wc.lpszClassName, title.c_str(), WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN,
            work.left, work.top, 640, 480, nullptr, nullptr, instance, nullptr);
        if (!ws.hwnd)
        {
            state = nullptr;
            CoUninitialize();
            let_go();
            return 1;
        }
        {
            const int dpi = static_cast<int>(GetDpiForWindow(ws.hwnd));
            const int work_width = work.right - work.left, work_height = work.bottom - work.top;
            const int width = std::min(work_width, std::max(work_width * 3 / 4, MulDiv(940, dpi, 96)));
            const int height = std::min(work_height, std::max(work_height * 3 / 4, MulDiv(620, dpi, 96)));
            SetWindowPos(ws.hwnd, nullptr, work.left + (work_width - width) / 2, work.top + (work_height - height) / 2,
                width, height, SWP_NOZORDER | SWP_NOACTIVATE);
        }
        // The later starts of the session ask the window for a page, whatever their level.
        ChangeWindowMessageFilterEx(ws.hwnd, show_message(), MSGFLT_ALLOW, nullptr);
        if (dark_theme())
        {
            const BOOL dark = TRUE;
            DwmSetWindowAttribute(ws.hwnd, 20, &dark, sizeof(dark));
        }
        const HICON big = static_cast<HICON>(LoadImageW(instance, MAKEINTRESOURCEW(IDI_APP), IMAGE_ICON,
            GetSystemMetrics(SM_CXICON), GetSystemMetrics(SM_CYICON), LR_DEFAULTCOLOR));
        const HICON small_icon = static_cast<HICON>(LoadImageW(instance, MAKEINTRESOURCEW(IDI_APP), IMAGE_ICON,
            GetSystemMetrics(SM_CXSMICON), GetSystemMetrics(SM_CYSMICON), LR_DEFAULTCOLOR));
        if (big) SendMessageW(ws.hwnd, WM_SETICON, ICON_BIG, reinterpret_cast<LPARAM>(big));
        if (small_icon) SendMessageW(ws.hwnd, WM_SETICON, ICON_SMALL, reinterpret_cast<LPARAM>(small_icon));
        ShowWindow(ws.hwnd, SW_SHOWNORMAL);
        SetForegroundWindow(ws.hwnd);
        start_view();
        ws.reader = std::thread(reader_loop);
        ws.worker = std::thread([&ws] { actions_loop(ws.actions, ws.worker_handle, ws.worker_done); });
        ws.changer = std::thread([&ws] { actions_loop(ws.changes, ws.changer_handle, ws.changer_done); });
        MSG m;
        while (GetMessageW(&m, nullptr, 0, 0) > 0)
        {
            TranslateMessage(&m);
            DispatchMessageW(&m);
        }
        {
            // Under the lock of the actions, so that their thread never sleeps past the end.
            std::lock_guard<std::mutex> lock(ws.actions_m);
            ws.ending = true;
        }
        ws.actions_cv.notify_all();
        /*
            The requests under way end at once: a service that does not answer keeps no window process alive. The
            threads that have not ended ten seconds after the close end with the process.
        */
        const ULONGLONG deadline = GetTickCount64() + 10000;
        const auto end_thread = [&](std::thread& t, std::atomic<void*>& handle, std::atomic<bool>& done) {
            while (t.joinable() && !done)
            {
                if (GetTickCount64() >= deadline)
                {
                    if (ws.owns_single)
                        ReleaseMutex(single);
                    ExitProcess(0);
                }
                if (void* h = handle.load())
                    CancelSynchronousIo(static_cast<HANDLE>(h));
                Sleep(20);
            }
            if (t.joinable())
                t.join();
            if (void* h = handle.exchange(nullptr))
                CloseHandle(static_cast<HANDLE>(h));
        };
        end_thread(ws.reader, ws.reader_handle, ws.reader_done);
        end_thread(ws.worker, ws.worker_handle, ws.worker_done);
        end_thread(ws.changer, ws.changer_handle, ws.changer_done);
        // The messages that carried a copy and that no loop reads any more.
        MSG left;
        while (PeekMessageW(&left, nullptr, page_message, dialog_message, PM_REMOVE))
        {
            if (left.message == page_message)
                delete reinterpret_cast<std::string*>(left.lParam);
            else if (left.message == dialog_message)
                delete reinterpret_cast<json*>(left.lParam);
        }
        close_view();
        ws.hwnd = nullptr;
        state = nullptr;
        if (big) DestroyIcon(big);
        if (small_icon) DestroyIcon(small_icon);
        CoUninitialize();
        if (ws.owns_single)
            ReleaseMutex(single);
        if (single)
            CloseHandle(single);
        return 0;
    }
}
}
}
