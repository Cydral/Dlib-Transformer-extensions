// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "window_host.h"

#include <objbase.h>
#include <aclapi.h>
#include <dwmapi.h>
#include <sddl.h>
#include <shellapi.h>
#include <shlobj.h>
#include <shobjidl.h>
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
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
#include "../core/policy.h"
#include "model/layout.h"
#include "model/lists.h"
#include "model/requests.h"
#include "model/texts.h"
#include "model/view.h"
#include "admin_token.h"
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
        const wchar_t* const admin_class = L"AlbireoTrainingAdminWindow";
        // The page is served under this name, which resolves nowhere else (RFC 2606).
        const wchar_t* const host_name = L"albireo-training.example";
        const char* const page_origin = "https://albireo-training.example/";
        // What the threads of the window hand to its thread: a new status, a message for the page, and the end of
        // a window whose program an update replaced.
        const UINT status_message = WM_APP + 20;
        const UINT page_message = WM_APP + 21;
        const UINT replace_message = WM_APP + 22;
        // A message of the page whose answer opens a dialog of Windows or the prompt of the elevation, handled
        // after the event of WebView2 that brought it: WebView2 takes no nested loop of messages in its events.
        const UINT dialog_message = WM_APP + 23;
        // WebView2 starts again once after its browser ended, outside the event that said so.
        const UINT restart_message = WM_APP + 24;
        // The timers of the window: the start of WebView2 again, two seconds after its browser ended, so that the
        // former browser lets its profile go; the look at the inputs of the window of an administrator.
        const UINT_PTR restart_timer = 1;
        const UINT_PTR idle_timer = 2;
        // The window of an administrator gives its place back to the window of the user after ten minutes without an
        // input of its page.
        const ULONGLONG admin_idle_ms = 10 * 60 * 1000;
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

        /*
            The options of the environment of WebView2, as the class of its SDK gives them
            (WebView2EnvironmentOptions.h, which needs WRL): the arguments given to its browser, the version of the
            runtime that the SDK of the build matches (TRAINING_WEBVIEW2_TARGET of cmake/webview2.cmake, beside the
            version of the SDK it pins), no language and no sign-on through the account of Windows.
            The loader leaves the variables WEBVIEW2_* of an elevated process aside: the window of an administrator
            gives the arguments of its browser here.
        */
        class environment_options : public ICoreWebView2EnvironmentOptions
        {
        public:
            explicit environment_options(const wchar_t* arguments) : arguments_(arguments) {}
            HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** out) override
            {
                if (!out)
                    return E_POINTER;
                if (IsEqualIID(riid, IID_IUnknown) ||
                    IsEqualIID(riid, iid_of(L"{2fde08a8-1e9a-4766-8c05-95a9ceb9d1c5}")))
                {
                    *out = static_cast<ICoreWebView2EnvironmentOptions*>(this);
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
            HRESULT STDMETHODCALLTYPE get_AdditionalBrowserArguments(LPWSTR* value) override
            {
                return give(&arguments_, value);
            }
            HRESULT STDMETHODCALLTYPE put_AdditionalBrowserArguments(LPCWSTR value) override
            {
                arguments_ = value ? value : L"";
                return S_OK;
            }
            HRESULT STDMETHODCALLTYPE get_Language(LPWSTR* value) override
            {
                return give(language_set_ ? &language_ : nullptr, value);
            }
            HRESULT STDMETHODCALLTYPE put_Language(LPCWSTR value) override
            {
                language_set_ = value != nullptr;
                language_ = value ? value : L"";
                return S_OK;
            }
            HRESULT STDMETHODCALLTYPE get_TargetCompatibleBrowserVersion(LPWSTR* value) override
            {
                return give(&target_, value);
            }
            HRESULT STDMETHODCALLTYPE put_TargetCompatibleBrowserVersion(LPCWSTR value) override
            {
                target_ = value ? value : L"";
                return S_OK;
            }
            HRESULT STDMETHODCALLTYPE get_AllowSingleSignOnUsingOSPrimaryAccount(BOOL* allow) override
            {
                if (!allow)
                    return E_POINTER;
                *allow = sign_on_;
                return S_OK;
            }
            HRESULT STDMETHODCALLTYPE put_AllowSingleSignOnUsingOSPrimaryAccount(BOOL allow) override
            {
                sign_on_ = allow;
                return S_OK;
            }
        private:
            virtual ~environment_options() = default;
            // A copy of a text in memory of COM, which its caller frees; null for a text never given.
            static HRESULT give(const std::wstring* text, LPWSTR* value)
            {
                if (!value)
                    return E_POINTER;
                *value = nullptr;
                if (!text)
                    return S_OK;
                const size_t bytes = (text->size() + 1) * sizeof(wchar_t);
                *value = static_cast<LPWSTR>(CoTaskMemAlloc(bytes));
                if (!*value)
                    return E_OUTOFMEMORY;
                std::memcpy(*value, text->c_str(), bytes);
                return S_OK;
            }
            std::atomic<ULONG> references_{1};
            std::wstring arguments_;
            std::wstring language_;
            bool language_set_ = false;
            std::wstring target_ = L"" ALBIREO_TRAINING_WEBVIEW2_TARGET;
            BOOL sign_on_ = FALSE;
        };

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

        // A listing of a folder that the page of an administrator asked for.
        struct browse_request
        {
            long long id = 0;
            std::string path;
            bool files = false;
            bool too_long = false;      // a path beyond path_bytes, or with a character of control: refused
        };

        struct window_state
        {
            HWND hwnd = nullptr;
            bool administrator = false;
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
            std::atomic<int> actions_open{0};   // the actions queued or running, which the idle close waits for
            HANDLE single = nullptr;        // the mutex of the window of its mode in the session
            bool owns_single = false;       // whether this window owns it, which it gives back at its end
            bool give_back = false;         // the window of an administrator ends unused: the one of the user returns
            ULONGLONG last_input = 0;       // the last input of the page, which the window of an administrator weighs
            std::thread reader;
            // The actions run one at a time, in their order, on a thread of their own.
            std::mutex actions_m;
            std::condition_variable actions_cv;
            std::deque<std::function<void()>> actions;
            // The listing asked last, which waits for the thread of the actions, and whether a job of the queue will
            // take it: one listing waits at most, whatever the clicks.
            browse_request browse_next;
            bool browse_queued = false;
            std::thread worker;
            // The handles of the threads of the readings and of the actions, whose requests to the service a close
            // of the window cancels, and whether each ended.
            std::atomic<void*> reader_handle{nullptr}, worker_handle{nullptr};
            std::atomic<bool> reader_done{false}, worker_done{false};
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
            choices.administrator = state->administrator;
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

        // The members of the policy the window shows, over the policy the service holds now; empty when the policy
        // changed since the page read it.
        bool merged_policy(const json& fields, const std::string& read, json& policy, std::string& refusal,
            json* base = nullptr)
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
            if (base)
                *base = current["policy"];
            for (const auto& kv : fields.items())
                policy[kv.first] = kv.second;
            if (policy["import_folder"].as_string().empty())
                policy.erase("import_folder");
            return true;
        }

        /*
            What the window of an administrator asks of the icon of the session (tray_open_link, tray_open_window),
            which opens it with the rights of its user: the elevated window starts no program and calls no other one,
            so that nothing runs with its rights and no object of another process reaches it. The icon is the one of
            the installed program; false when none runs in the session.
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

        // The dialog of confirm_dialog(): its text in a field that scrolls, Cancel by default.
        INT_PTR CALLBACK confirm_proc(HWND dialog, UINT message, WPARAM w, LPARAM l)
        {
            if (message == WM_INITDIALOG)
            {
                SetDlgItemTextW(dialog, 100, reinterpret_cast<const wchar_t*>(l));
                SetFocus(GetDlgItem(dialog, IDCANCEL));
                return FALSE;
            }
            if (message == WM_COMMAND && (LOWORD(w) == IDOK || LOWORD(w) == IDCANCEL))
            {
                EndDialog(dialog, LOWORD(w));
                return TRUE;
            }
            return FALSE;
        }

        /*
            A dialog of this program, modal over owner, built in memory: text read whole in a read-only field that
            scrolls, and two buttons, yes and no, no being the default one that Enter and Escape answer. True for yes.
        */
        bool confirm_dialog(HWND owner, const std::wstring& title, const std::wstring& text, const std::wstring& yes,
            const std::wstring& no)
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
            dword(DS_SETFONT | DS_MODALFRAME | DS_CENTER | WS_POPUP | WS_CAPTION | WS_SYSMENU);
            dword(0);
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
            return DialogBoxIndirectParamW(GetModuleHandleW(nullptr), reinterpret_cast<LPCDLGTEMPLATEW>(t.data()),
                owner, confirm_proc, reinterpret_cast<LPARAM>(text.c_str())) == IDOK;
        }

        /*
            WebView2 runs its browser without elevation, under the account, whatever the rights of the program that
            hosts it: the page of the window of an administrator runs as the programs of the account do, which may
            drive it. What changes something reaches the service only once the administrator confirmed it in a
            dialog of this window, which no program without elevation can answer nor send keys to (D15): the dialog
            names the action and every value of the requests this window built, none cut, a policy or resources by
            what changes against the values the service holds now (wm::request_lines()), Cancel by default.
            befores: for each request, what the service holds now under its members, or a null value.
        */
        bool confirmed_by_administrator(const std::string& action, const json& requests, const json& befores)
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
                for (const std::string& line : wm::request_lines(q, state->language, before))
                    details += line + "\r\n";
            }
            if (details.empty())
                return true;
            const std::wstring text = widen(wm::say("admin_confirm", state->language, {{"{a}", t(action)}}) +
                "\r\n\r\n" + t("admin_confirm_detail") + "\r\n" + details);
            return confirm_dialog(state->hwnd, L"Albireo-Training", text, widen(t("admin_confirm_yes")),
                widen(t("admin_confirm_no")));
        }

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
                // The window of an administrator starts nothing itself: the icon of the session opens the address, with
                // the rights of its user, so that no browser runs with the rights of the window.
                const std::string address = action == "open_site" ? ALBIREO_TRAINING_WEBSITE_URL :
                    ALBIREO_TRAINING_PROJECT_URL;
                const bool opened = state->administrator ? ask_tray(tray_open_link, action == "open_site" ? 1 : 2) :
                    reinterpret_cast<INT_PTR>(ShellExecuteW(nullptr, L"open", widen(address).c_str(), nullptr,
                        nullptr, SW_SHOWNORMAL)) > 32;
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
            if (administrator_only && !state->administrator)
            {
                post_to_page(result(id, false, t("ui_needs_admin")).dump());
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
            f.folders_known = m["folders_known"].as_bool(false);
            const wm::action_requests a = wm::requests_of(action, f, status);
            if (!a.refusal.empty())
            {
                answer = result(id, false, t(a.refusal));
                if (!a.row.empty())
                    answer["row"] = a.row;
                post_to_page(answer.dump());
                return;
            }
            // The requests as they go to the service: a policy over the one the service holds now. befores: what the
            // service holds now under the members of each, which the confirmation of an administrator compares.
            json requests = json::array(), befores = json::array();
            for (json q : a.requests.elements())
            {
                const std::string type = q["type"].as_string();
                json before;
                if (type == "policy")
                {
                    json policy, base;
                    std::string refusal;
                    if (!merged_policy(q["fields"], q["read"].as_string(), policy, refusal, &base))
                    {
                        post_to_page(result(id, false, t(refusal)).dump());
                        return;
                    }
                    json p = json::object();
                    p["type"] = "policy";
                    p["policy"] = policy;
                    q = p;
                    before = json::object();
                    before["policy"] = base;
                }
                else if (type == "resources" && status["resources"].is_object())
                {
                    before = json::object();
                    before["settings"] = status["resources"];
                }
                if (m["force"].as_bool(false) && (type == "master_purge" || type == "student_leave"))
                    q["force"] = true;
                requests.push_back(q);
                befores.push_back(before);
            }
            if (state->administrator && !confirmed_by_administrator(action, requests, befores))
            {
                post_to_page(result(id, false, t("admin_declined")).dump());
                return;
            }
            std::string said, detail;
            bool ok = true;
            for (const json& q : requests.elements())
            {
                const std::string type = q["type"].as_string();
                json reply;
                if (!win::ask_service(q, reply))
                {
                    post_to_page(result(id, false, t("no_service")).dump());
                    return;
                }
                if (reply.contains("error"))
                {
                    ok = false;
                    detail = reply["error"].as_string();
                    if (reply["force_possible"].as_bool(false))
                    {
                        answer = result(id, false, t("force"));
                        answer["detail"] = detail;
                        answer["force"] = true;
                        post_to_page(answer.dump());
                        return;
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
                    answer = result(id, true, t("selftest_done"));
                    answer["report"] = selftest_report(reply);
                    answer["detail"] = reply.dump_formatted(2);
                    post_to_page(answer.dump());
                    return;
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
            if (!ok)
            {
                answer = result(id, false, t("action_failed"));
                answer["detail"] = detail;
            }
            else
            {
                answer = result(id, true, !said.empty() ? said : !a.note.empty() ? t(a.note) : t("done"));
                if (!detail.empty())
                    answer["detail"] = detail;
            }
            post_to_page(answer.dump());
            // The state the action changed shows at once.
            state->refresh = true;
        }

        void queue_action(const json& m)
        {
            ++state->actions_open;
            {
                std::lock_guard<std::mutex> lock(state->actions_m);
                state->actions.push_back([m] {
                    run_action(m);
                    --state->actions_open;
                });
            }
            state->actions_cv.notify_one();
        }

        // The actions, one at a time.
        void actions_loop()
        {
            state->worker_handle = this_thread();
            for (;;)
            {
                std::function<void()> next;
                {
                    std::unique_lock<std::mutex> lock(state->actions_m);
                    state->actions_cv.wait(lock, [] { return state->ending || !state->actions.empty(); });
                    if (state->ending)
                        break;
                    next = std::move(state->actions.front());
                    state->actions.pop_front();
                }
                next();
            }
            state->worker_done = true;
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

        // A name of the file system in UTF-8; false for a name holding a lone surrogate, which no text gives back as
        // it is, so that two names never show alike.
        bool name_text(const wchar_t* w, size_t n, std::string& out)
        {
            out.clear();
            if (n == 0 || n > 4096)
                return n == 0;
            const int size = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, w, static_cast<int>(n), nullptr, 0,
                nullptr, nullptr);
            if (size <= 0)
                return false;
            out.resize(static_cast<size_t>(size));
            return WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, w, static_cast<int>(n), &out[0], size, nullptr,
                nullptr) == size;
        }

        // A listing that refuses the path asked.
        json refused_listing()
        {
            json out = json::object();
            out["type"] = "listing";
            out["path"] = std::string();
            out["parent"] = std::string();
            out["folders"] = json::array();
            out["files"] = json::array();
            out["error"] = true;
            return out;
        }

        // Whether path names a folder that is no link, nor a junction.
        bool plain_folder(const std::wstring& path);

        /*
            What the page of the window of an administrator shows of a folder, which opens no dialog of Windows: the
            fixed and removable drives of the computer for an empty path; otherwise the folders of a folder of such a
            drive and, for a file, its files, by their names, links and the entries of the system left out, 2000 at
            most in the order of their names, truncated true when more were there. The path is the full path of a
            folder whose every folder on the way is a folder itself, neither a link nor a junction: the folder is
            opened as itself, its final path checked against the one asked, and read through that handle, so that no
            link put in its place meanwhile is followed. Any other path is refused.
        */
        json listing_of(const std::string& path, bool files)
        {
            json out = json::object(), folders = json::array(), names = json::array();
            out["type"] = "listing";
            out["path"] = std::string();
            out["parent"] = std::string();
            if (path.empty())
            {
                const DWORD drives = GetLogicalDrives();
                for (int d = 0; d < 26; ++d)
                {
                    if (!(drives & (1u << d)))
                        continue;
                    const std::wstring root = std::wstring(1, static_cast<wchar_t>(L'A' + d)) + L":\\";
                    const UINT type = GetDriveTypeW(root.c_str());
                    if (type == DRIVE_FIXED || type == DRIVE_REMOVABLE)
                        folders.push_back(narrow(root));
                }
                out["folders"] = folders;
                out["files"] = names;
                return out;
            }
            /*
                A letter, ":\", then names without the characters Windows refuses in a name, without ":", which would
                name a stream, and without "\\", which would name a share or a device.
            */
            const std::wstring asked = widen(path);
            const bool drive_form = asked.size() >= 3 && asked.size() <= 1000 && ((asked[0] >= L'A' &&
                asked[0] <= L'Z') || (asked[0] >= L'a' && asked[0] <= L'z')) && asked[1] == L':' && asked[2] == L'\\';
            if (!drive_form || asked.find_first_of(L"*?\"<>|/:", 2) != std::wstring::npos ||
                    asked.find(L"\\\\") != std::wstring::npos)
                return refused_listing();
            for (const wchar_t c : asked)
                if (c < 0x20)
                    return refused_listing();
            const std::wstring root = asked.substr(0, 3);
            const UINT drive = GetDriveTypeW(root.c_str());
            if (drive != DRIVE_FIXED && drive != DRIVE_REMOVABLE)
                return refused_listing();
            wchar_t buffer[1024] = {};
            const DWORD n = GetFullPathNameW(asked.c_str(), 1024, buffer, nullptr);
            if (n == 0 || n >= 1024)
                return refused_listing();
            std::wstring full = buffer;
            if (full.size() < 3 || CompareStringOrdinal(full.c_str(), 3, root.c_str(), 3, TRUE) != CSTR_EQUAL)
                return refused_listing();
            if (full.back() != L'\\')
                full += L'\\';
            // Every folder on the way, the last one included.
            for (size_t at = 3; at < full.size(); ++at)
                if (full[at] == L'\\' && !plain_folder(full.substr(0, at)))
                    return refused_listing();
            const std::wstring folder = full.size() > 3 ? full.substr(0, full.size() - 1) : full;
            const HANDLE h = CreateFileW(folder.c_str(), FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES | SYNCHRONIZE,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
            if (h == INVALID_HANDLE_VALUE)
                return refused_listing();
            FILE_ATTRIBUTE_TAG_INFO tag = {};
            wchar_t final_path[1100] = {};
            const DWORD final_size = GetFinalPathNameByHandleW(h, final_path, 1100,
                FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
            std::wstring opened = final_size > 0 && final_size < 1100 ? std::wstring(final_path) : std::wstring();
            if (opened.compare(0, 4, L"\\\\?\\") == 0)
                opened = opened.substr(4);
            if (!GetFileInformationByHandleEx(h, FileAttributeTagInfo, &tag, sizeof(tag)) ||
                (tag.FileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) !=
                    FILE_ATTRIBUTE_DIRECTORY || opened.size() != folder.size() ||
                CompareStringOrdinal(opened.c_str(), static_cast<int>(opened.size()), folder.c_str(),
                    static_cast<int>(folder.size()), TRUE) != CSTR_EQUAL)
            {
                CloseHandle(h);
                return refused_listing();
            }
            out["path"] = narrow(full);
            if (full.size() > 3)
            {
                const size_t cut = full.find_last_of(L'\\', full.size() - 2);
                out["parent"] = narrow(full.substr(0, cut + 1));
            }
            // The entries, 20000 read at most, 2000 kept at most.
            std::vector<std::string> dirs, plain;
            bool truncated = false, failed = false;
            size_t seen = 0;
            std::vector<unsigned char> block(64 * 1024);
            FILE_INFO_BY_HANDLE_CLASS kind = FileIdBothDirectoryRestartInfo;
            while (!truncated)
            {
                if (!GetFileInformationByHandleEx(h, kind, block.data(), static_cast<DWORD>(block.size())))
                {
                    failed = GetLastError() != ERROR_NO_MORE_FILES;
                    break;
                }
                kind = FileIdBothDirectoryInfo;
                for (size_t offset = 0; !truncated;)
                {
                    const FILE_ID_BOTH_DIR_INFO* e =
                        reinterpret_cast<const FILE_ID_BOTH_DIR_INFO*>(block.data() + offset);
                    const size_t length = e->FileNameLength / sizeof(wchar_t);
                    const DWORD a = e->FileAttributes;
                    const bool dot = (length == 1 && e->FileName[0] == L'.') ||
                        (length == 2 && e->FileName[0] == L'.' && e->FileName[1] == L'.');
                    std::string name;
                    if (++seen > 20000)
                        truncated = true;
                    // A name that ends with a dot or a space, which a path drops, would name another entry.
                    else if (!dot && !(a & FILE_ATTRIBUTE_REPARSE_POINT) &&
                        !((a & FILE_ATTRIBUTE_HIDDEN) && (a & FILE_ATTRIBUTE_SYSTEM)) &&
                        ((a & FILE_ATTRIBUTE_DIRECTORY) || files) && length > 0 &&
                        e->FileName[length - 1] != L'.' && e->FileName[length - 1] != L' ' &&
                        name_text(e->FileName, length, name))
                    {
                        if (dirs.size() + plain.size() == 2000)
                            truncated = true;
                        else
                            ((a & FILE_ATTRIBUTE_DIRECTORY) ? dirs : plain).push_back(name);
                    }
                    if (e->NextEntryOffset == 0)
                        break;
                    offset += e->NextEntryOffset;
                }
            }
            CloseHandle(h);
            const auto by_name = [](const std::string& x, const std::string& y) {
                const std::wstring a = widen(x), b = widen(y);
                return CompareStringOrdinal(a.c_str(), static_cast<int>(a.size()), b.c_str(),
                    static_cast<int>(b.size()), TRUE) == CSTR_LESS_THAN;
            };
            std::sort(dirs.begin(), dirs.end(), by_name);
            std::sort(plain.begin(), plain.end(), by_name);
            for (const std::string& d : dirs)
                folders.push_back(d);
            for (const std::string& f : plain)
                names.push_back(f);
            out["folders"] = folders;
            out["files"] = names;
            out["truncated"] = truncated;
            if (failed)
                out["error"] = true;
            return out;
        }

        // The groups of a token (TOKEN_GROUPS), empty when they cannot be read.
        std::vector<char> token_groups_of(HANDLE token)
        {
            DWORD size = 0;
            GetTokenInformation(token, TokenGroups, nullptr, 0, &size);
            std::vector<char> out(size);
            if (!size || !GetTokenInformation(token, TokenGroups, out.data(), size, &size))
                out.clear();
            return out;
        }

        /*
            listing_of() with the rights of the account without its elevation: the page that asks for it runs
            without elevation (WebView2 runs its browser so, D15), and lists nothing the account could not list
            itself. The thread takes a copy of the token of this program whose groups that the token of the account
            without elevation does not hold enabled, the administrators always among them, are to deny alone,
            without its privileges and at the medium level of integrity, for the reading alone; a listing that
            cannot take it is refused.
        */
        json listing_as_account(const std::string& path, bool files)
        {
            HANDLE own = nullptr, restricted = nullptr, thread_token = nullptr;
            bool taken = false;
            if (OpenProcessToken(GetCurrentProcess(), TOKEN_DUPLICATE | TOKEN_QUERY, &own))
            {
                // The groups to deny alone: the administrators, and every group the token of the account without
                // its elevation (the linked token, read for its groups alone) does not hold enabled.
                const std::vector<char> mine = token_groups_of(own);
                std::vector<char> theirs;
                TOKEN_LINKED_TOKEN linked = {};
                DWORD size = 0;
                if (GetTokenInformation(own, TokenLinkedToken, &linked, sizeof(linked), &size) && linked.LinkedToken)
                {
                    theirs = token_groups_of(linked.LinkedToken);
                    CloseHandle(linked.LinkedToken);
                }
                BYTE admins[SECURITY_MAX_SID_SIZE];
                DWORD admins_size = sizeof(admins);
                std::vector<SID_AND_ATTRIBUTES> denied;
                if (CreateWellKnownSid(WinBuiltinAdministratorsSid, nullptr, admins, &admins_size))
                {
                    SID_AND_ATTRIBUTES a = {};
                    a.Sid = admins;
                    denied.push_back(a);
                }
                if (!mine.empty() && !theirs.empty())
                {
                    const TOKEN_GROUPS* g = reinterpret_cast<const TOKEN_GROUPS*>(mine.data());
                    const TOKEN_GROUPS* h = reinterpret_cast<const TOKEN_GROUPS*>(theirs.data());
                    for (DWORD i = 0; i < g->GroupCount; ++i)
                    {
                        const DWORD on = g->Groups[i].Attributes;
                        if (!(on & SE_GROUP_ENABLED) || (on & (SE_GROUP_LOGON_ID | SE_GROUP_INTEGRITY)))
                            continue;
                        bool kept = false;
                        for (DWORD k = 0; !kept && k < h->GroupCount; ++k)
                            kept = EqualSid(g->Groups[i].Sid, h->Groups[k].Sid) &&
                                (h->Groups[k].Attributes & SE_GROUP_ENABLED);
                        if (!kept)
                            denied.push_back(g->Groups[i]);
                    }
                }
                if (!denied.empty())
                    taken = CreateRestrictedToken(own, DISABLE_MAX_PRIVILEGE, static_cast<DWORD>(denied.size()),
                        denied.data(), 0, nullptr, 0, nullptr, &restricted) != FALSE;
                BYTE medium[SECURITY_MAX_SID_SIZE];
                DWORD medium_size = sizeof(medium);
                if (taken)
                {
                    TOKEN_MANDATORY_LABEL label = {};
                    label.Label.Attributes = SE_GROUP_INTEGRITY;
                    label.Label.Sid = medium;
                    taken = CreateWellKnownSid(WinMediumLabelSid, nullptr, medium, &medium_size) &&
                        SetTokenInformation(restricted, TokenIntegrityLevel, &label,
                            sizeof(label) + GetLengthSid(medium)) &&
                        DuplicateTokenEx(restricted, TOKEN_IMPERSONATE | TOKEN_QUERY, nullptr, SecurityImpersonation,
                            TokenImpersonation, &thread_token) &&
                        SetThreadToken(nullptr, thread_token);
                }
            }
            // The thread takes back its own token however the listing ends.
            struct reverted
            {
                bool on;
                HANDLE handles[3];
                ~reverted()
                {
                    if (on)
                        RevertToSelf();
                    for (HANDLE h : handles)
                        if (h)
                            CloseHandle(h);
                }
            } back{taken, {own, restricted, thread_token}};
            return taken ? listing_of(path, files) : refused_listing();
        }

        // The window of an administrator takes the place of this one, for the page shown.
        void elevate_window()
        {
            const bool installed = !win::service_folder().empty();
            if (installed && start(state->page, true))
                return;
            json notice = json::object();
            notice["type"] = "notice";
            notice["tone"] = "info";
            notice["message"] = t(installed ? "elevation_cancelled" : "admin_unavailable");
            send_to_page(notice);
        }

        // A message of the page, on the thread of the window.
        void on_page_message(const json& m)
        {
            const std::string type = m["type"].as_string();
            if (type == "ready")
            {
                state->ready = true;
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
                state->last_input = GetTickCount64();
                queue_action(m);
            }
            else if (type == "input")
            {
                // An input of the user in the page, said at most every half minute.
                state->last_input = GetTickCount64();
            }
            else if (type == "browse" && state->administrator)
            {
                /*
                    A folder listed for the page of an administrator, on the thread of the actions, which a slow drive
                    holds rather than the window. One listing waits at most, the last one asked, and it counts among
                    the actions that the close for inactivity waits for.
                */
                browse_request r;
                r.id = m["id"].as_int(0);
                r.files = m["kind"].as_string() == "file";
                // A path beyond its bound or with a character of control is refused, never cut nor cleaned.
                r.too_long = m["path"].is_string() && (m["path"].as_string().size() > path_bytes ||
                    m["path"].as_string() != field_text(m["path"], path_bytes));
                r.path = r.too_long ? std::string() : field_text(m["path"], path_bytes);
                state->last_input = GetTickCount64();
                bool queued = false;
                {
                    std::lock_guard<std::mutex> lock(state->actions_m);
                    state->browse_next = r;
                    if (!state->browse_queued)
                    {
                        state->browse_queued = queued = true;
                        ++state->actions_open;
                        state->actions.push_back([] {
                            browse_request next;
                            {
                                std::lock_guard<std::mutex> lock(state->actions_m);
                                next = state->browse_next;
                                state->browse_queued = false;
                            }
                            json listing = next.too_long ? refused_listing() : listing_as_account(next.path,
                                next.files);
                            listing["id"] = next.id;
                            post_to_page(listing.dump());
                            --state->actions_open;
                        });
                    }
                }
                if (queued)
                    state->actions_cv.notify_one();
            }
            else if (type == "pick" || type == "elevate")
            {
                json* copy = new json(m);
                if (!PostMessageW(state->hwnd, dialog_message, 0, reinterpret_cast<LPARAM>(copy)))
                    delete copy;
            }
        }

        // A message of the page that opens a dialog of Windows or the prompt of the elevation, on the thread of the
        // window, outside the events of WebView2.
        void on_dialog_message(const json& m)
        {
            if (m["type"].as_string() == "pick")
            {
                json picked = json::object();
                picked["type"] = "picked";
                picked["id"] = m["id"].as_int(0);
                // The window of an administrator opens no dialog of Windows, whose menus start programs with its
                // rights: its page asks for the path in a field of its own.
                picked["path"] = state->administrator ? std::string() :
                    pick(m["kind"].as_string() != "file", field_text(m["initial"], 1024));
                send_to_page(picked);
                return;
            }
            // The window of an administrator asks for no elevation.
            if (state->administrator)
                return;
            const std::string page = field_text(m["page"], 32);
            if (page_index(page) >= 0)
                state->page = page;
            elevate_window();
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
            A creation of WebView2 that failed, which the browser of a window of the same mode that just ended may
            cause while it still holds the profile: tried again once, two seconds later.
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

        /*
            The variables of WebView2 that would choose another browser, another profile, other channels or other
            arguments for its processes: any program of the user may set them, in its profile too, which an elevated
            process reads. The window of an administrator takes none of them.
        */
        void clear_webview2_environment()
        {
            LPWCH block = GetEnvironmentStringsW();
            if (!block)
                return;
            std::vector<std::wstring> names;
            for (const wchar_t* entry = block; *entry; entry += wcslen(entry) + 1)
            {
                const std::wstring line(entry);
                const size_t equal = line.find(L'=', 1);
                if (equal != std::wstring::npos && equal >= 9 && _wcsnicmp(line.c_str(), L"WEBVIEW2_", 9) == 0)
                    names.push_back(line.substr(0, equal));
            }
            FreeEnvironmentStringsW(block);
            for (const std::wstring& name : names)
                SetEnvironmentVariableW(name.c_str(), nullptr);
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

        // Whether path lies in folder, the case of the letters aside.
        bool within(const std::wstring& path, const std::wstring& folder)
        {
            return !folder.empty() && path.size() > folder.size() && path[folder.size()] == L'\\' &&
                CompareStringOrdinal(path.c_str(), static_cast<int>(folder.size()), folder.c_str(),
                    static_cast<int>(folder.size()), TRUE) == CSTR_EQUAL;
        }

        /*
            The runtime of WebView2 installed for the whole computer, in a folder of the programs that the
            administrators alone change, which the window of an administrator takes by its folder: neither a runtime
            of the user nor another channel. Empty when none is found.
        */
        std::wstring machine_runtime()
        {
            const wchar_t* const key =
                L"SOFTWARE\\WOW6432Node\\Microsoft\\EdgeUpdate\\Clients\\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}";
            wchar_t version[64] = {}, location[MAX_PATH] = {};
            DWORD size = sizeof(version);
            if (RegGetValueW(HKEY_LOCAL_MACHINE, key, L"pv", RRF_RT_REG_SZ, nullptr, version, &size) != ERROR_SUCCESS ||
                    !*version)
                return std::wstring();
            for (const wchar_t* c = version; *c; ++c)
                if (!((*c >= L'0' && *c <= L'9') || *c == L'.'))
                    return std::wstring();
            size = sizeof(location);
            std::wstring folder;
            if (RegGetValueW(HKEY_LOCAL_MACHINE, key, L"location", RRF_RT_REG_SZ, nullptr, location, &size) ==
                    ERROR_SUCCESS && *location)
                folder = location;
            else
                folder = known_folder(FOLDERID_ProgramFilesX86) + L"\\Microsoft\\EdgeWebView\\Application";
            // Compared in their long forms, the short names of 8.3 written out.
            folder = long_path(folder + L"\\" + std::wstring(version));
            if (!within(folder, long_path(known_folder(FOLDERID_ProgramFilesX86))) &&
                    !within(folder, long_path(known_folder(FOLDERID_ProgramFiles))))
                return std::wstring();
            if (GetFileAttributesW((folder + L"\\msedgewebview2.exe").c_str()) == INVALID_FILE_ATTRIBUTES)
                return std::wstring();
            return folder;
        }

        // The SID of the account of the process, as text, empty when it cannot be read.
        std::wstring user_sid()
        {
            HANDLE token = nullptr;
            if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token))
                return std::wstring();
            std::vector<unsigned char> buffer(256);
            DWORD size = 0;
            std::wstring text;
            if (!GetTokenInformation(token, TokenUser, buffer.data(), static_cast<DWORD>(buffer.size()), &size) &&
                    GetLastError() == ERROR_INSUFFICIENT_BUFFER)
            {
                buffer.resize(size);
                if (!GetTokenInformation(token, TokenUser, buffer.data(), size, &size))
                    buffer.clear();
            }
            LPWSTR sid = nullptr;
            if (!buffer.empty() && ConvertSidToStringSidW(reinterpret_cast<TOKEN_USER*>(buffer.data())->User.Sid,
                    &sid) && sid)
            {
                text = sid;
                LocalFree(sid);
            }
            CloseHandle(token);
            return text;
        }

        // Whether sid is SYSTEM, the administrators or TrustedInstaller; the account of the user is not among them,
        // elevated or not, since its unelevated programs share it.
        bool administrators_sid(PSID sid)
        {
            if (!sid || !IsValidSid(sid))
                return false;
            if (IsWellKnownSid(sid, WinLocalSystemSid) || IsWellKnownSid(sid, WinBuiltinAdministratorsSid))
                return true;
            PSID installer = nullptr;
            if (!ConvertStringSidToSidW(L"S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464",
                    &installer))
                return false;
            const bool same = EqualSid(sid, installer) != FALSE;
            LocalFree(installer);
            return same;
        }

        // The entry path itself, a link not followed, opened to read its attributes and its security.
        HANDLE open_entry(const std::wstring& path)
        {
            return CreateFileW(path.c_str(), READ_CONTROL | FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE |
                FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
                nullptr);
        }

        // Whether the entry of h is a folder itself, neither a link nor a junction.
        bool folder_itself(HANDLE h)
        {
            FILE_ATTRIBUTE_TAG_INFO tag = {};
            return GetFileInformationByHandleEx(h, FileAttributeTagInfo, &tag, sizeof(tag)) &&
                (tag.FileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) ==
                    FILE_ATTRIBUTE_DIRECTORY;
        }

        /*
            Whether path is a folder itself that SYSTEM, the administrators or TrustedInstaller own and alone may
            change: every entry of its permissions that gives a right to write, to delete or to change the permissions
            goes to one of them, or to the creator of what it will hold, which only they can make. The data folder of
            the component, which its installer made so, passes; a folder that another account made or reaches does
            not.
        */
        bool admin_only_folder(const std::wstring& path)
        {
            const HANDLE h = open_entry(path);
            if (h == INVALID_HANDLE_VALUE)
                return false;
            PSID owner = nullptr;
            PACL dacl = nullptr;
            PSECURITY_DESCRIPTOR sd = nullptr;
            bool ok = folder_itself(h) && GetSecurityInfo(h, SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION |
                DACL_SECURITY_INFORMATION, &owner, nullptr, &dacl, nullptr, &sd) == ERROR_SUCCESS && dacl &&
                administrators_sid(owner);
            CloseHandle(h);
            const ACCESS_MASK writes = FILE_WRITE_DATA | FILE_APPEND_DATA | FILE_WRITE_EA | FILE_DELETE_CHILD |
                FILE_WRITE_ATTRIBUTES | DELETE | WRITE_DAC | WRITE_OWNER | GENERIC_WRITE | GENERIC_ALL;
            for (WORD i = 0; ok && i < dacl->AceCount; ++i)
            {
                void* entry = nullptr;
                if (!GetAce(dacl, i, &entry))
                {
                    ok = false;
                    break;
                }
                const ACE_HEADER* header = static_cast<const ACE_HEADER*>(entry);
                if (header->AceType == ACCESS_DENIED_ACE_TYPE || header->AceType == ACCESS_DENIED_OBJECT_ACE_TYPE ||
                        header->AceType == ACCESS_DENIED_CALLBACK_ACE_TYPE ||
                        header->AceType == ACCESS_DENIED_CALLBACK_OBJECT_ACE_TYPE)
                    continue;
                const ACCESS_ALLOWED_ACE* allowed = static_cast<const ACCESS_ALLOWED_ACE*>(entry);
                if ((allowed->Mask & writes) == 0)
                    continue;
                // An entry whose layout names no account here counts as one for any account.
                const bool plain = header->AceType == ACCESS_ALLOWED_ACE_TYPE ||
                    header->AceType == ACCESS_ALLOWED_CALLBACK_ACE_TYPE;
                const PSID sid = plain ? reinterpret_cast<PSID>(const_cast<DWORD*>(&allowed->SidStart)) : nullptr;
                ok = sid && (administrators_sid(sid) ||
                    ((header->AceFlags & INHERIT_ONLY_ACE) && IsWellKnownSid(sid, WinCreatorOwnerSid)));
            }
            if (sd)
                LocalFree(sd);
            return ok;
        }

        // Whether path is a folder itself that the system or the administrators own, with the permissions wanted
        // exactly, inheriting nothing.
        bool wanted_folder(const std::wstring& path, PACL wanted)
        {
            const HANDLE h = open_entry(path);
            if (h == INVALID_HANDLE_VALUE)
                return false;
            PSID owner = nullptr;
            PACL dacl = nullptr;
            PSECURITY_DESCRIPTOR sd = nullptr;
            SECURITY_DESCRIPTOR_CONTROL control = 0;
            DWORD revision = 0;
            bool same = folder_itself(h) && GetSecurityInfo(h, SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION |
                DACL_SECURITY_INFORMATION, &owner, nullptr, &dacl, nullptr, &sd) == ERROR_SUCCESS && owner &&
                (IsWellKnownSid(owner, WinLocalSystemSid) || IsWellKnownSid(owner, WinBuiltinAdministratorsSid)) &&
                GetSecurityDescriptorControl(sd, &control, &revision) && (control & SE_DACL_PROTECTED) && dacl &&
                wanted && dacl->AceCount == wanted->AceCount;
            CloseHandle(h);
            for (WORD i = 0; same && i < wanted->AceCount; ++i)
            {
                void* a = nullptr;
                void* b = nullptr;
                same = GetAce(dacl, i, &a) && GetAce(wanted, i, &b) &&
                    static_cast<ACE_HEADER*>(a)->AceSize == static_cast<ACE_HEADER*>(b)->AceSize &&
                    std::memcmp(a, b, static_cast<ACE_HEADER*>(b)->AceSize) == 0;
            }
            if (sd)
                LocalFree(sd);
            return same;
        }

        /*
            Renames the entry path itself, a link without what it leads to, with the suffix ".aside-<n>": nothing it
            holds or leads to is opened, walked or deleted, so that no link put there leads the rights of this window
            elsewhere. The uninstallation removes what was set aside with the profiles.
        */
        bool set_aside(const std::wstring& path)
        {
            for (int attempt = 0; attempt < 8; ++attempt)
            {
                const unsigned long long n = GetTickCount64() * 8 + static_cast<unsigned long long>(attempt);
                const std::wstring aside = path + L".aside-" + widen(std::to_string(n));
                if (MoveFileExW(path.c_str(), aside.c_str(), 0))
                    return true;
                if (GetLastError() != ERROR_ALREADY_EXISTS)
                    return false;
            }
            return false;
        }

        /*
            A folder of the profile of the window of an administrator, owned by the administrators, which the system
            and the administrators alone reach: an elevated token holds the group of the administrators, an unelevated
            one holds it to deny alone, so that no program of the account that runs without elevation reads or
            changes the profile. A folder found otherwise is set aside whole (set_aside()) and made again: it holds
            nothing but the profile of the page.
        */
        bool private_folder(const std::wstring& path)
        {
            PSECURITY_DESCRIPTOR sd = nullptr;
            if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(L"O:BAD:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)",
                    SDDL_REVISION_1, &sd, nullptr))
                return false;
            BOOL present = FALSE, defaulted = FALSE;
            PACL wanted = nullptr;
            bool ok = GetSecurityDescriptorDacl(sd, &present, &wanted, &defaulted) && present && wanted;
            if (ok && GetFileAttributesW(path.c_str()) != INVALID_FILE_ATTRIBUTES && !wanted_folder(path, wanted))
                ok = set_aside(path);
            if (ok)
            {
                SECURITY_ATTRIBUTES sa = {sizeof(sa), sd, FALSE};
                const bool made = CreateDirectoryW(path.c_str(), &sa) != 0;
                ok = (made || GetLastError() == ERROR_ALREADY_EXISTS) && wanted_folder(path, wanted);
            }
            LocalFree(sd);
            return ok;
        }

        /*
            The profile of WebView2, in the folder of the account: WebView2 runs its browser without elevation, under
            the account, whatever the rights of the window (D15), and the browser reads and writes its profile. The
            window of an administrator takes a profile of its own beside the one of the window of the user, which two
            windows open together would otherwise share with other options. Empty when it cannot be made or a link
            stands on its way.
        */
        std::wstring profile_folder()
        {
            std::wstring folder = known_folder(FOLDERID_LocalAppData);
            if (folder.empty())
                return std::wstring();
            folder += L"\\Albireo-Training";
            CreateDirectoryW(folder.c_str(), nullptr);
            folder += state->administrator ? L"\\WebView2-administrator" : L"\\WebView2";
            CreateDirectoryW(folder.c_str(), nullptr);
            return plain_folder(folder) ? folder : std::wstring();
        }

        /*
            The temporary files of the window of an administrator itself, which its browser does not share: in the data
            folder of the component, which its installation made and the administrators alone change
            (admin_only_folder()), under the SID of the account, in folders that the system and the administrators
            alone reach (private_folder()). Empty when it cannot be made, a link stands on its way or the data folder
            is not one that the administrators alone change.
        */
        std::wstring administrator_temp_folder()
        {
            const std::wstring data = known_folder(FOLDERID_ProgramData), sid = user_sid();
            if (data.empty() || sid.empty())
                return std::wstring();
            std::wstring folder = data + L"\\Albireo-Training";
            if (!admin_only_folder(folder))
                return std::wstring();
            for (const std::wstring& part : {std::wstring(L"webview2"), sid + L"-temp"})
            {
                folder += L"\\" + part;
                if (!private_folder(folder))
                    return std::wstring();
            }
            return folder;
        }

        /*
            WebView2 through its loader, beside the program, loaded by its full path; its profile in its folder
            (profile_folder()). The window of an administrator clears the variables of WebView2 and takes the runtime
            of the computer by its folder, whose libraries it loads; what it makes belongs to the administrators
            (win::own_as_administrators()) and its own temporary files go to a private folder of the data folder
            (administrator_temp_folder()). Its browser runs without elevation, as WebView2 runs every browser, updates
            no component and reaches the network for nothing of its own (environment_options); what its page asks
            that changes something waits for the confirmation of the administrator (confirmed_by_administrator()).
        */
        void start_view()
        {
            if (state->administrator && !win::own_as_administrators())
            {
                fail("profile_refused");
                return;
            }
            const std::wstring loader = widen(join_path(executable_dir(), "WebView2Loader.dll"));
            if (!state->loader)
                state->loader = LoadLibraryExW(loader.c_str(), nullptr,
                    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
            const create_environment_t create = state->loader ? reinterpret_cast<create_environment_t>(
                reinterpret_cast<void*>(GetProcAddress(state->loader, "CreateCoreWebView2EnvironmentWithOptions"))) :
                nullptr;
            const std::wstring data = profile_folder();
            const std::wstring browser = state->administrator ? machine_runtime() : std::wstring();
            if (!create)
            {
                fail("webview_missing");
                return;
            }
            if (data.empty())
            {
                fail(state->administrator ? "profile_refused" : "webview_missing");
                return;
            }
            // The window of an administrator runs the runtime of the computer alone, never one a user installed.
            if (state->administrator && browser.empty())
            {
                fail("webview_missing");
                return;
            }
            if (state->administrator)
            {
                const std::wstring temp = administrator_temp_folder();
                if (temp.empty())
                {
                    fail("profile_refused");
                    return;
                }
                SetEnvironmentVariableW(L"TMP", temp.c_str());
                SetEnvironmentVariableW(L"TEMP", temp.c_str());
            }
            auto* h = make_handler<ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler, HRESULT,
                ICoreWebView2Environment*>(L"{4e8a3389-c9d8-4bd2-b6b5-124fee6cc14d}", on_environment);
            // The browser of the window of an administrator updates no component and reaches the network for nothing
            // of its own.
            environment_options* options = state->administrator ?
                new environment_options(L"--disable-component-update --disable-background-networking") : nullptr;
            if (FAILED(create(browser.empty() ? nullptr : browser.c_str(), data.c_str(), options, h)))
                fail("webview_missing");
            if (options)
                options->Release();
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
                    else if (wp == idle_timer && state && state->administrator && state->actions_open == 0 &&
                        GetTickCount64() - state->last_input > admin_idle_ms)
                    {
                        // Ten minutes without an input: the window of the user takes the place back once this one
                        // ended (run()).
                        KillTimer(h, idle_timer);
                        state->give_back = true;
                        PostMessageW(h, WM_CLOSE, 0, 0);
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
                    // A close for inactivity waits again when an action or an input came since it was decided.
                    if (state && state->give_back && (state->actions_open > 0 ||
                            GetTickCount64() - state->last_input <= admin_idle_ms))
                    {
                        state->give_back = false;
                        SetTimer(h, idle_timer, 30000, nullptr);
                        return 0;
                    }
                    if (state)
                        close_view();
                    DestroyWindow(h);
                    return 0;
                case WM_DESTROY:
                    // The next start of this mode needs not wait for this process to end.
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
                // The window of the user opens again from the new program on the page it showed; the one of an
                // administrator closes, its elevation asked again from the window.
                const bool administrator = state->administrator;
                const std::string page = state->page;
                close_view();
                DestroyWindow(h);
                if (!administrator)
                    start(page, false);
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
            The window of a class that this program or the installed one shows, among every window of that class: a
            window of another program that took the name of the class hides none of ours. The window of an
            administrator is the one of an elevated process: an unelevated copy of the installed program, which any
            program of the account may start, does not pass for it.
        */
        HWND window_of(const wchar_t* name)
        {
            window_search search = {name, std::wcscmp(name, admin_class) == 0 ? 1 : -1, nullptr};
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

        // The window already open in the session: the one of an administrator first.
        HWND open_window_of_session()
        {
            const HWND admin = window_of(admin_class);
            return admin ? admin : window_of(user_class);
        }
    }

    bool start(const std::string& page, bool administrator)
    {
        // The window of an administrator is the program of the folder of the service, which the administrators alone
        // change, never a program beside a copy of this one.
        const std::wstring exe = administrator ? installed_program() : widen(executable_path());
        if (exe.empty())
            return false;
        const std::wstring params = L"--window" + std::wstring(administrator ? L" --admin" : L"") +
            (page_index(page) >= 0 ? L" --page " + widen(page) : std::wstring());
        SHELLEXECUTEINFOW info = {};
        info.cbSize = sizeof(info);
        info.fMask = SEE_MASK_NOASYNC;
        // The prompt of the elevation belongs to the window that asks for it.
        info.hwnd = state && state->hwnd && IsWindow(state->hwnd) ? state->hwnd : nullptr;
        info.lpVerb = administrator ? L"runas" : L"open";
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
            The mode of an administrator is the one of an elevated process, whatever its arguments: WebView2 runs
            elevated from the folder of the installed component alone, whose files the administrators alone change.
            Started from another folder, the elevated program says so and touches no other window.
        */
        const bool administrator = elevated();
        if (elevated_outside())
        {
            const std::wstring words = widen(wm::text("admin_outside", windows_language()));
            MessageBoxW(nullptr, words.c_str(), L"Albireo-Training", MB_OK | MB_ICONWARNING);
            return 1;
        }
        /*
            One window to a mode in a session, which owns the mutex of that mode until its window ends: a start while
            another one holds it waits for its window, five seconds at most, and asks it for the page.
        */
        const HANDLE single = CreateMutexW(nullptr, TRUE, administrator ? L"Local\\AlbireoTraining-admin-window" :
            L"Local\\AlbireoTraining-window");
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
                if (window_of(administrator ? admin_class : user_class))
                    break;
                Sleep(100);
            }
        if (const HWND open = open_window_of_session())
        {
            const bool open_admin = window_of(admin_class) == open;
            if (!administrator || open_admin)
            {
                DWORD process = 0;
                if (GetWindowThreadProcessId(open, &process))
                    AllowSetForegroundWindow(process);
                PostMessageW(open, show_message(), static_cast<WPARAM>(page_index(page)), 0);
                SetForegroundWindow(open);
                let_go();
                return 0;
            }
            // The window of an administrator takes the place of the other one.
            PostMessageW(open, WM_CLOSE, 0, 0);
        }
        if (FAILED(CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE)))
        {
            let_go();
            return 1;
        }
        window_state ws;
        state = &ws;
        ws.administrator = administrator;
        ws.language = windows_language();
        ws.page = page;
        ws.single = single;
        ws.owns_single = owned;
        ws.last_input = GetTickCount64();
        WNDCLASSW wc = {};
        wc.style = CS_HREDRAW | CS_VREDRAW;
        wc.lpfnWndProc = window_proc;
        wc.hInstance = instance;
        wc.hIcon = LoadIconW(instance, MAKEINTRESOURCEW(IDI_APP));
        wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
        wc.lpszClassName = administrator ? admin_class : user_class;
        RegisterClassW(&wc);
        // Made on the screen of the pointer, whose scale it takes, then set to three quarters of its work area,
        // centered on it, the least size of the window kept.
        POINT cursor = {};
        GetCursorPos(&cursor);
        MONITORINFO monitor = {};
        monitor.cbSize = sizeof(monitor);
        GetMonitorInfoW(MonitorFromPoint(cursor, MONITOR_DEFAULTTONEAREST), &monitor);
        const RECT work = monitor.rcWork;
        const std::wstring title = widen(std::string(ALBIREO_TRAINING_PRODUCT_NAME) +
            (administrator ? " - " + wm::text("ui_admin_mode", ws.language) : std::string()));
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
        // The later starts of the session ask the window of an administrator for a page too, whatever their level.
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
        if (administrator)
        {
            clear_webview2_environment();
            // The inputs of its page, weighed every half minute.
            SetTimer(ws.hwnd, idle_timer, 30000, nullptr);
        }
        start_view();
        ws.reader = std::thread(reader_loop);
        ws.worker = std::thread(actions_loop);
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
        // The window of an administrator that ended unused gives the place back to the window of the user, which the
        // icon of the session opens with the rights of its user.
        if (ws.give_back)
            ask_tray(tray_open_window, static_cast<WPARAM>(std::max(0, page_index(ws.page))));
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
