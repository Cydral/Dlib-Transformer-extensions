// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#if defined(_WIN32) && !defined(_WIN32_WINNT)
#define _WIN32_WINNT 0x0A00
#endif

#include "http_fetch.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

#include <dlib/external/httplib/httplib.h>

#if defined(_WIN32)
#include <winhttp.h>
#endif

#include "../common/platform.h"
#include "../common/version.h"

namespace albireo
{

    bool parse_url(const std::string& url, url_parts& out)
    {
        const size_t scheme_end = url.find("://");
        if (scheme_end == std::string::npos) return false;
        const std::string scheme = url.substr(0, scheme_end);
        if (scheme != "http" && scheme != "https") return false;
        const size_t host_start = scheme_end + 3;
        const size_t path_start = url.find('/', host_start);
        out.origin = url.substr(0, path_start);
        out.target = path_start == std::string::npos ? std::string("/") : url.substr(path_start);
        return out.origin.size() > host_start;
    }

    namespace
    {
        std::mutex proxy_m;
        std::string proxy_setting;

        // The cancellation of the downloads, its reason, and the clients of the requests
        // in progress.
        std::atomic<bool> cancelled{false};
        std::mutex active_m;
        std::string cancel_reason = "stopped";
        std::set<std::shared_ptr<httplib::Client>> active;

        // The bounds the tests shorten (http_bounds_for_tests()), 0 for those of the callers.
        std::atomic<int> test_read_seconds{0};
        std::atomic<int> test_total_seconds{0};

        // The bound of a wait for data, or of a whole request: the one of the caller, or the shorter one of the tests.
        int bounded(int seconds, const std::atomic<int>& test_seconds)
        {
            const int t = test_seconds;
            return t > 0 && t < seconds ? t : seconds;
        }

        const char* const web_page_text = "a web page comes in place of the answer, as a proxy or a filter of the "
            "network sends one";

        // Whether a Content-Type names a web page, which a server of files never sends for the files of Albireo.
        bool web_page(const std::string& content_type)
        {
            std::string type = content_type.substr(0, content_type.find(';'));
            for (auto& c : type) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            while (!type.empty() && type.back() == ' ') type.pop_back();
            return type == "text/html" || type == "application/xhtml+xml";
        }

        // The failure of an answer whose status is not the one expected; neither the address nor its host.
        std::string status_text(int status)
        {
            if (status == 407) return "the proxy asks for an authentication (status 407)";
            return "the request is answered with the status " + std::to_string(status);
        }

        // The failure of a transfer that httplib reports, through a proxy or not; neither the address nor its host.
        std::string transfer_text(httplib::Error e, int read_seconds, bool via_proxy)
        {
            const std::string peer = via_proxy ? "the proxy" : "the server";
            switch (e)
            {
            case httplib::Error::Connection: return "the connection to " + peer + " fails";
            case httplib::Error::ConnectionTimeout:
                return peer + " does not answer within " + std::to_string(connect_seconds) + " s";
            case httplib::Error::Timeout: return "no data arrives within " + std::to_string(read_seconds) + " s";
            case httplib::Error::ConnectionClosed: return "the server closes the connection";
            case httplib::Error::Read: return "the connection breaks while the answer arrives";
            case httplib::Error::Write: return "the connection breaks while the request leaves";
            case httplib::Error::SSLConnection: return "the secure connection (TLS) fails";
            case httplib::Error::SSLLoadingCerts: return "the certificates of the system cannot be loaded";
            case httplib::Error::SSLServerVerification:
                return "the certificate of the server is not trusted, as when a filter of the network inspects "
                    "the secure connections";
            case httplib::Error::SSLServerHostnameVerification: return "the certificate names another server";
            case httplib::Error::ProxyConnection: return "the proxy refuses the connection";
            default:
            {
                std::string text = httplib::to_string(e);
                if (!text.empty()) text[0] = static_cast<char>(std::tolower(static_cast<unsigned char>(text[0])));
                return text;
            }
            }
        }

        std::string cancelled_error()
        {
            std::lock_guard<std::mutex> lock(active_m);
            return cancel_reason;
        }

        // Thrown from the socket of a client about to connect after a cancellation.
        struct connection_cancelled
        {
        };

#if defined(_WIN32)
        // Signalled while the downloads are cancelled, for the resolutions that wait.
        HANDLE cancel_event()
        {
            static const HANDLE e = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            return e;
        }
#endif

        struct proxy_address
        {
            std::string host;
            int port = 0;
            std::string user;
            std::string password;
        };

        std::string lower(std::string s)
        {
            for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            return s;
        }

        std::string percent_decode(const std::string& s)
        {
            std::string out;
            for (size_t i = 0; i < s.size(); ++i)
            {
                if (s[i] == '%' && i + 2 < s.size() && std::isxdigit(static_cast<unsigned char>(s[i + 1]))
                    && std::isxdigit(static_cast<unsigned char>(s[i + 2])))
                {
                    out += static_cast<char>(std::stoi(s.substr(i + 1, 2), nullptr, 16));
                    i += 2;
                }
                else
                {
                    out += s[i];
                }
            }
            return out;
        }

        // [http://][user[:password]@]host[:port][/]
        bool parse_proxy(std::string text, proxy_address& p)
        {
            p = proxy_address();
            const size_t scheme = text.find("://");
            if (scheme != std::string::npos)
            {
                if (lower(text.substr(0, scheme)) != "http") return false;
                text = text.substr(scheme + 3);
            }
            while (!text.empty() && text.back() == '/') text.pop_back();
            const size_t at = text.rfind('@');
            if (at != std::string::npos)
            {
                const std::string credentials = text.substr(0, at);
                text = text.substr(at + 1);
                const size_t colon = credentials.find(':');
                p.user = percent_decode(credentials.substr(0, colon));
                if (colon != std::string::npos) p.password = percent_decode(credentials.substr(colon + 1));
            }
            p.port = 80;
            const size_t colon = text.rfind(':');
            if (colon != std::string::npos && text.find(']', colon) == std::string::npos)
            {
                const std::string port = text.substr(colon + 1);
                if (port.empty() || port.size() > 5 || port.find_first_not_of("0123456789") != std::string::npos)
                    return false;
                p.port = std::atoi(port.c_str());
                text = text.substr(0, colon);
            }
            if (text.size() > 2 && text.front() == '[' && text.back() == ']') text = text.substr(1, text.size() - 2);
            p.host = text;
            if (p.host.empty() || p.port <= 0 || p.port > 65535) return false;
            for (char c : p.host)
                if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '-' || c == ':' || c == '_'))
                    return false;
            return true;
        }

        std::string environment(const char* name)
        {
#if defined(_WIN32)
            const wchar_t* v = _wgetenv(widen(name).c_str());
            return v ? narrow(v) : std::string();
#else
            const char* v = std::getenv(name);
            return v ? std::string(v) : std::string();
#endif
        }

        std::string host_of(const std::string& origin)
        {
            std::string h = origin.substr(origin.find("://") + 3);
            if (!h.empty() && h[0] == '[') return lower(h.substr(1, h.find(']') - 1));
            return lower(h.substr(0, h.find(':')));
        }

        // Whether NO_PROXY, or the nature of the address, sends a host around the proxy.
        bool direct_host(const std::string& host)
        {
            if (host == "localhost" || host == "::1" || host.compare(0, 4, "127.") == 0) return true;
            std::string list = environment("NO_PROXY");
            if (list.empty()) list = environment("no_proxy");
            size_t start = 0;
            while (start <= list.size())
            {
                size_t end = list.find_first_of(", ", start);
                if (end == std::string::npos) end = list.size();
                std::string item = lower(list.substr(start, end - start));
                start = end + 1;
                if (item.empty()) continue;
                if (item == "*") return true;
                if (item.compare(0, 2, "*.") == 0) item = item.substr(2);
                else if (item[0] == '.') item = item.substr(1);
                if (host == item) return true;
                if (host.size() > item.size() && host.compare(host.size() - item.size(), item.size(), item) == 0
                    && host[host.size() - item.size() - 1] == '.')
                    return true;
            }
            return false;
        }

#if defined(_WIN32)
        // The proxy of WinHTTP for a scheme: "host:port", or "http=host:port;https=host:port".
        std::string winhttp_proxy(bool https)
        {
            WINHTTP_PROXY_INFO info = {};
            if (!WinHttpGetDefaultProxyConfiguration(&info)) return std::string();
            std::string list;
            if (info.dwAccessType == WINHTTP_ACCESS_TYPE_NAMED_PROXY && info.lpszProxy) list = narrow(info.lpszProxy);
            if (info.lpszProxy) GlobalFree(info.lpszProxy);
            if (info.lpszProxyBypass) GlobalFree(info.lpszProxyBypass);
            std::string fallback;
            size_t start = 0;
            while (start < list.size())
            {
                size_t end = list.find_first_of("; ", start);
                if (end == std::string::npos) end = list.size();
                const std::string item = list.substr(start, end - start);
                start = end + 1;
                if (item.empty()) continue;
                const size_t eq = item.find('=');
                if (eq == std::string::npos)
                {
                    if (fallback.empty()) fallback = item;
                    continue;
                }
                if (lower(item.substr(0, eq)) == (https ? "https" : "http")) return item.substr(eq + 1);
            }
            return fallback;
        }
#endif

        std::string proxy_for(const std::string& origin)
        {
            if (direct_host(host_of(origin))) return std::string();
            std::string setting;
            {
                std::lock_guard<std::mutex> lock(proxy_m);
                setting = proxy_setting;
            }
            if (setting == "none") return std::string();
            if (!setting.empty()) return setting;
            const bool https = origin.compare(0, 8, "https://") == 0;
            std::string p = environment(https ? "HTTPS_PROXY" : "HTTP_PROXY");
            if (p.empty()) p = environment(https ? "https_proxy" : "http_proxy");
            if (p.empty()) p = environment("ALL_PROXY");
#if defined(_WIN32)
            if (p.empty()) p = winhttp_proxy(https);
#endif
            return p;
        }

        std::shared_ptr<httplib::Client> make_client(const std::string& origin, const std::string& proxy,
            int timeout_seconds)
        {
            std::shared_ptr<httplib::Client> c = std::make_shared<httplib::Client>(origin);
            proxy_address p;
            if (!proxy.empty() && parse_proxy(proxy, p))
            {
                c->set_proxy(p.host, p.port);
                if (!p.user.empty()) c->set_proxy_basic_auth(p.user, p.password);
            }
            // The redirections are followed here, one request at a time, so that each one
            // is bounded and can be cancelled.
            c->set_follow_location(false);
            /*
                The last check before a connection opens.  A cancellation that comes after
                the client is registered and before it connects finds no request in flight
                to stop, so the socket checks it itself: no connection leaves the machine
                once the downloads are cancelled.  The exception leaves httplib before it
                connects, its locks released by their guards.
            */
            c->set_socket_options([](socket_t sock) {
                if (!cancelled) return;
                httplib::detail::close_socket(sock);
                throw connection_cancelled();
            });
            c->set_connection_timeout(connect_seconds, 0);
            c->set_read_timeout(timeout_seconds, 0);
            c->set_write_timeout(timeout_seconds, 0);
            c->set_keep_alive(false);
            c->set_default_headers({ { "User-Agent", std::string(ALBIREO_PRODUCT_NAME) + "/" + ALBIREO_VERSION } });
            return c;
        }

#if defined(_WIN32)
        typedef INT (WSAAPI* addrinfo_cancel_function)(LPHANDLE);
        typedef INT (WSAAPI* addrinfo_result_function)(LPOVERLAPPED);

        // A resolution in progress.
        struct lookup
        {
            OVERLAPPED overlapped = {};
            PADDRINFOEXW result = nullptr;
            HANDLE handle = nullptr;
        };

        /*
            Opens and closes a connection to one of the addresses of a resolution, waiting
            in slices of a tenth of a second so that a cancellation ends the wait at once;
            true when an address answers.  select() reports the refused connections, which
            WSAPoll misses on some versions of Windows.
        */
        bool probe(const ADDRINFOEXW* list, int port, std::string& error)
        {
            // One bound for every address of the name, so that a network that drops the
            // packets costs connect_seconds whatever the number of its addresses.
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(connect_seconds);
            // Whether an address refused the connection, which its error tells from a network that drops the packets.
            bool refused = false;
            for (const ADDRINFOEXW* a = list; a && std::chrono::steady_clock::now() < deadline; a = a->ai_next)
            {
                if ((a->ai_family != AF_INET && a->ai_family != AF_INET6) || !a->ai_addr) continue;
                sockaddr_storage address = {};
                std::memcpy(&address, a->ai_addr, std::min(sizeof(address), static_cast<size_t>(a->ai_addrlen)));
                const u_short net_port = htons(static_cast<u_short>(port));
                if (a->ai_family == AF_INET) reinterpret_cast<sockaddr_in*>(&address)->sin_port = net_port;
                else reinterpret_cast<sockaddr_in6*>(&address)->sin6_port = net_port;
                const SOCKET sock = socket(a->ai_family, SOCK_STREAM, IPPROTO_TCP);
                if (sock == INVALID_SOCKET) continue;
                u_long nonblocking = 1;
                ioctlsocket(sock, FIONBIO, &nonblocking);
                bool open = connect(sock, reinterpret_cast<const sockaddr*>(&address),
                    static_cast<int>(a->ai_addrlen)) == 0;
                if (!open && WSAGetLastError() == WSAEWOULDBLOCK)
                {
                    while (!cancelled && std::chrono::steady_clock::now() < deadline)
                    {
                        fd_set writable, failed;
                        FD_ZERO(&writable);
                        FD_ZERO(&failed);
                        FD_SET(sock, &writable);
                        FD_SET(sock, &failed);
                        timeval slice = { 0, 100000 };
                        const int r = select(0, nullptr, &writable, &failed, &slice);
                        if (r == 0) continue;
                        open = r > 0 && FD_ISSET(sock, &writable) && !FD_ISSET(sock, &failed);
                        refused = refused || !open;
                        break;
                    }
                }
                else if (!open)
                {
                    refused = true;
                }
                closesocket(sock);
                if (open) return true;
                if (cancelled)
                {
                    error = cancelled_error();
                    return false;
                }
            }
            error = refused ? std::string("the connection is refused")
                : "no answer within " + std::to_string(connect_seconds) + " s";
            return false;
        }

        // Releases a resolution that the system ended, with its addresses.
        void free_lookup(std::unique_ptr<lookup>& l)
        {
            if (!l) return;
            if (l->result) FreeAddrInfoExW(l->result);
            CloseHandle(l->overlapped.hEvent);
            l.reset();
        }

        /*
            Resolves host within connect_seconds, giving up at once when the downloads are
            cancelled, unless cancellable is false.  Returns the resolution with its addresses,
            or null: with error when the name is not resolved, without error when the system
            lacks the functions of a bounded resolution, the name being then left to the client.
        */
        std::unique_ptr<lookup> lookup_bounded(const std::string& host, std::string& error, bool cancellable = true)
        {
            error.clear();
            // Functions of Windows 8 and later, absent from the headers of MinGW.
            const HMODULE ws2 = GetModuleHandleW(L"ws2_32.dll");
            const auto cancel = ws2 ? reinterpret_cast<addrinfo_cancel_function>(
                reinterpret_cast<void*>(GetProcAddress(ws2, "GetAddrInfoExCancel"))) : nullptr;
            const auto overlapped_result = ws2 ? reinterpret_cast<addrinfo_result_function>(
                reinterpret_cast<void*>(GetProcAddress(ws2, "GetAddrInfoExOverlappedResult"))) : nullptr;
            if (!cancel || !overlapped_result) return nullptr;
            std::unique_ptr<lookup> l(new lookup());
            l->overlapped.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (!l->overlapped.hEvent) return nullptr;
            ADDRINFOEXW hints = {};
            hints.ai_family = AF_UNSPEC;
            hints.ai_socktype = SOCK_STREAM;
            const std::wstring name = widen(host);
            INT rc = GetAddrInfoExW(name.c_str(), nullptr, NS_DNS, nullptr, &hints, &l->result, nullptr,
                &l->overlapped, nullptr, &l->handle);
            if (rc == WSA_IO_PENDING)
            {
                const HANDLE waits[2] = { l->overlapped.hEvent, cancellable ? cancel_event() : nullptr };
                const DWORD w = WaitForMultipleObjects(cancellable ? 2 : 1, waits, FALSE,
                    static_cast<DWORD>(connect_seconds) * 1000);
                if (w != WAIT_OBJECT_0)
                {
                    cancel(&l->handle);
                    // The system releases the request once it ends it; a request it does not
                    // end in time is left to it, with its memory.
                    if (WaitForSingleObject(l->overlapped.hEvent, 2000) != WAIT_OBJECT_0) l.release();
                    else free_lookup(l);
                    error = w == WAIT_OBJECT_0 + 1 ? cancelled_error()
                        : "the name is not resolved within " + std::to_string(connect_seconds) + " s";
                    return nullptr;
                }
                rc = overlapped_result(&l->overlapped);
            }
            if (rc != NO_ERROR)
            {
                error = "the name cannot be resolved (error " + std::to_string(rc) + ")";
                free_lookup(l);
                return nullptr;
            }
            return l;
        }
#endif

        /*
            Resolves the name of a server and checks that it answers on its port, within
            connect_seconds for each, giving up at once when the downloads are cancelled.
            The answer of the resolution stays in the cache of the system, where the client
            that follows finds it, and its connection, which cannot be interrupted, finds a
            server that answers.  Elsewhere than on Windows, the client resolves and
            connects by itself, bounded by connect_seconds.
        */
        bool reach_bounded(const std::string& host, int port, std::string& error)
        {
#if defined(_WIN32)
            if (host == "localhost") return true;
            std::unique_ptr<lookup> l = lookup_bounded(host, error);
            // Without the functions of a bounded resolution, the client resolves the name.
            if (!l) return error.empty();
            const bool ok = probe(l->result, port, error);
            free_lookup(l);
            return ok;
#else
            (void)host;
            (void)port;
            (void)error;
            return true;
#endif
        }

        /*
            The text of an IPv4 or IPv6 address of a resolution, empty for another family; with
            zone, an IPv6 address of a scope keeps its zone, the interface a connection leaves by
            ("fe80::1%12").
        */
        std::string numeric_address(const sockaddr* a, bool zone = false)
        {
            char text[INET6_ADDRSTRLEN] = {};
            const void* bytes = nullptr;
            unsigned long scope = 0;
            if (a && a->sa_family == AF_INET) bytes = &reinterpret_cast<const sockaddr_in*>(a)->sin_addr;
            else if (a && a->sa_family == AF_INET6)
            {
                const sockaddr_in6* v6 = reinterpret_cast<const sockaddr_in6*>(a);
                bytes = &v6->sin6_addr;
                scope = static_cast<unsigned long>(v6->sin6_scope_id);
            }
            if (!bytes || !inet_ntop(a->sa_family, bytes, text, sizeof(text))) return std::string();
            return zone && scope != 0 ? std::string(text) + "%" + std::to_string(scope) : std::string(text);
        }

        // Resolves host with getaddrinfo(), which answers in the time of the resolver of the system.
        bool resolve_unbounded(const std::string& host, std::vector<std::string>& addresses, std::string& error,
            bool zone = false)
        {
            addrinfo hints = {};
            hints.ai_family = AF_UNSPEC;
            hints.ai_socktype = SOCK_STREAM;
            addrinfo* list = nullptr;
            const int rc = getaddrinfo(host.c_str(), nullptr, &hints, &list);
            if (rc != 0)
            {
                error = "the name cannot be resolved (error " + std::to_string(rc) + ")";
                return false;
            }
            for (const addrinfo* a = list; a; a = a->ai_next)
            {
                const std::string text = numeric_address(a->ai_addr, zone);
                if (!text.empty()) addresses.push_back(text);
            }
            freeaddrinfo(list);
            return true;
        }

        // The port of an origin, "https://host:port": five digits at most, else the port of the scheme.
        int port_of(const std::string& origin)
        {
            const bool https = origin.compare(0, 8, "https://") == 0;
            const std::string h = origin.substr(origin.find("://") + 3);
            const size_t bracket = h.find(']');
            const size_t colon = h.find(':', bracket == std::string::npos ? 0 : bracket);
            const std::string digits = colon == std::string::npos ? std::string() : h.substr(colon + 1);
            const bool number = !digits.empty() && digits.size() <= 5
                && digits.find_first_not_of("0123456789") == std::string::npos;
            const int port = number ? std::atoi(digits.c_str()) : 0;
            return port > 0 && port < 65536 ? port : https ? 443 : 80;
        }

        // The client for one address, the server or the proxy reached first; via_proxy tells which.
        std::shared_ptr<httplib::Client> open(const url_parts& u, int timeout_seconds, std::string& error,
            bool& via_proxy)
        {
            const std::string proxy = proxy_for(u.origin);
            proxy_address p;
            via_proxy = !proxy.empty() && parse_proxy(proxy, p);
            if (via_proxy ? !reach_bounded(lower(p.host), p.port, error)
                          : !reach_bounded(host_of(u.origin), port_of(u.origin), error))
            {
                if (!cancelled) error = (via_proxy ? "the proxy cannot be reached: " : "the server cannot be reached: ")
                    + error;
                return nullptr;
            }
            return make_client(u.origin, proxy, timeout_seconds);
        }

        // The address a redirection leads to, from the address that answered it.
        bool redirection(const std::string& from, const std::string& location, std::string& to, std::string& error)
        {
            url_parts u;
            parse_url(from, u);
            if (location.find("://") != std::string::npos) to = location;
            else if (location.compare(0, 2, "//") == 0) to = from.substr(0, from.find("://") + 1) + location;
            else if (!location.empty() && location[0] == '/') to = u.origin + location;
            else
            {
                const std::string path = u.target.substr(0, u.target.find('?'));
                to = u.origin + path.substr(0, path.rfind('/') + 1) + location;
            }
            if (from.compare(0, 8, "https://") == 0 && to.compare(0, 8, "https://") != 0)
            {
                error = "a redirection leads to an address without https";
                return false;
            }
            return true;
        }

        const int max_redirections = 5;
    }

    std::shared_ptr<httplib::Client> http_client(const std::string& origin, int timeout_seconds,
        std::string& error)
    {
        if (cancelled)
        {
            error = cancelled_error();
            return nullptr;
        }
        url_parts u;
        u.origin = origin;
        u.target = "/";
        bool via_proxy = false;
        return open(u, timeout_seconds, error, via_proxy);
    }

    void set_http_proxy(const std::string& setting)
    {
        std::lock_guard<std::mutex> lock(proxy_m);
        proxy_setting = setting;
    }

    bool valid_proxy_setting(const std::string& setting)
    {
        proxy_address p;
        return setting.empty() || setting == "none" || (setting.size() <= 512 && parse_proxy(setting, p));
    }

    void http_cancel_all(const std::string& reason)
    {
        std::vector<std::shared_ptr<httplib::Client>> clients;
        {
            std::lock_guard<std::mutex> lock(active_m);
            cancel_reason = reason;
            cancelled = true;
            clients.assign(active.begin(), active.end());
        }
#if defined(_WIN32)
        SetEvent(cancel_event());
#endif
        // stop() waits for a connection being opened to be open: each client is stopped
        // from a thread of its own, which keeps it alive, so that no caller waits.
        for (const auto& c : clients) std::thread([c]() { c->stop(); }).detach();
    }

    void http_restore()
    {
        cancelled = false;
#if defined(_WIN32)
        ResetEvent(cancel_event());
#endif
    }

    bool http_cancelled()
    {
        return cancelled;
    }

    http_registration::http_registration(const std::shared_ptr<httplib::Client>& c) : c_(c)
    {
        std::lock_guard<std::mutex> lock(active_m);
        active.insert(c_);
    }

    http_registration::~http_registration()
    {
        std::lock_guard<std::mutex> lock(active_m);
        active.erase(c_);
    }

    bool http_proxy_for(const std::string& origin, std::string& host, int& port, std::string& user,
        std::string& password)
    {
        proxy_address p;
        const std::string proxy = proxy_for(origin);
        const bool via_proxy = !proxy.empty() && parse_proxy(proxy, p);
        host = via_proxy ? p.host : std::string();
        port = via_proxy ? p.port : 0;
        user = via_proxy ? p.user : std::string();
        password = via_proxy ? p.password : std::string();
        return via_proxy;
    }

    bool http_resolve(const std::string& host, std::vector<std::string>& addresses, std::string& error)
    {
        addresses.clear();
        if (cancelled)
        {
            error = cancelled_error();
            return false;
        }
#if defined(_WIN32)
        std::unique_ptr<lookup> l = lookup_bounded(host, error);
        if (l)
        {
            for (const ADDRINFOEXW* a = l->result; a; a = a->ai_next)
            {
                const std::string text = numeric_address(a->ai_addr);
                if (!text.empty()) addresses.push_back(text);
            }
            free_lookup(l);
        }
        // Without the functions of a bounded resolution, the resolver of the system answers in its own time.
        else if (!error.empty() || !resolve_unbounded(host, addresses, error))
        {
            return false;
        }
#else
        if (!resolve_unbounded(host, addresses, error)) return false;
#endif
        if (cancelled)
        {
            error = cancelled_error();
            return false;
        }
        if (addresses.empty())
        {
            error = "the name has no address";
            return false;
        }
        return true;
    }

    bool http_resolve_local(const std::string& host, std::vector<std::string>& addresses, std::string& error)
    {
        addresses.clear();
#if defined(_WIN32)
        std::unique_ptr<lookup> l = lookup_bounded(host, error, false);
        if (l)
        {
            for (const ADDRINFOEXW* a = l->result; a; a = a->ai_next)
            {
                const std::string text = numeric_address(a->ai_addr, true);
                if (!text.empty()) addresses.push_back(text);
            }
            free_lookup(l);
        }
        else if (!error.empty() || !resolve_unbounded(host, addresses, error, true))
        {
            return false;
        }
#else
        if (!resolve_unbounded(host, addresses, error, true)) return false;
#endif
        if (addresses.empty())
        {
            error = "the name has no address";
            return false;
        }
        return true;
    }

    namespace
    {
        using clock_type = std::chrono::steady_clock;

        /*
            The failure of a transfer, told by its time as well: httplib reports a wait beyond the
            bound of a read, or of the whole request, as a read that fails.  last_data is the time
            the request left or the last data arrived.
        */
        std::string failure_of(httplib::Error e, clock_type::time_point last_data, clock_type::time_point deadline,
            int read_seconds, int total_seconds, bool via_proxy)
        {
            const auto now = clock_type::now();
            const auto margin = std::chrono::milliseconds(100);
            const bool waited = e == httplib::Error::Read || e == httplib::Error::Timeout;
            if (waited && now + margin >= deadline)
                return "no complete answer arrives within " + std::to_string(total_seconds) + " s";
            if (waited && now - last_data + margin >= std::chrono::seconds(read_seconds))
                return "no data arrives within " + std::to_string(read_seconds) + " s";
            return transfer_text(e, read_seconds, via_proxy);
        }

        // The address of the first request, or of a redirection, as a client reads it; false with the error otherwise.
        bool parse_hop(const std::string& current, int hop, url_parts& u, std::string& error)
        {
            if (parse_url(current, u)) return true;
            error = hop == 0 ? "the address is invalid" : "a redirection leads to an invalid address";
            return false;
        }

        // The files are asked as they are published, without an encoding of the transfer.
        const char* const identity = "identity";

        // Whether an answer carries the headers with which the hub of the models states a refusal of its own.
        bool states_refusal(const httplib::Response& res)
        {
            return res.has_header("X-Error-Code") || res.has_header("X-Error-Message");
        }

        // http_get(), which may throw.
        bool get_whole(const std::string& url, std::string& body, std::string& error, size_t max_bytes,
            int read_seconds, int total_seconds, http_answer& answer)
        {
            const auto deadline = clock_type::now() + std::chrono::seconds(total_seconds);
            const httplib::Headers headers = { { "Accept-Encoding", identity } };
            std::string current = url, asked;
            for (int hop = 0; hop <= max_redirections; ++hop)
            {
                url_parts u;
                if (!parse_hop(current, hop, u, error)) return false;
                if (hop == 0) asked = u.origin;
                if (cancelled)
                {
                    error = cancelled_error();
                    return false;
                }
                bool via_proxy = false;
                const std::shared_ptr<httplib::Client> c = open(u, read_seconds, error, via_proxy);
                if (!c) return false;
                http_registration reg(c);
                // A cancellation between the resolution and the registration.
                if (cancelled)
                {
                    error = cancelled_error();
                    return false;
                }
                const long long left = std::chrono::duration_cast<std::chrono::milliseconds>(
                    deadline - clock_type::now()).count();
                if (left <= 0)
                {
                    error = "no complete answer arrives within " + std::to_string(total_seconds) + " s";
                    return false;
                }
                c->set_max_timeout(static_cast<time_t>(left));
                body.clear();
                bool too_big = false, page = false;
                int status = 0;
                std::string location;
                httplib::Result r;
                auto last_data = clock_type::now();
                answer = http_answer();
                answer.redirected = u.origin != asked;
                try
                {
                    r = c->Get(u.target, headers,
                        [&](const httplib::Response& res) {
                            last_data = clock_type::now();
                            status = res.status;
                            if (res.status >= 300 && res.status < 400) location = res.get_header_value("Location");
                            answer.page = web_page(res.get_header_value("Content-Type"));
                            answer.hub_error = states_refusal(res);
                            page = res.status == 200 && answer.page;
                            return res.status == 200 && !page && !cancelled;
                        },
                        [&](const char* data, size_t n) {
                            if (cancelled) return false;
                            if (body.size() + n > max_bytes)
                            {
                                too_big = true;
                                return false;
                            }
                            body.append(data, n);
                            last_data = clock_type::now();
                            return true;
                        });
                }
                catch (const connection_cancelled&)
                {
                }
                if (cancelled)
                {
                    error = cancelled_error();
                    return false;
                }
                if (!location.empty())
                {
                    if (!redirection(current, location, current, error)) return false;
                    continue;
                }
                // The status of the answer, or of the proxy that refused to open the tunnel (407).
                const int answered = status != 0 ? status : r ? r->status : 0;
                answer.status = answered;
                if (too_big) error = "the answer is larger than expected";
                else if (page) error = web_page_text;
                else if (answered != 0 && answered != 200) error = status_text(answered);
                else if (!r || r.error() != httplib::Error::Success)
                    error = failure_of(r.error(), last_data, deadline, read_seconds, total_seconds, via_proxy);
                else
                    return true;
                return false;
            }
            error = "the redirections go on beyond " + std::to_string(max_redirections);
            return false;
        }

        // http_get_range(), which may throw.
        bool get_range(const std::string& url, uint64_t from, int64_t to,
            const std::function<bool(const char*, size_t)>& receiver, std::string& error, uint64_t* total,
            http_answer& answer)
        {
            const int read_seconds = bounded(30, test_read_seconds);
            httplib::Headers headers = { { "Accept-Encoding", identity } };
            const bool ranged = from > 0 || to >= 0;
            if (ranged)
            {
                const std::string last = to >= 0 ? std::to_string(to) : std::string();
                headers.emplace("Range", "bytes=" + std::to_string(from) + "-" + last);
            }
            // The bytes asked for, when the range has an end: the receiver gets no more than them.
            const bool limited = to >= 0 && static_cast<uint64_t>(to) >= from;
            const uint64_t wanted = limited ? static_cast<uint64_t>(to) - from + 1 : 0;
            std::string current = url, asked;
            for (int hop = 0; hop <= max_redirections; ++hop)
            {
                url_parts u;
                if (!parse_hop(current, hop, u, error)) return false;
                if (hop == 0) asked = u.origin;
                if (cancelled)
                {
                    error = cancelled_error();
                    return false;
                }
                bool via_proxy = false;
                const std::shared_ptr<httplib::Client> c = open(u, read_seconds, error, via_proxy);
                if (!c) return false;
                http_registration reg(c);
                if (cancelled)
                {
                    error = cancelled_error();
                    return false;
                }
                bool refused_range = false;
                bool other_range = false;
                bool page = false;
                bool stopped = false;
                bool complete = false;
                uint64_t delivered = 0;
                int status = 0;
                std::string location;
                httplib::Result r;
                auto last_data = clock_type::now();
                answer = http_answer();
                answer.redirected = u.origin != asked;
                try
                {
                    r = c->Get(u.target, headers,
                        [&](const httplib::Response& res) {
                            last_data = clock_type::now();
                            status = res.status;
                            if (res.status >= 300 && res.status < 400)
                            {
                                location = res.get_header_value("Location");
                                return false;
                            }
                            answer.page = web_page(res.get_header_value("Content-Type"));
                            answer.hub_error = states_refusal(res);
                            const std::string cr = res.get_header_value("Content-Range");
                            if (total)
                            {
                                *total = 0;
                                const size_t slash = cr.find('/');
                                if (slash != std::string::npos && cr.substr(slash + 1) != "*")
                                    *total = std::strtoull(cr.substr(slash + 1).c_str(), nullptr, 10);
                                else if (res.status == 200 && res.has_header("Content-Length"))
                                    *total = std::strtoull(res.get_header_value("Content-Length").c_str(), nullptr, 10);
                            }
                            // A web page in place of the file, which writing it would corrupt.
                            const bool answers = res.status == 200 || res.status == 206;
                            if (answers && web_page(res.get_header_value("Content-Type")))
                            {
                                page = true;
                                return false;
                            }
                            if (from > 0 && res.status == 200)
                            {
                                refused_range = true;
                                return false;
                            }
                            // A part of the resource starts where it was asked: "bytes <first>-<last>/<size>".
                            if (ranged && res.status == 206)
                            {
                                const size_t unit = cr.find("bytes ");
                                const std::string first = unit == std::string::npos ? std::string()
                                    : cr.substr(unit + 6);
                                const bool digits = !first.empty() && first[0] >= '0' && first[0] <= '9';
                                if (!digits || std::strtoull(first.c_str(), nullptr, 10) != from)
                                {
                                    other_range = true;
                                    return false;
                                }
                            }
                            return (res.status == 200 || res.status == 206) && !cancelled;
                        },
                        [&](const char* data, size_t n) {
                            const size_t take = limited
                                ? static_cast<size_t>(std::min<uint64_t>(n, wanted - delivered)) : n;
                            if (cancelled || (take > 0 && !receiver(data, take)))
                            {
                                stopped = true;
                                return false;
                            }
                            delivered += take;
                            last_data = clock_type::now();
                            // The bytes asked for have come: what an answer sends beyond them is not read.
                            if (limited && delivered >= wanted)
                            {
                                complete = true;
                                return false;
                            }
                            return true;
                        });
                }
                catch (const connection_cancelled&)
                {
                }
                if (cancelled || stopped)
                {
                    error = cancelled ? cancelled_error() : std::string("the transfer is stopped");
                    return false;
                }
                if (complete) return true;
                if (!location.empty())
                {
                    if (!redirection(current, location, current, error)) return false;
                    continue;
                }
                // The status of the answer, or of the proxy that refused to open the tunnel (407).
                const int answered = status != 0 ? status : r ? r->status : 0;
                answer.status = answered;
                if (page) error = web_page_text;
                else if (refused_range) error = "the server does not resume downloads";
                else if (other_range) error = "the server answers with another range than the one asked";
                else if (answered != 0 && answered != 200 && answered != 206) error = status_text(answered);
                else if (!r || r.error() != httplib::Error::Success)
                    error = failure_of(r.error(), last_data, clock_type::time_point::max(), read_seconds, 0, via_proxy);
                else if (limited && delivered < wanted) error = "the answer ends before the bytes asked for";
                else
                    return true;
                return false;
            }
            error = "the redirections go on beyond " + std::to_string(max_redirections);
            return false;
        }
    }

    bool http_withdrawn(const http_answer& answer)
    {
        if (answer.page || answer.redirected) return false;
        if (answer.status == 404 || answer.status == 410 || answer.status == 451) return true;
        return (answer.status == 401 || answer.status == 403) && answer.hub_error;
    }

    bool http_get(const std::string& url, std::string& body, std::string& error, size_t max_bytes, int timeout_seconds,
        int total_seconds, http_answer* answer)
    {
        http_answer unused;
        http_answer& told = answer ? *answer : unused;
        told = http_answer();
        // An exception of httplib becomes the error of the request, which never leaves this function.
        try
        {
            return get_whole(url, body, error, max_bytes, bounded(timeout_seconds, test_read_seconds),
                bounded(total_seconds, test_total_seconds), told);
        }
        catch (const std::exception& e)
        {
            error = std::string("the transfer fails: ") + e.what();
        }
        catch (...)
        {
            error = "the transfer fails";
        }
        return false;
    }

    bool http_get_range(const std::string& url, uint64_t from, int64_t to,
        const std::function<bool(const char*, size_t)>& receiver, std::string& error, uint64_t* total,
        http_answer* answer)
    {
        http_answer unused;
        http_answer& told = answer ? *answer : unused;
        told = http_answer();
        // An exception of httplib or of the receiver becomes the error of the request, which never leaves here.
        try
        {
            return get_range(url, from, to, receiver, error, total, told);
        }
        catch (const std::exception& e)
        {
            error = std::string("the transfer fails: ") + e.what();
        }
        catch (...)
        {
            error = "the transfer fails";
        }
        return false;
    }

    void http_bounds_for_tests(int read_seconds, int total_seconds)
    {
        test_read_seconds = read_seconds;
        test_total_seconds = total_seconds;
    }

    std::string without_queries(const std::string& message)
    {
        std::string out = message;
        size_t from = 0;
        for (;;)
        {
            const size_t scheme = out.find("://", from);
            if (scheme == std::string::npos) break;
            size_t end = scheme + 3;
            while (end < out.size() && out[end] != ' ' && out[end] != '\t' && out[end] != '\n' && out[end] != '\r'
                && out[end] != '"' && out[end] != '\'')
                ++end;
            // The punctuation that follows an address in a message, "<address>: status 404", is not part of it.
            while (end > scheme + 3 && (out[end - 1] == ':' || out[end - 1] == ',' || out[end - 1] == ';'
                || out[end - 1] == ')'))
                --end;
            const size_t query = out.find('?', scheme + 3);
            if (query != std::string::npos && query < end)
            {
                out.erase(query, end - query);
                end = query;
            }
            from = end;
        }
        return out;
    }

}
