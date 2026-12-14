// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_HOST_HTTP_FETCH_H_
#define ALBIREO_HOST_HTTP_FETCH_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

/*
    The downloads of the service: the update feed, the catalog of the models, the
    installers and the model files.  Every request runs on a thread of its own caller, a
    background task of the service, and is bounded in time at each stage: the resolution
    of the name of the server (on Windows), the connection, then each wait for data.  A
    service that stops, or that the settings put offline, calls http_cancel_all(), which
    ends the requests in progress at their next stage and makes the following ones fail at
    once, so that an unreachable network, as on a machine without Internet access, never
    delays the service.  The files are asked as they are published ("Accept-Encoding:
    identity"): their signatures and their hashes cover their exact bytes, and a range counts
    the bytes of the file.

    The web access of the agent mode (web_access.h) makes its own requests with the same
    proxy (http_proxy_for()), the same bounded resolution (http_resolve()) and the same
    cancellation (http_registration).
*/

namespace httplib { class Client; }

namespace albireo
{

    struct url_parts
    {
        std::string origin;   // "https://host:port"
        std::string target;   // "/path?query"
    };

    bool parse_url(const std::string& url, url_parts& out);

    /*!
        ensures
            - Sets the proxy of the downloads that follow, from the "proxy" setting:
                - "" uses the proxy of the system: the variables HTTPS_PROXY and HTTP_PROXY
                  (with NO_PROXY), then, on Windows, the proxy of WinHTTP that
                  "netsh winhttp set proxy" configures for the services;
                - "none" connects directly;
                - "http://[user:password@]host[:port]" names a proxy, reached with CONNECT.
            - The local addresses are always reached directly.
    !*/
    void set_http_proxy(const std::string& setting);

    // Whether a value of the "proxy" setting is valid.
    bool valid_proxy_setting(const std::string& setting);

    /*!
        ensures
            - Ends the downloads in progress: a transfer stops at once, and on Windows a
              name being resolved or a server being reached as well.  A connection that
              httplib is opening, its TLS handshake or the answer of a proxy included,
              ends within its bounds (connect_seconds, then the timeout of the request
              for the proxy).  A request about to connect opens nothing: its client checks
              the cancellation before its socket connects.
            - Makes the downloads that follow fail at once, until http_restore().
            - reason becomes the error of the downloads it ends or refuses.
    !*/
    void http_cancel_all(const std::string& reason);
    void http_restore();
    bool http_cancelled();

    // Seconds allowed to resolve the name of a server, and to connect to it.
    const int connect_seconds = 10;

    struct http_answer
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                What answered a download that failed: the status of the answer, 0 when none
                came; whether the answer was a web page, as a proxy or a filter of the network
                sends one in place of the server; whether it came from another server than
                the one of the address asked, a server of contents a redirection led to,
                the redirections that stay on the server of the address not counting; and
                whether the answer carries the error headers with which the hub of the models
                states its own refusals (X-Error-Code, X-Error-Message).
        !*/
        int status = 0;
        bool page = false;
        bool redirected = false;
        bool hub_error = false;
    };

    /*!
        ensures
            - Returns true when answer tells that the server of the address asked no longer
              publishes the file: a status 404, 410 or 451, or a status 401 or 403 that
              carries the error headers of the hub, given by that server itself and with no
              web page.  The hub answers a request without credentials so for a file or a
              revision that was deleted (404) and for a repository that was deleted, made
              private or closed (401, 403).
            - Returns false for the other failures, which another attempt may not meet: no
              answer, a web page, a status 401 or 403 without these headers, as a proxy or a
              filter of the network gives one, a status of a server of contents or of a
              server that fails.
    !*/
    bool http_withdrawn(const http_answer& answer);

    /*!
        ensures
            - Downloads url into body, following up to five redirections, verifying the
              certificates of https servers against those of the system.  Fails beyond
              max_bytes, when no data arrives during timeout_seconds, when the whole request
              takes more than total_seconds, and when a web page (text/html) answers in place
              of the file, as a proxy or a filter of the network sends one.
            - The errors tell the kind of failure ("the request is answered with the status
              403") and never name the address or its host, which the callers name as they
              need.  answer, when given, receives what answered a request that failed.
            - Never throws: an exception of the transfer becomes its error.
    !*/
    bool http_get(const std::string& url, std::string& body, std::string& error, size_t max_bytes = 16u << 20,
        int timeout_seconds = 20, int total_seconds = 120, http_answer* answer = nullptr);

    /*!
        ensures
            - Downloads the bytes [from, to] of url (to < 0: up to the end), handing them to
              receiver as they arrive; receiver returns false to stop.  Redirections are
              followed with the same range.
            - total, when given, receives the size of the whole resource when the server
              tells it (Content-Range or Content-Length), 0 otherwise.
            - Fails when the server ignores the range of a request that does not start at
              0, answers with a range that starts elsewhere, or answers with a web page
              (text/html), since writing its answer would corrupt the file; fails when no
              data arrives during 30 s.
            - With to >= 0, the receiver gets the bytes [from, to] at most: the reading ends
              once they have come, the answer of a server that ignores the range included,
              and an answer that ends before them fails.
            - The errors and answer are those of http_get(), and the function never throws
              either: an exception of the transfer or of receiver becomes its error.
    !*/
    bool http_get_range(const std::string& url, uint64_t from, int64_t to,
        const std::function<bool(const char*, size_t)>& receiver, std::string& error, uint64_t* total = nullptr,
        http_answer* answer = nullptr);

    /*
        The message with the query of each address it quotes left out, where a signature or a key may
        lie; a space, a tab, an end of line or a quotation mark ends an address.
    */
    std::string without_queries(const std::string& message);

    /*!
        Reserved for the tests (tests/test_host.cpp).  No setting and no route reaches it.
        ensures
            - Bounds each wait for data of http_get() and http_get_range() by read_seconds,
              and each whole request of http_get() by total_seconds, when they are above 0
              and below the bounds of the callers; 0 gives the callers their bounds back.
    !*/
    void http_bounds_for_tests(int read_seconds, int total_seconds);

    /*!
        ensures
            - Gives in host and port the proxy through which the downloads reach origin
              ("https://host:port"), as set_http_proxy() chooses it, with its user and its
              password when it has them.
            - Returns false when origin is reached directly: the setting "none", no proxy of
              the system, a local address or a host of NO_PROXY.
    !*/
    bool http_proxy_for(const std::string& origin, std::string& host, int& port, std::string& user,
        std::string& password);

    /*!
        ensures
            - Gives in addresses the IPv4 and IPv6 addresses of the name host, as text
              ("93.184.215.14", "2606:2800:21f:cb07:6820:80da:af6b:8b2c"), in the order of the
              resolver of the system.  On Windows the resolution takes connect_seconds at most
              and ends at once when the downloads are cancelled.
            - Returns false with error when the name is not resolved or when the downloads are
              cancelled.
    !*/
    bool http_resolve(const std::string& host, std::vector<std::string>& addresses, std::string& error);

    /*!
        ensures
            - Resolves the name host as http_resolve() does, within the same bound on Windows,
              whether the downloads are cancelled or not: the offline mode resolves so the names
              of the engines of its local network.  An IPv6 address of a scope keeps its zone
              ("fe80::1%12").
    !*/
    bool http_resolve_local(const std::string& host, std::vector<std::string>& addresses, std::string& error);

    /*!
        ensures
            - Gives a client of origin ("https://host:port") made as those of the downloads: the
              proxy that http_proxy_for() gives, the server or its proxy reached within
              connect_seconds (its name resolved within its bounds on Windows), each wait for
              data bounded by timeout_seconds, redirections left to the caller, and the
              cancellation of http_cancel_all(): a request of the client about to connect once
              the downloads are cancelled leaves it by an exception, which its caller catches
              whatever its type.  The client registers itself with http_registration as any.
            - Returns null with error when the server or its proxy cannot be reached, or the
              downloads are cancelled.
    !*/
    std::shared_ptr<httplib::Client> http_client(const std::string& origin, int timeout_seconds,
        std::string& error);

    class http_registration
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The registration of the client of a request while the request runs, so that
                http_cancel_all() stops it: the downloads of this module register their
                clients, and so do the requests of the web access (web_access.h).
        !*/
    public:
        explicit http_registration(const std::shared_ptr<httplib::Client>& c);
        ~http_registration();
        http_registration(const http_registration&) = delete;
        http_registration& operator=(const http_registration&) = delete;

    private:
        std::shared_ptr<httplib::Client> c_;
    };

}

#endif // ALBIREO_HOST_HTTP_FETCH_H_
