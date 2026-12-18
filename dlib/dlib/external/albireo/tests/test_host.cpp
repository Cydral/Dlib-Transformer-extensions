// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    Checks the files the service writes in its models folder and reads in its imports, in a
    folder of its own, with a local server for the downloads.

        test_host <scratch folder> [port]

    The downloads create, open and rename their files in the models folder reached through
    no link: a partial file or a final name that is a link, a partial file with a second
    name, and a models folder replaced by a link are refused, and the files they lead to stay
    as they were.  The imports read through no link and a single name, an offline bundle
    gives only the files its catalog lists, and a file whose content is that of an installed
    model, one that comes with Albireo included, is not copied again nor recorded over it.
    The links need a system that lets every account make them: they are skipped on Windows.

    A file never takes the name of another installed model; a newer version of an installed
    model takes its names through the function that keeps them from the engine, and a
    replacement it refuses leaves the model as it was, the next one completing from the
    files received.  The ranges of the downloads bring the bytes asked for and no more, a
    damaged database fails its opening as malformed, and the files written atomically leave
    no temporary file.  The files of the models come from their official addresses alone, which
    lie on the local server under /official/: the address of a message loses its query, a file of
    another size or whose bytes fail its hash, a server that answers a web page, a status of
    failure or nothing fail the download with the address and its failure, the progress kept, so
    that a model of eight parts, one of them compressed, resumes with the part it lacked, and a
    cancellation ends a download at once.  An address that answers twice that it no longer publishes
    its file (404, 410 or 451, or 401 or 403 with the error headers of the hub, by itself or after a
    redirection of its own server, and without a web page) ends the download with the code
    download_unavailable, its progress and its partial files dropped and its address kept for seven
    days; the same statuses from a web page, from another server a redirection led to, and 401 or
    403 without these headers stay failures of the transfer.  The catalog and the feed of the
    updates come from the folder of the versions alone,
    which the tests serve under /dist/ (distribution_for_tests()): the signed catalog and the
    signed feed of the repository are read from it, their signatures checked, and a file the
    folder lacks, a signature that fails, a web page with 200 and with 403, a proxy asking for its
    authentication, a connection reset or refused, and a server that stalls or sends its answer
    byte by byte beyond the bounds the tests shorten each fail with the address and the failure,
    let no exception out and leave the local server answering.  The installer of an update is
    written through a new partial file and takes its name once it has the size and the hash the
    feed names.  The settings of an earlier version (public_link, the providers and the key of
    the search) are read without error and leave settings.json at the start.  The test works in a
    data folder of its own (set_data_dir()), never in the one of an installed service.

    The web access reads public addresses only: the addresses on both sides of each range that
    is not public, the addresses refused before any connection (user information, schemes, names
    of a single label, the names and the numeric forms of the loopback), then, the loopback
    allowed for the tests, the pages of the local server: a page, a text cut at 2 MB, a type
    refused, the PDF files above 20 MB refused, a redirection to a private address refused.  The
    search of Wikipedia answers from the same server with its documents.  Both routes refuse to
    work offline or with the web access turned off, and a search without provider is refused.
    The relay keeps its secret in relay.secret, never in settings.json, for the provider, the
    address and the user it was given for, and keeps beside it what was given for the other
    providers, which a return to one of them finds again; it restores the substitutes of an
    answer cut at any place, at the boundaries of words, its memory of the pseudonymization
    serves a text again without Pseudalis and forgets the oldest and the idle values, and its
    requests reach a local server that answers as an engine of the interface of OpenAI, as
    OpenAI itself (the Responses interface), as Ollama and as Claude, and as Pseudalis: the texts
    and the descriptions of the images leave pseudonymized, the answers come back with their
    values, and a refusal of the key names neither the key nor the address.

    The storage that the browsers keep for the web application, which the uninstaller deletes, is
    found in the profiles of an account by the names of its origins and by what the application
    writes there, profile by profile, and deleted through no link: a link inside goes alone, and a
    link on the way from the folder of the account refuses the deletion.

    A binary stream where text is read (1.1.9): a document whose strings, member names included,
    hold bytes outside UTF-8 or a NUL character names the place of the first one, which the routes
    refuse, the control characters of a text staying text; the log writes each message as one line,
    its line ends, control characters, bytes outside UTF-8, C1 controls, separators and marks of
    direction escaped.
*/

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <netinet/in.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <zlib.h>

#include <dlib/data_io/gguf_reader.h>
#include <dlib/external/httplib/httplib.h>
#if defined(_WIN32)
#include <windows.h>
#endif

#include "../common/browser_storage.h"
#include "../common/builtin_models.h"
#include "../common/engine_api.h"
#include "../common/log.h"
#include "../common/platform.h"
#include "../common/version.h"
#include "../host/crypto.h"
#include "../host/distribution.h"
#include "../host/http_fetch.h"
#include "../host/model_fit.h"
#include "../host/models.h"
#include "../host/pseudonyms.h"
#include "../host/relay.h"
#include "../host/settings.h"
#include "../host/store.h"
#include "../host/updater.h"
#include "../host/web_access.h"
#include "tiny_gguf.h"

namespace
{
    using albireo::json;

    int failures = 0;

#if defined(_WIN32)
    // Whether the process runs with the rights of an administrator, the token of its account elevated.
    bool elevated()
    {
        HANDLE token = nullptr;
        if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) return false;
        TOKEN_ELEVATION elevation = {};
        DWORD size = 0;
        const bool ok = GetTokenInformation(token, TokenElevation, &elevation, sizeof(elevation), &size)
            && elevation.TokenIsElevated != 0;
        CloseHandle(token);
        return ok;
    }
#endif

    void check(bool ok, const std::string& what)
    {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
        if (!ok) ++failures;
    }

    void write_text(const std::string& path, const std::string& text)
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out << text;
    }

    std::string read_text(const std::string& path)
    {
        std::string data;
        albireo::read_file(path, data);
        return data;
    }

    // A content of size bytes that differs with seed.
    std::string blob(size_t size, char seed)
    {
        std::string b(size, '\0');
        for (size_t i = 0; i < size; ++i) b[i] = static_cast<char>(seed + i * 31 + (i >> 9));
        return b;
    }

    json catalog_entry(const std::string& id, const std::string& content, const std::string& url)
    {
        json f = json::object();
        f["url"] = url;
        f["size"] = static_cast<unsigned long long>(content.size());
        f["sha256"] = albireo::sha256_hex(content);
        json files = json::array();
        files.push_back(f);
        json e = json::object();
        e["id"] = id;
        e["name"] = id;
        e["size"] = static_cast<unsigned long long>(content.size());
        e["sha256"] = albireo::sha256_hex(content);
        e["files"] = files;
        json roles = json::array();
        roles.push_back("general");
        e["roles"] = roles;
        return e;
    }

    // The bytes of content compressed by zlib, as the address of a compressed part gives them.
    std::string deflated(const std::string& content)
    {
        uLongf size = compressBound(static_cast<uLong>(content.size()));
        std::string out(size, '\0');
        if (compress2(reinterpret_cast<Bytef*>(&out[0]), &size, reinterpret_cast<const Bytef*>(content.data()),
                static_cast<uLong>(content.size()), 6) != Z_OK)
            return std::string();
        out.resize(size);
        return out;
    }

    /*
        A catalog entry of several parts, each at its address in urls: contents gives the bytes of each part,
        and packed, when it is not empty for a part, the compressed bytes its address gives ("compression":
        "gzip").
    */
    json parts_entry(const std::string& id, const std::vector<std::string>& contents,
        const std::vector<std::string>& urls, const std::vector<std::string>& packed)
    {
        json files = json::array();
        std::string whole;
        for (size_t i = 0; i < contents.size(); ++i)
        {
            json f = json::object();
            f["url"] = urls[i];
            f["size"] = static_cast<unsigned long long>(contents[i].size());
            f["sha256"] = albireo::sha256_hex(contents[i]);
            if (!packed[i].empty())
            {
                f["compression"] = "gzip";
                f["compressed_size"] = static_cast<unsigned long long>(packed[i].size());
            }
            files.push_back(f);
            whole += contents[i];
        }
        json e = catalog_entry(id, whole, urls[0]);
        e["files"] = files;
        return e;
    }

    /*
        A file of the sources the test is built from, found from the path of this source and empty when the
        sources are not there: below names its folder from the folder of the tests.
    */
    std::string source_file(const std::string& below, const std::string& name)
    {
        const std::string source = __FILE__;
        const size_t slash = source.find_last_of("/\\");
        std::string data;
        if (slash != std::string::npos)
            albireo::read_file(source.substr(0, slash) + "/" + below + "/" + name, data, 16u << 20);
        return data;
    }

    // A file of dist/albireo in the repository, which keeps the signed catalog.
    std::string repository_file(const std::string& name)
    {
        return source_file("../../../../../dist/albireo", name);
    }

    // A file of tests/data: the signed feed of version 1.0.24, which the tests of the updates serve.
    std::string data_file(const std::string& name)
    {
        return source_file("data", name);
    }

    // The number of lines of the recent log that hold text.
    int logged(const std::string& text)
    {
        int n = 0;
        for (const auto& line : albireo::log_file::instance().recent())
            if (line.find(text) != std::string::npos) ++n;
        return n;
    }

    // Waits for the download of id to leave its running states; returns its last state.
    json wait_download(albireo::model_manager& m, const std::string& id)
    {
        for (int i = 0; i < 1200; ++i)
        {
            // The list held by a variable, which the loop reads after the call ends.
            const json downloads = m.downloads();
            for (const auto& d : downloads.elements())
                if (d["id"].as_string() == id)
                {
                    const std::string s = d["state"].as_string();
                    if (s != "queued" && s != "downloading" && s != "verifying") return d;
                }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        return json();
    }

#if !defined(_WIN32)
    bool make_symlink(const std::string& target, const std::string& link)
    {
        return symlink(target.c_str(), link.c_str()) == 0;
    }

    bool make_hard_link(const std::string& target, const std::string& link)
    {
        return ::link(target.c_str(), link.c_str()) == 0;
    }
#endif

    bool installed(albireo::store& db, const std::string& id, albireo::installed_model& m)
    {
        return db.find_model(id, m);
    }

    /*
        A server that accepts each connection, reads its request, and resets it (SO_LINGER at
        0), as a filter of the network that cuts the connections to a site.
    */
    class reset_server
    {
    public:
        ~reset_server() { stop(); }

        bool start(int port)
        {
            listener_ = ::socket(AF_INET, SOCK_STREAM, 0);
            if (listener_ == INVALID_SOCKET) return false;
            int yes = 1;
            setsockopt(listener_, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof(yes));
            sockaddr_in a = {};
            a.sin_family = AF_INET;
            a.sin_port = htons(static_cast<unsigned short>(port));
            a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            if (::bind(listener_, reinterpret_cast<const sockaddr*>(&a), sizeof(a)) != 0 || ::listen(listener_, 8) != 0)
            {
                httplib::detail::close_socket(listener_);
                listener_ = INVALID_SOCKET;
                return false;
            }
            thread_ = std::thread([this]() {
                while (!stopped_)
                {
                    if (!readable(listener_)) continue;
                    const socket_t c = ::accept(listener_, nullptr, nullptr);
                    if (c == INVALID_SOCKET) continue;
                    char request[4096];
                    if (readable(c)) ::recv(c, request, sizeof(request), 0);
                    linger reset;
                    reset.l_onoff = 1;
                    reset.l_linger = 0;
                    setsockopt(c, SOL_SOCKET, SO_LINGER, reinterpret_cast<const char*>(&reset), sizeof(reset));
                    httplib::detail::close_socket(c);
                }
            });
            return true;
        }

        void stop()
        {
            stopped_ = true;
            if (thread_.joinable()) thread_.join();
            if (listener_ != INVALID_SOCKET) httplib::detail::close_socket(listener_);
            listener_ = INVALID_SOCKET;
        }

    private:
        // Whether a socket has data or a connection to give within a tenth of a second.
        static bool readable(socket_t sock)
        {
            fd_set set;
            FD_ZERO(&set);
            FD_SET(sock, &set);
            timeval wait = { 0, 100000 };
            return select(static_cast<int>(sock + 1), &set, nullptr, nullptr, &wait) > 0;
        }

        socket_t listener_ = INVALID_SOCKET;
        std::atomic<bool> stopped_{false};
        std::thread thread_;
    };
}

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::printf("usage: test_host <scratch folder> [port]\n");
        return 2;
    }
    const int port = argc >= 3 ? std::atoi(argv[2]) : 18487;
#if defined(_WIN32)
    /*
        The model manager gives its folders to SYSTEM and the administrators, as in the service, and the
        other accounts can only read them then: without elevation, the test could no longer write in the
        folders it secured.
    */
    if (!elevated())
    {
        std::printf("test_host runs from the session of an administrator: the service gives its folders to SYSTEM "
            "and the administrators\n");
        return 2;
    }
#endif
    const std::string root = albireo::final_path(argv[1]).empty() ? argv[1] : albireo::final_path(argv[1]);
    const std::string work = albireo::join_path(root, "test_host-" + albireo::random_hex(8));
    const std::string models_dir = albireo::join_path(work, "models");
    const std::string outside = albireo::join_path(work, "outside");
    albireo::make_dirs(models_dir);
    albireo::make_dirs(outside);
    // A data folder of its own, on every system: the import folder of an installed service is never touched.
    const std::string data = albireo::join_path(work, "data");
    albireo::set_data_dir(data);
    check(albireo::data_dir() == data, "the test works in a data folder of its own");

    // A binary stream where text is read: the place of the first string that is no text, and the log (1.1.9).
    {
        const auto place = [](const std::string& text) {
            json doc;
            return json::parse(text, doc) ? doc.first_binary_string() : std::string("(not parsed)");
        };
        check(place("{\"a\": [1, {\"b\": \"ok\", \"c\": \"x\\u0000y\"}], \"d\": \"z\"}") == "a[1].c" &&
            place("{\"m\": \"\xff\xfe\"}") == "m" && place("{\"m\": \"\xc0\x80\"}") == "m" &&
            place("{\"m\": [\"\xed\xa0\x80\"]}") == "m[0]" && place("{\"x\\u0000\": 1}") == "(a member name)" &&
            place("{\"t\": \"tab\\tline\\nesc\\u001b[31m \xc3\xa9 \xf0\x9f\x98\x80\"}").empty() &&
            place("\"\\u0000\"") == "(the document)" && place("{\"m\": \"\xf4\x90\x80\x80\"}") == "m" &&
            place("{\"m\": \"a\xe2\x82\"}") == "m" && place("{\"\": \"\\u0000\"}") == "\"\"" &&
            place("{\"a\": 1, \"\": {\"b\": \"\\u0000\"}}") == "\"\".b",
            "the first string that is no text is named by its place, and control characters stay text");
        // The escapes of surrogates: a pair, a lone one as U+FFFD, and the escape after a lone one read on its own.
        json pair;
        check(place("{\"s\": \"\\ud83d\\ude00 \\ud800 \\udc00\"}").empty() &&
            place("{\"s\": \"\\ud800\\u0000\"}") == "s" &&
            json::parse("\"\\ud800\\u0041\\ud83d\\ude00\"", pair) &&
            pair.as_string() == "\xef\xbf\xbd" "A\xf0\x9f\x98\x80",
            "a pair of surrogates reads as its character, a lone one as U+FFFD, the escape after it on its own");
        const std::string far =
            place("{\"" + std::string(150, 'n') + "\": {\"" + std::string(150, 'm') + "\": \"\xff\"}}");
        check(far.size() <= 200 && far.compare(0, 150, std::string(150, 'n')) == 0 &&
            far.compare(far.size() - 3, 3, "...") == 0, "and a long place keeps its first 200 bytes: " + far);
        const std::string logged = albireo::log_text(std::string("a\nb\rc\x1b[31md\0e\xff\tf ", 17) +
            "\xe2\x80\xae \xc2\x85 \xe2\x80\xa8 \xc3\xa9");
        check(logged == "a\\nb\\rc\\x1b[31md\\x00e\\xff\tf \\u202e \\u0085 \\u2028 \xc3\xa9",
            "the log writes a message as one line, its controls, bytes outside UTF-8 and marks escaped: " + logged);
        albireo::log_file::instance().write(albireo::log_level::error, "two\nlines\x1b]0;title\x07");
        const std::deque<std::string> lines = albireo::log_file::instance().recent();
        check(!lines.empty() && lines.back().find("two\\nlines\\x1b]0;title\\x07") != std::string::npos &&
            lines.back().find('\n') == std::string::npos, "and keeps the line so");
    }
    const std::string inbox = albireo::join_path(albireo::data_dir(), "import");
    albireo::make_dirs(inbox);

    // The files the local server gives, with ranges, and a file it gives whole whatever the range asked.
    const std::string served = blob(300000, 'a');
    const std::string other = blob(200000, 'k');
    const std::string newer_tiny = blob(300000, 'b');
    httplib::Server server;
    server.Get("/model.bin", [&](const httplib::Request&, httplib::Response& res) {
        res.set_content(served, "application/octet-stream");
    });
    server.Get("/whole.bin", [&](const httplib::Request&, httplib::Response& res) {
        res.set_chunked_content_provider("application/octet-stream", [&](size_t offset, httplib::DataSink& sink) {
            if (offset >= served.size())
            {
                sink.done();
                return true;
            }
            return sink.write(served.data() + offset, std::min<size_t>(65536, served.size() - offset));
        });
    });
    /*
        The contents of the files the local server gives, the signed catalog of the repository, the signed
        feed of the tests, and the faults a route answers with, as a proxy, a filter of the network or a
        damaged server would.
    */
    const std::string linked = blob(250000, 'l');
    const std::string short_copy = blob(1000, 'w');
    const std::string first_part = blob(120000, 'f'), second_part = blob(80000, 'g');
    const std::string stale_copy = blob(150000, 's'), fresh = blob(150000, 'r');
    const std::string repository_catalog = repository_file("catalog.json");
    const std::string repository_signature = repository_file("catalog.json.sig");
    const std::string signed_feed = data_file("feed.json");
    const std::string signed_feed_signature = data_file("feed.json.sig");
    // A signature of the form of the others that signs nothing of the tests.
    const std::string other_signature = "MEQCIAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8gAiABAgMEBQYHCAkKCwwNDg8QERIT"
        "FBUWFxgZGhscHR4fIA==";
    enum fault { no_fault, html_200, html_403, html_404, proxy_407, stall, trickle };
    // The answer of a fault; false without one.
    auto fault_answer = [](int f, httplib::Response& res) {
        const std::string blocked = "<html><body><h1>Access denied</h1><p>The filter of this network blocks the "
            "site.</p></body></html>";
        switch (f)
        {
        case html_200:
            res.set_content(blocked, "text/html; charset=utf-8");
            return true;
        case html_403:
            res.status = 403;
            res.set_content(blocked, "text/html");
            return true;
        case html_404:
            res.status = 404;
            res.set_content("<html><body><h1>Page not found</h1></body></html>", "text/html; charset=utf-8");
            return true;
        case proxy_407:
            res.status = 407;
            res.set_header("Proxy-Authenticate", "Basic realm=\"filter\"");
            res.set_content(blocked, "text/html");
            return true;
        case stall:
            std::this_thread::sleep_for(std::chrono::seconds(3));
            res.set_content("{}", "application/json");
            return true;
        case trickle:
            // A byte every 0.3 s, below the bound of each wait and beyond the bound of the whole request.
            res.set_chunked_content_provider("application/json", [](size_t offset, httplib::DataSink& sink) {
                if (offset >= 20)
                {
                    sink.done();
                    return true;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
                return sink.write(" ", 1);
            });
            return true;
        default:
            return false;
        }
    };
    server.Get("/alive", [](const httplib::Request&, httplib::Response& res) {
        res.set_content("alive", "text/plain");
    });
    /*
        A set of files the local server gives under a folder, with their ranges: those of files, the names that
        begin with "slow" a kilobyte every 20 ms, those of statuses answered with their status and a line of
        text, as the hub of the models answers for a file it no longer publishes, the others with 404.  The
        refusals carry the error headers of the hub while hub is set.  fault makes every name answer as a
        proxy or a filter of the network would, asked counts the requests of each name, and encoding keeps
        the Accept-Encoding of the last request.
    */
    struct served_folder
    {
        std::mutex m;
        std::map<std::string, std::string> files;
        std::map<std::string, int> statuses;
        std::map<std::string, int> asked;
        std::string encoding;
        std::atomic<int> fault{no_fault};
        std::atomic<int> requests{0};
        std::atomic<bool> hub{true};

        void serve(const std::string& name, const std::string& content)
        {
            std::lock_guard<std::mutex> lock(m);
            files[name] = content;
            statuses.erase(name);
        }
        void refuse(const std::string& name, int status)
        {
            std::lock_guard<std::mutex> lock(m);
            statuses[name] = status;
        }
        void remove(const std::string& name)
        {
            std::lock_guard<std::mutex> lock(m);
            files.erase(name);
            statuses.erase(name);
        }
        int count(const std::string& name)
        {
            std::lock_guard<std::mutex> lock(m);
            const auto it = asked.find(name);
            return it == asked.end() ? 0 : it->second;
        }
        std::string last_encoding()
        {
            std::lock_guard<std::mutex> lock(m);
            return encoding;
        }
    };
    auto serve_folder = [&](const std::string& pattern, served_folder& folder) {
        server.Get(pattern, [&folder, fault_answer](const httplib::Request& req, httplib::Response& res) {
            ++folder.requests;
            const std::string name = req.matches[1].str();
            auto content = std::make_shared<std::string>();
            bool found = false;
            int status = 0;
            {
                std::lock_guard<std::mutex> lock(folder.m);
                ++folder.asked[name];
                folder.encoding = req.get_header_value("Accept-Encoding");
                const auto refused = folder.statuses.find(name);
                if (refused != folder.statuses.end()) status = refused->second;
                const auto it = folder.files.find(name);
                found = it != folder.files.end();
                if (found) *content = it->second;
            }
            if (fault_answer(folder.fault, res)) return;
            if (status != 0 || !found)
            {
                res.status = status != 0 ? status : 404;
                const char* const text = status == 401 ? "Invalid username or password." : "Entry not found";
                if (folder.hub)
                {
                    res.set_header("X-Error-Message", text);
                    if (res.status == 404) res.set_header("X-Error-Code", "EntryNotFound");
                }
                res.set_content(text, "text/plain");
                return;
            }
            if (name.compare(0, 4, "slow") != 0)
            {
                res.set_content(*content, "application/octet-stream");
                return;
            }
            res.set_content_provider(content->size(), "application/octet-stream",
                [content](size_t offset, size_t length, httplib::DataSink& sink) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                    return sink.write(content->data() + offset, std::min<size_t>(length, 1024));
                });
        });
    };
    // The official addresses of the catalogs of the tests, under /official/.
    served_folder official_files;
    serve_folder(R"(/official/(.*))", official_files);
    // The folder of the versions, which the website serves to the programs, under /dist/.
    served_folder dist_files;
    serve_folder(R"(/dist/(.*))", dist_files);
    /*
        An official address that sends to a server of contents, another server, on the port after the two
        the failures of the network take: it answers as the hub does for a file it lacks, which tells nothing
        of the address asked.  An address that sends to another address of its own server, as the hub does
        for a repository that took another name.
    */
    const int contents_port = port + 3;
    server.Get("/moved/denied.bin", [&](const httplib::Request&, httplib::Response& res) {
        res.set_redirect("http://127.0.0.1:" + std::to_string(contents_port) + "/contents/denied.bin");
    });
    std::atomic<int> contents_requests{0};
    httplib::Server contents_server;
    contents_server.Get("/contents/denied.bin", [&](const httplib::Request&, httplib::Response& res) {
        ++contents_requests;
        res.status = 404;
        res.set_header("X-Error-Code", "EntryNotFound");
        res.set_header("X-Error-Message", "Entry not found");
        res.set_content("Entry not found", "text/plain");
    });
    server.Get(R"(/renamed/(.*))", [&](const httplib::Request& req, httplib::Response& res) {
        res.set_redirect("/official/" + req.matches[1].str(), 307);
    });
    /*
        The pages of the web access: a page, a text of 3 MB, an image, a small PDF file, two PDF
        files of 21 MB (one announced by its length, one sent in chunks), a page that answers
        404, redirections to a private address, to a relative address and to themselves, and a
        page that sends back the headers it received.  The search answers as the interface of
        Wikipedia, and keeps what it received, which the checks read under seen_m.
    */
    const std::string page = "<html><body><p>Albireo &amp; the web</p></body></html>";
    const std::string large_text = blob(3u << 20, 't');
    const size_t large_pdf = size_t(21) << 20;
    server.Get("/web/page.html", [&](const httplib::Request&, httplib::Response& res) {
        res.set_content(page, "text/html; charset=UTF-8");
    });
    server.Get("/web/large.txt", [&](const httplib::Request&, httplib::Response& res) {
        res.set_content(large_text, "text/plain");
    });
    server.Get("/web/image.png", [&](const httplib::Request&, httplib::Response& res) {
        res.set_content(std::string("\x89PNG\r\n\x1a\n", 8), "image/png");
    });
    server.Get("/web/small.pdf", [&](const httplib::Request&, httplib::Response& res) {
        res.set_content("%PDF-1.4\n%%EOF\n", "application/pdf");
    });
    server.Get("/web/large.pdf", [&](const httplib::Request&, httplib::Response& res) {
        res.set_content_provider(large_pdf, "application/pdf", [](size_t, size_t length, httplib::DataSink& sink) {
            const std::string chunk(65536, '%');
            return sink.write(chunk.data(), std::min(length, chunk.size()));
        });
    });
    server.Get("/web/stream.pdf", [&](const httplib::Request&, httplib::Response& res) {
        res.set_chunked_content_provider("application/pdf", [&](size_t offset, httplib::DataSink& sink) {
            if (offset >= large_pdf)
            {
                sink.done();
                return true;
            }
            const std::string chunk(65536, '%');
            return sink.write(chunk.data(), chunk.size());
        });
    });
    server.Get("/web/missing", [&](const httplib::Request&, httplib::Response& res) {
        res.status = 404;
        res.set_content("<p>no such page</p>", "text/html");
    });
    server.Get("/web/to-private", [&](const httplib::Request&, httplib::Response& res) {
        res.set_redirect("http://192.168.1.10/admin");
    });
    server.Get("/web/relative", [&](const httplib::Request&, httplib::Response& res) {
        res.set_redirect("./sub/../page.html?from=relative");
    });
    server.Get("/web/loop", [&](const httplib::Request&, httplib::Response& res) {
        res.set_redirect("/web/loop");
    });
    server.Get("/web/headers", [&](const httplib::Request& req, httplib::Response& res) {
        res.set_content(req.get_header_value("User-Agent") + "\n" + req.get_header_value("Accept-Language") + "\n"
            + req.get_header_value("Cookie"), "text/plain; charset=\"utf-8\"");
    });
    std::mutex seen_m;
    std::string seen_agent, seen_query, seen_count;
    server.Get("/w/rest.php/v1/search/page", [&](const httplib::Request& req, httplib::Response& res) {
        {
            std::lock_guard<std::mutex> lock(seen_m);
            seen_agent = req.get_header_value("User-Agent");
            seen_query = req.get_param_value("q");
            seen_count = req.get_param_value("limit");
        }
        if (req.get_param_value("q") == "too many")
        {
            res.status = 429;
            res.set_header("Retry-After", "30");
            res.set_content("You are making too many requests to the API.", "text/plain");
            return;
        }
        res.set_content("{\"pages\": [{\"id\": 736, \"key\": \"Albert_Einstein\", \"title\": \"Albert Einstein\", "
            "\"excerpt\": \"<span class=\\\"searchmatch\\\">Albert</span> Einstein was a &quot;physicist&quot;\", "
            "\"matched_title\": null, \"description\": \"German-born physicist\"}, {\"id\": 9411, \"key\": "
            "\"Einstein_(crater)\", \"title\": \"Einstein (crater)\", \"excerpt\": \"\", \"description\": "
            "\"Lunar crater\"}]}", "application/json");
    });
    if (!server.bind_to_port("127.0.0.1", port))
    {
        std::printf("the port %d cannot be opened\n", port);
        return 2;
    }
    std::thread listener([&]() { server.listen_after_bind(); });
    const bool contents_listening = contents_server.bind_to_port("127.0.0.1", contents_port);
    std::thread contents_listener([&]() { if (contents_listening) contents_server.listen_after_bind(); });
    check(contents_listening, "the server of the contents listens on the port " + std::to_string(contents_port));
    const std::string base_url = "http://127.0.0.1:" + std::to_string(port);
    const std::string page_text = "a web page comes in place of the answer, as a proxy or a filter of the network "
        "sends one";
    /*
        The folder of the versions is the one of the website; the tests read theirs on the local server, where
        the official addresses of their catalogs lie as well.
    */
    check(albireo::distribution_address("feed.json") == std::string(ALBIREO_DISTRIBUTION_URL) + "/feed.json"
        && std::string(ALBIREO_DISTRIBUTION_URL).compare(0, 8, "https://") == 0,
        "the folder of the versions is an address of the website, over https");
    const std::string dist = base_url + "/dist";
    albireo::distribution_for_tests(dist);
    check(albireo::distribution_address("catalog.json.sig") == dist + "/catalog.json.sig",
        "the tests read the folder of the versions on the local server");
    const std::string official = base_url + "/official/";
    official_files.serve("model.bin", served);
    official_files.serve("other.bin", other);
    official_files.serve("model-2.bin", newer_tiny);

    // An entry of the catalog for a later version of Albireo is left out, and stays in the database.
    {
        albireo::store db(albireo::join_path(work, "since.db"));
        json catalog = json::object();
        catalog["updated"] = "2026-10-30T00:00:00Z";
        json list = json::array();
        list.push_back(catalog_entry("tiny", served, base_url + "/official/model.bin"));
        json current = catalog_entry("current", other, base_url + "/official/other.bin");
        current["since"] = ALBIREO_VERSION;
        list.push_back(current);
        json later = catalog_entry("later", other, base_url + "/official/other.bin");
        later["since"] = "999.0.0";
        list.push_back(later);
        catalog["models"] = list;
        db.set_value("catalog", catalog.dump());
        albireo::model_manager m(db, albireo::join_path(work, "models-since"));
        json entry;
        check(m.catalog()["models"].size() == 2 && m.catalog_status()["models"].as_int() == 2,
            "the catalog serves the models of this version");
        check(m.catalog_entry("tiny", entry) && m.catalog_entry("current", entry) && !m.catalog_entry("later", entry),
            "a model of a later version has no entry");
        albireo::user_error error;
        check(!m.start_download("later", error) && error.code == "not_in_catalog",
            "a model of a later version is not downloaded (" + error.code + ")");
        check(json::parse_or_null(db.value("catalog"))["models"].size() == 3,
            "the database keeps the catalog as it was signed");
    }

    {
        albireo::store db(albireo::join_path(work, "albireo.db"));
        json catalog = json::object();
        catalog["updated"] = "2026-10-30T00:00:00Z";
        json list = json::array();
        list.push_back(catalog_entry("tiny", served, base_url + "/official/model.bin"));
        list.push_back(catalog_entry("small", other, base_url + "/official/other.bin"));
        catalog["models"] = list;
        db.set_value("catalog", catalog.dump());
        albireo::model_manager m(db, models_dir);
        const std::string dir = m.models_dir();
        const std::string partial = albireo::join_path(dir, "tiny.gguf.partial");
        const std::string target = albireo::join_path(dir, "tiny.gguf");
        albireo::user_error error;

#if !defined(_WIN32)
        // The partial file a link to a file outside: refused, the file outside unchanged.
        const std::string victim = albireo::join_path(outside, "victim.txt");
        write_text(victim, "kept");
        make_symlink(victim, partial);
        check(m.start_download("tiny", error), "a download starts");
        json d = wait_download(m, "tiny");
        check(d["state"].as_string() == "error" && d["code"].as_string() == "download_file",
            "a partial file that is a link is refused (" + d["state"].as_string() + ")");
        check(read_text(victim) == "kept", "the file the link leads to is unchanged");
        albireo::remove_file(partial);

        // The partial file a second name of a file outside: refused, the file unchanged.
        make_hard_link(victim, partial);
        check(m.start_download("tiny", error), "a download starts again");
        d = wait_download(m, "tiny");
        check(d["state"].as_string() == "error" && d["code"].as_string() == "download_file",
            "a partial file with a second name is refused");
        check(read_text(victim) == "kept", "the file of the second name is unchanged");
        albireo::remove_file(partial);

        // The final name a link: the download replaces the link, never writes through it.
        make_symlink(victim, target);
        check(m.start_download("tiny", error), "a download starts over a final name that is a link");
        d = wait_download(m, "tiny");
        albireo::installed_model im;
        check(d["state"].as_string() == "done" && !albireo::is_link(target) && read_text(target) == served,
            "the model replaces the link at its final name (" + d["state"].as_string() + ")");
        check(read_text(victim) == "kept", "the file the final link led to is unchanged");
        check(installed(db, "tiny", im) && im.file == target, "the model is recorded at its name");
        check(!albireo::file_exists(partial), "no partial file is left");

        // The models folder replaced by a link: the download writes nothing where it leads.
        const std::string moved = dir + ".moved";
        const std::string elsewhere = albireo::join_path(outside, "elsewhere");
        albireo::make_dirs(elsewhere);
        albireo::rename_file(dir, moved);
        make_symlink(elsewhere, dir);
        check(m.start_download("small", error), "a download starts into a folder replaced by a link");
        d = wait_download(m, "small");
        check(d["state"].as_string() == "error", "the download into a folder replaced by a link fails");
        check(albireo::list_dir(elsewhere).empty(), "nothing is written where the link leads");
        albireo::remove_file(dir);
        albireo::rename_file(moved, dir);
#else
        check(m.start_download("tiny", error), "a download starts");
        json d = wait_download(m, "tiny");
        check(d["state"].as_string() == "done", "the download completes");
        std::printf("skip the links, which this system lets only some accounts make\n");
#endif

        // A cancelled download leaves no partial file and comes back whole afterwards.
        albireo::installed_model small;
        check(m.start_download("small", error), "a download of small starts");
        m.cancel_download("small");
        d = wait_download(m, "small");
        check(d["state"].as_string() == "cancelled" || d["state"].as_string() == "done",
            "the cancelled download ends (" + d["state"].as_string() + ")");
        if (d["state"].as_string() == "cancelled")
            check(!albireo::file_exists(albireo::join_path(dir, "small.gguf.partial")), "its partial file is removed");
        check(m.start_download("small", error), "the download starts again");
        d = wait_download(m, "small");
        check(d["state"].as_string() == "done" && installed(db, "small", small), "the new download installs it");

        // An unknown file named after an installed model: installed under a name of its own, the model unchanged.
        const albireo_test::tiny_gguf tiny_model = albireo_test::tiny_gguf_writer().build();
        const std::string unknown = albireo::join_path(inbox, "tiny.gguf");
        tiny_model.save(unknown, tiny_model.bytes);
        const json u = m.import_path(unknown, inbox, false);
        albireo::installed_model kept;
        check(u["imported"].size() == 1 && u["imported"][0].as_string() == "tiny-import",
            "an unknown file named after an installed model takes the suffix -import (" + u.dump() + ")");
        check(read_text(target) == served && installed(db, "tiny", kept) && kept.sha256 == albireo::sha256_hex(served)
            && kept.source == "catalog", "the installed model keeps its file and its record");
        // Another unknown file of that name takes the next free name.
        std::vector<unsigned char> changed = tiny_model.bytes;
        changed.back() = static_cast<unsigned char>(changed.back() ^ 0x5a);
        tiny_model.save(unknown, changed);
        const json u2 = m.import_path(unknown, inbox, false);
        check(u2["imported"].size() == 1 && u2["imported"][0].as_string() == "tiny-import-2",
            "a second unknown file of that name takes the next free name (" + u2.dump() + ")");
        albireo::remove_file(unknown);
        /*
            A hybrid decoder described from its header: its context is the window of its
            attentions, and its template, which writes the answers in channels with a reasoning
            effort, gives it the reasoning on request and the tools.
        */
        const albireo_test::tiny_gguf hybrid_model = albireo_test::tiny_gguf_writer().build_hybrid();
        const std::string hybrid_path = albireo::join_path(work, "hybrid-described.gguf");
        hybrid_model.save(hybrid_path, hybrid_model.bytes);
        const json h = albireo::describe_gguf(hybrid_path);
        check(h["arch"].as_string() == "olala" && h["context"].as_int() == 2048 && h["experts"].as_int() == 8
            && h["reasoning"].as_bool(false) && !h["reasoning_always"].as_bool(true) && h["tools"].as_bool(false)
            && h["quantization"].as_string() == "F32", "a hybrid decoder described from its header (" + h.dump() + ")");
        // Its active parameters: every tensor but the experts, and the share of the experts a token takes.
        {
            dlib::gguf_reader g(hybrid_path);
            const int64_t count = g.get_int("olala.expert_count", 0), used = g.get_int("olala.expert_used_count", 0);
            uint64_t shared = 0, experts = 0;
            for (const auto& t : g.tensors())
                (t.name.find("_exps.") != std::string::npos ? experts : shared) += t.n_elements();
            const uint64_t expected = shared + static_cast<uint64_t>(static_cast<double>(experts) * used / count);
            check(experts > 0 && used < count && h["active_parameters"].as_int(0) == static_cast<long long>(expected)
                && albireo::gguf_active_parameters(hybrid_path) == expected
                && expected < static_cast<uint64_t>(h["parameters"].as_int(0)),
                "the active parameters of a mixture of experts count the share of the experts of a token (" +
                std::to_string(expected) + " of " + std::to_string(h["parameters"].as_int(0)) + ")");
        }
        albireo::remove_file(hybrid_path);
        /*
            A model in three parts, as llama.cpp splits Qwen4: its parts joined in one file count the
            tensors of every part, apart from the table of the per-layer embeddings in its active
            parameters; a first part alone and a later part are refused, with what to do.
        */
        {
            albireo_test::tiny_gguf_writer writer;
            const albireo_test::tiny_gguf whole = writer.build_qwen4();
            const std::vector<albireo_test::tiny_gguf> parts = writer.build_qwen4_parts();
            std::vector<unsigned char> joined;
            for (const auto& part : parts) joined.insert(joined.end(), part.bytes.begin(), part.bytes.end());
            const std::string whole_path = albireo::join_path(work, "qwen4-whole.gguf");
            const std::string joined_path = albireo::join_path(work, "qwen4-joined.gguf");
            const std::string first_path = albireo::join_path(work, "qwen4-00001-of-00003.gguf");
            const std::string second_path = albireo::join_path(work, "qwen4-00002-of-00003.gguf");
            whole.save(whole_path, whole.bytes);
            whole.save(joined_path, joined);
            whole.save(first_path, parts[0].bytes);
            whole.save(second_path, parts[1].bytes);
            const json w = albireo::describe_gguf(whole_path);
            const json j = albireo::describe_gguf(joined_path);
            uint64_t shared = 0, experts = 0, table = 0;
            {
                dlib::gguf_reader g(whole_path);
                for (const auto& t : g.tensors())
                    (t.name.compare(0, 21, "per_layer_token_embd.") == 0 ? table
                        : t.name.find("_exps.") != std::string::npos ? experts : shared) += t.n_elements();
            }
            const uint64_t active = shared + experts * 2 / 8;
            check(j["arch"].as_string() == "qwen4exp" && !j.contains("error")
                && j["parameters"].as_int(0) == static_cast<long long>(shared + experts + table)
                && j["parameters"].as_int(0) == w["parameters"].as_int(-1)
                && j["active_parameters"].as_int(0) == static_cast<long long>(active)
                && albireo::gguf_active_parameters(joined_path) == active,
                "a model in parts joined in one file counts the tensors of every part (" + j.dump() + ")");
            const json f = albireo::describe_gguf(first_path);
            const json s2 = albireo::describe_gguf(second_path);
            check(f["error"].as_string().find("first of the 3 parts") != std::string::npos
                && s2["error"].as_string().find("part 2 of the 3 parts") != std::string::npos,
                "a part of a model alone is refused (" + f["error"].as_string() + "; " + s2["error"].as_string() + ")");
            for (const std::string& path : { whole_path, joined_path, first_path, second_path })
                albireo::remove_file(path);
        }
        m.stop();
    }

    {
        /*
            A newer version of the installed model tiny: its file takes its name through the
            function of on_replace(), which keeps the files from the engine.  A replacement it
            refuses leaves the model as it was; the next download completes from the files
            received, without a new transfer.
        */
        albireo::store db(albireo::join_path(work, "albireo.db"));
        json catalog = json::object();
        catalog["updated"] = "2026-10-31T00:00:00Z";
        json list = json::array();
        list.push_back(catalog_entry("tiny", newer_tiny, base_url + "/official/model-2.bin"));
        list.push_back(catalog_entry("small", other, base_url + "/official/other.bin"));
        catalog["models"] = list;
        db.set_value("catalog", catalog.dump());
        albireo::model_manager m(db, models_dir);
        const std::string target = albireo::join_path(m.models_dir(), "tiny.gguf");
        std::atomic<bool> allow{false};
        std::atomic<int> asked{0};
        m.on_replace([&](const std::string& id, const std::function<bool()>& place) {
            if (id == "tiny") ++asked;
            return allow && place();
        });
        albireo::user_error error;
        check(m.start_download("tiny", error), "the download of a newer version of an installed model starts");
        json d = wait_download(m, "tiny");
        check(d["state"].as_string() == "error" && d["code"].as_string() == "download_install" && asked == 1,
            "a replacement refused ends the download in error (" + d.dump() + ")");
        albireo::installed_model im;
        check(read_text(target) == served && installed(db, "tiny", im) && im.sha256 == albireo::sha256_hex(served),
            "the model keeps its file and its record when its replacement is refused");
        allow = true;
        check(m.start_download("tiny", error), "the download starts again");
        d = wait_download(m, "tiny");
        check(d["state"].as_string() == "done" && asked == 2, "the next replacement completes it (" + d.dump() + ")");
        check(read_text(target) == newer_tiny && installed(db, "tiny", im)
            && im.sha256 == albireo::sha256_hex(newer_tiny), "the newer version takes the name and the record of tiny");
        check(!albireo::file_exists(target + ".partial"), "no partial file is left");
        m.stop();
    }

    {
        // The models that come with Albireo, and the imports of the same content.
        albireo::store db(albireo::join_path(work, "albireo-2.db"));
        const std::string builtin = albireo::join_path(work, "builtin");
        albireo::make_dirs(builtin);
        const std::string own = blob(150000, 'q');
        write_text(albireo::join_path(builtin, "base.gguf"), own);
        json entry = json::object();
        entry["id"] = "base-albireo";
        entry["name"] = "Base";
        entry["file"] = "base.gguf";
        entry["sha256"] = albireo::sha256_hex(own);
        // The file of the catalog the build made it from.
        const std::string source = blob(140000, 'o');
        entry["source_sha256"] = albireo::sha256_hex(source);
        json listed = json::array();
        listed.push_back(entry);
        json manifest = json::object();
        manifest["models"] = listed;
        write_text(albireo::join_path(builtin, albireo::builtin_manifest_name), manifest.dump());
        // The catalog in use knows another content under the identifier of the model that comes with Albireo.
        const std::string newer = blob(160000, 'z');
        json catalog = json::object();
        catalog["updated"] = "2026-10-30T00:00:00Z";
        json list = json::array();
        list.push_back(catalog_entry("base-albireo", newer, base_url + "/none.bin"));
        list.push_back(catalog_entry("base", source, base_url + "/source.bin"));
        catalog["models"] = list;
        db.set_value("catalog", catalog.dump());
        const std::string models2 = albireo::join_path(work, "models-2");
        albireo::model_manager m(db, models2);
        std::vector<albireo::installed_model> removed;
        m.register_builtin(builtin, removed);

        // The entry of the file the model of Albireo was made from: the model of Albireo stands for it.
        const json view = m.overview("en");
        bool listed_source = false, listed_builtin = false;
        for (const auto& x : view["models"].elements())
        {
            listed_source = listed_source || x["id"].as_string() == "base";
            listed_builtin = listed_builtin || x["id"].as_string() == "base-albireo";
        }
        check(!listed_source && listed_builtin, "the catalog entry a model of Albireo stands for is not listed");
        albireo::user_error carried;
        check(!m.start_download("base", carried) && carried.code == "builtin_installed",
            "the download of the file a model of Albireo carries is refused");

        // The same content in the import folder: not copied, not recorded again, removed from the folder.
        const std::string copy = albireo::join_path(inbox, "base-albireo.gguf");
        write_text(copy, own);
        const json r = m.import_path(copy, inbox, true);
        albireo::installed_model im;
        check(r["imported"].size() == 0 && r["already"].size() == 1 && r["already"][0].as_string() == "base-albireo",
            "a copy of a model that comes with Albireo is installed already");
        check(albireo::list_dir(m.models_dir()).empty(), "no second copy enters the models folder");
        check(installed(db, "base-albireo", im) && im.source == "builtin", "the model stays the one of Albireo");
        check(!albireo::file_exists(copy), "the copy leaves the import folder");

        // Another content under its identifier: installed under its own name, never over it.
        const std::string variant = albireo::join_path(inbox, "variant.gguf");
        write_text(variant, newer);
        const json v = m.import_path(variant, inbox, false);
        albireo::installed_model renamed;
        check(v["imported"].size() == 1 && v["imported"][0].as_string() == "base-albireo-import",
            "a file with the identifier of a model of Albireo takes the suffix -import");
        check(installed(db, "base-albireo", im) && im.source == "builtin", "the model of Albireo keeps its entry");
        check(installed(db, "base-albireo-import", renamed) && renamed.source == "catalog",
            "the other file has an entry of its own");
        check(albireo::file_exists(variant), "a file imported without move stays in place");

        // A download of its identifier is refused.
        albireo::user_error error;
        check(!m.start_download("base-albireo", error) && error.code == "builtin_installed",
            "a download of a model that comes with Albireo is refused");

        // The import folder reads through no link and a single name.
#if !defined(_WIN32)
        const std::string secret = albireo::join_path(outside, "secret.gguf");
        write_text(secret, blob(1000, 's'));
        const std::string linked = albireo::join_path(inbox, "linked.gguf");
        make_symlink(secret, linked);
        const json l = m.import_path(linked, inbox, true);
        check(l["imported"].size() == 0 && l["errors"].size() == 1, "a link in the import folder is refused");
        const std::string hard = albireo::join_path(inbox, "hard.gguf");
        make_hard_link(secret, hard);
        const json h = m.import_path(hard, inbox, true);
        check(h["imported"].size() == 0 && h["errors"].size() == 1, "a second name in the import folder is refused");
        check(albireo::file_exists(secret), "the file they lead to stays");
        albireo::remove_file(linked);
        albireo::remove_file(hard);
        // A folder of the import folder replaced by a link: nothing read through it.
        const std::string sub = albireo::join_path(inbox, "models");
        make_symlink(outside, sub);
        const json s = m.import_path(inbox, inbox, false);
        check(s["imported"].size() == 0, "the models subfolder that is a link is not read");
        albireo::remove_file(sub);
        std::string why;
        albireo::link_free_file f;
        check(!f.open(albireo::join_path(albireo::join_path(work, "via"), "secret.gguf"), work, why)
            && (why == "missing" || why == "link"), "a missing entry is reported");
        make_symlink(outside, albireo::join_path(work, "via"));
        check(!f.open(albireo::join_path(albireo::join_path(work, "via"), "secret.gguf"), work, why) && why == "link",
            "a folder that is a link stops a link-free opening");
#endif

        // An offline bundle: only the files of its catalog, with their sizes and hashes.
        const std::string bundle = albireo::join_path(work, "bundle");
        albireo::make_dirs(albireo::join_path(bundle, "models"));
        const std::string listed_content = blob(120000, 'm');
        json bundle_catalog = json::object();
        json models = json::array();
        models.push_back(catalog_entry("bundled", listed_content, "https://example.org/files/bundled-q4.gguf"));
        models.push_back(catalog_entry("damaged", blob(50000, 'd'), "https://example.org/files/damaged.gguf"));
        bundle_catalog["models"] = models;
        write_text(albireo::join_path(albireo::join_path(bundle, "models"), "bundled-q4.gguf"), listed_content);
        write_text(albireo::join_path(albireo::join_path(bundle, "models"), "damaged.gguf"), blob(50000, 'x'));
        write_text(albireo::join_path(albireo::join_path(bundle, "models"), "unlisted.gguf"), blob(1000, 'u'));
        const json b = m.import_bundle(bundle, bundle_catalog);
        check(b["imported"].size() == 1 && b["imported"][0].as_string() == "bundled", "the listed model is imported");
        check(b["errors"].size() == 1, "the file that does not match the catalog is refused");
        bool leftover = false;
        for (const auto& n : albireo::list_dir(m.models_dir()))
            leftover = leftover || n.find(".partial") != std::string::npos;
        check(!leftover, "no temporary file is left in the models folder");
        const json again = m.import_bundle(bundle, bundle_catalog);
        check(again["imported"].size() == 0 && again["already"].size() == 1, "an imported model is not copied twice");
        m.stop();
    }

    {
        // The ranges of the downloads bring the bytes asked for and no more.
        std::string got, error;
        auto keep = [&](const char* data, size_t n) {
            got.append(data, n);
            return true;
        };
        check(albireo::http_get_range(base_url + "/model.bin", 1000, 1999, keep, error)
            && got == served.substr(1000, 1000), "a part of a file arrives as asked (" + error + ")");
        got.clear();
        check(albireo::http_get_range(base_url + "/whole.bin", 0, 999, keep, error) && got == served.substr(0, 1000),
            "a server that ignores the range of a request from 0 gives the bytes asked for alone (" + error + ")");
        got.clear();
        check(!albireo::http_get_range(base_url + "/whole.bin", 1000, 1999, keep, error) && got.empty(),
            "a server that ignores the range of a request from elsewhere is refused");
    }

    {
        // What answered a failed request tells whether its address withdrew the file.
        albireo::http_answer a;
        bool told = !albireo::http_withdrawn(a);
        for (int status : { 401, 403, 404, 410, 451 })
        {
            a = albireo::http_answer();
            a.status = status;
            // The server states 401 and 403 as its own with the error headers of the hub.
            const bool stated = status != 401 && status != 403;
            told = told && albireo::http_withdrawn(a) == stated;
            a.hub_error = true;
            told = told && albireo::http_withdrawn(a);
            a.page = true;
            told = told && !albireo::http_withdrawn(a);
            a.page = false;
            a.redirected = true;
            told = told && !albireo::http_withdrawn(a);
        }
        for (int status : { 200, 206, 302, 400, 407, 429, 500, 502, 503 })
        {
            a = albireo::http_answer();
            a.status = status;
            a.hub_error = true;
            told = told && !albireo::http_withdrawn(a);
        }
        check(told, "an address withdrew its file when it answers 404, 410 or 451, or 401 or 403 with the error "
            "headers of the hub, by itself and with no web page");
        check(albireo::without_queries("https://example.org/search?q=X&key=Y: status 500")
            == "https://example.org/search: status 500", "the queries of the addresses stay out of the messages");
        check(albireo::without_queries("\"https://a.example/x?k=1\" then 'https://b.example/y?k=2'\t"
            "https://c.example/z?k=3\r\nhttps://d.example/w?k=4, https://e.example/v")
            == "\"https://a.example/x\" then 'https://b.example/y'\thttps://c.example/z\r\nhttps://d.example/w, "
            "https://e.example/v",
            "each address of a message loses its query, whatever ends it: a quotation mark, a tab or an end of line");

        /*
            The downloads: each part from its official address, and from nowhere else.  A file of another size
            than the catalog gives and a file whose bytes fail its hash fail the download; an address that no
            longer publishes its file ends it at once, with a code of its own.
        */
        albireo::store db(albireo::join_path(work, "albireo-3.db"));
        json catalog = json::object();
        catalog["updated"] = "2026-11-01T00:00:00Z";
        json list = json::array();
        const std::string absent = blob(5000, 'n');
        list.push_back(catalog_entry("linked", linked, official + "gone.bin?download=1&token=abc"));
        list.push_back(catalog_entry("short", other, official + "short.bin"));
        list.push_back(catalog_entry("absent", absent, official + "absent.bin"));
        list.push_back(parts_entry("mixed", { first_part, second_part }, { official + "first.bin",
            official + "second.bin" }, { std::string(), std::string() }));
        list.push_back(catalog_entry("stale", fresh, official + "stale.bin"));
        list.push_back(catalog_entry("moved", absent, base_url + "/moved/denied.bin"));
        list.push_back(catalog_entry("renamed", absent, base_url + "/renamed/lost.bin"));
        // A model of two parts: the first one arrives in about twenty seconds, the hub lacks the second.
        const std::string slow_part = blob(1u << 20, 'w');
        list.push_back(parts_entry("halved", { slow_part, absent }, { official + "slow-part.bin",
            official + "lost-part.bin" }, { std::string(), std::string() }));
        catalog["models"] = list;
        db.set_value("catalog", catalog.dump());
        official_files.serve("gone.bin", linked);
        official_files.serve("short.bin", short_copy);
        official_files.serve("first.bin", first_part);
        official_files.serve("second.bin", second_part);
        official_files.serve("stale.bin", stale_copy);
        official_files.serve("slow-part.bin", slow_part);
        albireo::model_manager m(db, albireo::join_path(work, "models-3"));
        albireo::user_error started;
        albireo::installed_model im;
        auto complete = [&](const json& d, const std::string& id, const std::string& content) {
            return d["state"].as_string() == "done" && installed(db, id, im) && read_text(im.file) == content
                && im.sha256 == albireo::sha256_hex(content) && d["received"].as_int(-1) == d["total"].as_int(-2);
        };
        auto failed_with = [&](const json& d, const std::string& code, const std::string& text) {
            return d["state"].as_string() == "error" && d["code"].as_string() == code && d["error"].as_string() == text;
        };
        check(m.start_download("linked", started), "the download of a model starts");
        json d = wait_download(m, "linked");
        check(complete(d, "linked", linked) && official_files.count("gone.bin") == 1
            && official_files.last_encoding() == "identity" && logged("models: linked installed") == 1,
            "a model comes from its official address, asked as it is published (" + d.dump() + ")");
        check(m.start_download("short", started), "the download of a model whose file has another size starts");
        d = wait_download(m, "short");
        const std::string other_size = official + "short.bin cannot be downloaded: the file it gives does not have the "
            "size the catalog gives";
        check(failed_with(d, "download_failed", other_size) && d["args"]["e"].as_string() == other_size
            && official_files.count("short.bin") == 3 && !installed(db, "short", im),
            "a file of another size than the catalog gives fails the download after three attempts (" + d.dump()
            + ")");
        check(m.start_download("mixed", started), "the download of a model of two parts starts");
        d = wait_download(m, "mixed");
        check(complete(d, "mixed", first_part + second_part) && official_files.count("first.bin") == 1
            && official_files.count("second.bin") == 1, "each part of a model comes from its own address ("
            + d.dump() + ")");
        check(m.start_download("stale", started), "the download of a model whose file has other bytes starts");
        d = wait_download(m, "stale");
        check(failed_with(d, "download_hash", "the downloaded file does not match the hash of the catalog")
            && official_files.count("stale.bin") == 2
            && logged("models: part 0 of stale is corrupt, fetched again") == 1
            && !albireo::file_exists(albireo::join_path(m.models_dir(), "stale.gguf.partial"))
            && !db.download_state("stale").is_object() && !installed(db, "stale", im),
            "a file whose bytes fail the hash is fetched again once, then refused and removed (" + d.dump() + ")");
        official_files.serve("stale.bin", fresh);
        check(m.start_download("stale", started), "the download of the model starts again");
        d = wait_download(m, "stale");
        check(complete(d, "stale", fresh), "the file of the catalog at its address installs the model (" + d.dump()
            + ")");

        /*
            An address that no longer publishes its file: a second request confirms the first, then the code
            download_unavailable with the model, the address and the status, the progress and the partial file
            dropped.
        */
        const std::string partial = albireo::join_path(m.models_dir(), "absent.gguf.partial");
        for (int status : { 404, 401, 403, 410, 451 })
        {
            if (status != 404) official_files.refuse("absent.bin", status);
            const int before = official_files.count("absent.bin");
            check(m.start_download("absent", started), "the download of a model its address withdrew starts");
            d = wait_download(m, "absent");
            const std::string gone = "the model 'absent' is no longer published at its official address " + official
                + "absent.bin (status " + std::to_string(status) + "): it can be downloaded again once the catalog "
                "names another address";
            check(failed_with(d, "download_unavailable", gone) && d["args"]["m"].as_string() == "absent"
                && d["args"]["url"].as_string() == official + "absent.bin"
                && d["args"]["status"].as_string() == std::to_string(status)
                && official_files.count("absent.bin") == before + 2 && !db.download_state("absent").is_object()
                && !albireo::file_exists(partial) && !installed(db, "absent", im),
                "an address that answers " + std::to_string(status) + " twice for its file ends the download, "
                "nothing kept (" + d.dump() + ")");
        }
        /*
            The database keeps the address that withdrew the file, for the downloads the service starts by itself:
            the entry that names it waits, an entry that names another address does not, and no other model waits.
        */
        json withdrawn_entry, served_entry;
        albireo::user_error told_again;
        check(m.catalog_entry("absent", withdrawn_entry) && m.withdrawn(withdrawn_entry, &told_again)
            && told_again.code == "download_unavailable"
            && told_again.args["url"].as_string() == official + "absent.bin"
            && told_again.args["status"].as_string() == "451" && told_again.args["m"].as_string() == "absent"
            && m.catalog_entry("linked", served_entry) && !m.withdrawn(served_entry),
            "the model whose address withdrew its file is told with its error, and no other");
        check(!m.withdrawn(catalog_entry("absent", absent, official + "elsewhere.bin"))
            && m.withdrawn(catalog_entry("absent", absent, official + "absent.bin?download=1")),
            "an entry that names another address no longer waits, whatever the query of the address");
        {
            // The address is kept seven days: the service then asks for a default model again by itself.
            const std::string kept = db.value("withdrawn:absent");
            json older = json::parse_or_null(kept);
            older["time"] = older["time"].as_int(0) - 7 * 24 * 3600;
            db.set_value("withdrawn:absent", older.dump());
            const bool lapsed = !m.withdrawn(withdrawn_entry);
            older["time"] = older["time"].as_int(0) + 60;
            db.set_value("withdrawn:absent", older.dump());
            check(lapsed && m.withdrawn(withdrawn_entry), "an address withdrawn seven days ago is asked again");
            db.set_value("withdrawn:absent", kept);
        }
        // The statuses 401 and 403 of a server that does not state them as the hub does: a proxy, a filter.
        official_files.hub = false;
        for (int status : { 401, 403 })
        {
            official_files.refuse("absent.bin", status);
            const int before_refusal = official_files.count("absent.bin");
            check(m.start_download("absent", started), "the download of a model behind a refusal starts");
            d = wait_download(m, "absent");
            const std::string refusal = official + "absent.bin cannot be downloaded: the request is answered with "
                "the status " + std::to_string(status);
            check(failed_with(d, "download_failed", refusal)
                && official_files.count("absent.bin") == before_refusal + 3
                && db.download_state("absent").is_object(), "a status " + std::to_string(status) + " without the "
                "error headers of the hub is a failure of the transfer, the progress kept (" + d.dump() + ")");
        }
        official_files.hub = true;
        // An address that sends to another address of its own server, which lacks the file: withdrawn as well.
        {
            const int before_renamed = official_files.count("lost.bin");
            check(m.start_download("renamed", started), "the download of a model whose server renamed it starts");
            d = wait_download(m, "renamed");
            json renamed_entry;
            check(d["state"].as_string() == "error" && d["code"].as_string() == "download_unavailable"
                && d["args"]["url"].as_string() == base_url + "/renamed/lost.bin"
                && d["args"]["status"].as_string() == "404" && official_files.count("lost.bin") == before_renamed + 2
                && m.catalog_entry("renamed", renamed_entry) && m.withdrawn(renamed_entry),
                "a file its own server lacks after a redirection is withdrawn (" + d.dump() + ")");
        }
        // The same status from a web page comes from a filter of the network: three attempts, the progress kept.
        official_files.fault = html_403;
        int before = official_files.count("absent.bin");
        check(m.start_download("absent", started), "the download of a model behind a filter of the network starts");
        d = wait_download(m, "absent");
        official_files.fault = no_fault;
        const std::string filtered = official + "absent.bin cannot be downloaded: the request is answered with the "
            "status 403";
        check(failed_with(d, "download_failed", filtered) && official_files.count("absent.bin") == before + 3
            && db.download_state("absent").is_object(),
            "a web page with the status 403 is a failure of the transfer, the progress kept (" + d.dump() + ")");
        // The other transfers of a download stop once an address withdrew its file, their bytes dropped.
        {
            const auto began = std::chrono::steady_clock::now();
            check(m.start_download("halved", started), "the download of a model the hub holds in part starts");
            d = wait_download(m, "halved");
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
            check(d["state"].as_string() == "error" && d["code"].as_string() == "download_unavailable"
                && d["args"]["url"].as_string() == official + "lost-part.bin" && seconds < 12.0
                && !albireo::file_exists(albireo::join_path(m.models_dir(), "halved.gguf.partial"))
                && !db.download_state("halved").is_object(),
                "a part the hub lacks ends the download without waiting for the part that arrives ("
                + std::to_string(seconds) + " s, " + d.dump() + ")");
        }
        // The refusal of another server, which a redirection led to, is a failure of the transfer as well.
        check(m.start_download("moved", started), "the download of a model whose address redirects starts");
        d = wait_download(m, "moved");
        json moved_entry;
        check(failed_with(d, "download_failed", base_url + "/moved/denied.bin cannot be downloaded: the request is "
            "answered with the status 404") && contents_requests == 3 && db.download_state("moved").is_object()
            && m.catalog_entry("moved", moved_entry) && !m.withdrawn(moved_entry),
            "a status 404 from the server of contents a redirection led to is a failure of the transfer ("
            + d.dump() + ")");
        // The file back at its address: the model comes.
        official_files.serve("absent.bin", absent);
        check(m.start_download("absent", started), "the download of the model starts once its address serves it");
        d = wait_download(m, "absent");
        check(complete(d, "absent", absent) && !m.withdrawn(withdrawn_entry),
            "a model whose address serves it again is installed, and its address forgotten (" + d.dump() + ")");

        // The catalog comes from the folder of the versions alone, which does not hold it yet.
        std::string refreshed;
        const bool refreshed_ok = m.refresh_catalog(refreshed);
        check(!refreshed_ok && refreshed == "the catalog cannot be downloaded from " + dist + "/catalog.json: the "
            "request is answered with the status 404", "a catalog the folder of the versions lacks fails with its "
            "address (" + refreshed + ")");
        m.stop();

        // The waits before the next check after the checks that cannot download from the website.
        {
            int64_t wait = 0;
            std::vector<int64_t> waits;
            for (int i = 0; i < 7; ++i) waits.push_back(wait = albireo::update_retry_after(wait, 6 * 3600));
            check(waits == std::vector<int64_t>{ 900, 1800, 3600, 7200, 14400, 21600, 21600 },
                "the checks that cannot reach the website come again after 15, 30, 60, 120 and 240 minutes, then "
                "at the usual period");
        }

        /*
            The models that suit the hardware (host/model_fit.h): a card that holds the model and
            its work, else the memory of the computer, within half its size, read fast enough
            for ten tokens per second at the throughput measured or at 20 GB/s, the share of the
            active parameters of a mixture of experts read for each token.
        */
        {
            const uint64_t gib = uint64_t(1) << 30;
            auto model = [](uint64_t decoder, uint64_t files, uint64_t parameters, uint64_t active) {
                albireo::fit_model m;
                m.decoder = decoder;
                m.files = files;
                m.parameters = parameters;
                m.active_parameters = active;
                return m;
            };
            auto hardware = [](uint64_t memory, std::vector<uint64_t> cards, double throughput) {
                albireo::fit_hardware h;
                h.memory = memory;
                h.cards = cards;
                h.throughput = throughput;
                return h;
            };
            const albireo::fit_model eight = model(5000000000ull, 5400000000ull, 8000000000ull, 0);
            const albireo::fit_model large = model(14300000000ull, 14300000000ull, 23600000000ull, 0);
            const albireo::fit_model two = model(1100000000ull, 1450000000ull, 1700000000ull, 0);
            const albireo::fit_model four = model(2500000000ull, 2750000000ull, 4000000000ull, 0);
            const albireo::fit_model experts = model(6300000000ull, 6300000000ull, 6780000000ull, 1000000000ull);
            const albireo::fit_model dense_view = model(6300000000ull, 6300000000ull, 6780000000ull, 0);
            const albireo::fit_model twelve = model(12000000000ull, 12000000000ull, 20000000000ull, 0);
            auto code = [](const albireo::fit_model& m, const albireo::fit_hardware& h) {
                const json r = albireo::model_fit(m, h);
                return r["code"].as_string() + (r["suited"].as_bool(false) ? "+" : "-") + ":"
                    + std::to_string(r["memory"].as_int(0));
            };
            const albireo::fit_hardware card12 = hardware(32 * gib, { 12000000000ull }, 0);
            const albireo::fit_hardware laptop = hardware(32 * gib, {}, 0);
            const albireo::fit_hardware small = hardware(16 * gib, {}, 0);
            const albireo::fit_hardware measured = hardware(32 * gib, {}, 30e9);
            const albireo::fit_hardware two_cards = hardware(64 * gib, { 8000000000ull, 24000000000ull }, 0);
            const std::string all = code(eight, card12) + " " + code(large, card12) + " " + code(large, small) + " "
                + code(two, laptop) + " " + code(four, laptop) + " " + code(four, measured) + " "
                + code(experts, laptop) + " " + code(dense_view, laptop) + " " + code(twelve, two_cards);
            const std::string memory32 = std::to_string(32 * gib), memory16 = std::to_string(16 * gib);
            check(all == "card+:12000000000 too_slow-:" + memory32 + " too_large-:" + memory16 + " memory+:" + memory32
                + " too_slow-:" + memory32 + " memory+:" + memory32 + " memory+:" + memory32 + " too_slow-:" + memory32
                + " card+:24000000000",
                "the models suit a card that holds them, else the memory of the computer that holds them and reads "
                "them fast enough, the active parameters of a mixture of experts and the throughput measured counted ("
                + all + ")");
            check(albireo::fit_card_room(4 * gib) == 3 * gib
                && albireo::fit_card_room(16000000000ull) == 14400000000ull
                && albireo::fit_work_memory(2000000000ull) == gib + 100000000ull
                && albireo::fit_token_bytes(experts) == 929203539ull
                && albireo::fit_token_bytes(eight) == 5000000000ull,
                "a card keeps 1 GiB or a tenth of its memory, a model 1 GiB and 5 % of its files for its work, and a "
                "token reads the share of the decoder of the active parameters");
        }

        // The updates: the feed and its signature come from the folder of the versions alone.
        const int official_before_updates = official_files.requests;
        int folder = 0;
        auto checked = [&]() {
            albireo::updater u(albireo::join_path(work, "updates-" + std::to_string(++folder)));
            u.check_async();
            json update;
            for (int i = 0; i < 600; ++i)
            {
                update = u.status();
                const std::string state = update["state"].as_string();
                if (state != "idle" && state != "checking") break;
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            return update;
        };
        auto unpublished = [&](const json& update, const std::string& address) {
            return update["state"].as_string() == "error" && update["code"].as_string() == "update_not_published"
                && update["args"]["file"].as_string() == address
                && update["error"].as_string() == "the website does not serve " + address + " yet";
        };
        json update = checked();
        check(unpublished(update, dist + "/feed.json"), "a feed the folder of the versions lacks fails as not "
            "published yet (" + update.dump() + ")");
        // The website answers a file it lacks with its own page.
        dist_files.fault = html_404;
        update = checked();
        dist_files.fault = no_fault;
        check(unpublished(update, dist + "/feed.json"), "a feed the website answers with its page for a missing "
            "file fails as not published yet (" + update.dump() + ")");
        if (signed_feed.empty() || signed_feed_signature.empty())
        {
            std::printf("skip the signed feed, which the sources of this build do not give\n");
        }
        else
        {
            dist_files.serve("feed.json", signed_feed);
            update = checked();
            check(unpublished(update, dist + "/feed.json.sig"), "a feed whose signature the folder lacks fails as "
                "not published yet (" + update.dump() + ")");
            dist_files.serve("feed.json.sig", other_signature);
            update = checked();
            check(update["state"].as_string() == "error" && update["code"].as_string() == "update_signature"
                && update["args"]["file"].as_string() == dist + "/feed.json", "a feed with another signature is "
                "refused (" + update.dump() + ")");
            dist_files.serve("feed.json.sig", signed_feed_signature);
            const std::string published = json::parse_or_null(signed_feed)["channels"]["stable"]["version"]
                .as_string();
            if (albireo::compare_versions(published, ALBIREO_VERSION) > 0)
            {
                std::printf("skip the feed read up to date: it announces %s, later than these sources\n",
                    published.c_str());
            }
            else
            {
                update = checked();
                check(update["state"].as_string() == "up_to_date" && update["latest"].as_string() == published
                    && !update.contains("error") && dist_files.last_encoding() == "identity",
                    "the signed feed of the tests, served by the folder of the versions, is read ("
                    + update.dump() + ")");
            }
            // A filter of the network that answers a web page in place of the feed.
            dist_files.fault = html_403;
            update = checked();
            dist_files.fault = no_fault;
            const std::string refused = dist + "/feed.json cannot be downloaded: the request is answered with the "
                "status 403";
            check(update["state"].as_string() == "error" && update["code"].as_string() == "update_download"
                && update["args"]["e"].as_string() == refused && update["error"].as_string() == refused,
                "a feed refused by a filter of the network fails with its address and the status (" + update.dump()
                + ")");
            dist_files.remove("feed.json");
            dist_files.remove("feed.json.sig");
        }
        check(official_files.requests == official_before_updates, "the updates send no request to an official "
            "address (" + std::to_string(official_files.requests - official_before_updates) + ")");

        // The installer of an update: a new partial file, named once it has the size and the hash the feed names.
        const std::string updates = albireo::join_path(work, "updates-installer");
        albireo::make_dirs(updates);
        const std::string installer = blob(180000, 'i');
        const std::string name = "albireo-setup-online-9.9.9.exe";
        const std::string file = albireo::join_path(updates, "albireo-setup-9.9.9.exe");
        const std::string address = albireo::distribution_address(name);
        const std::string sha = albireo::sha256_hex(installer);
        std::atomic<bool> cancelled{false};
        uint64_t seen = 0;
        auto progress = [&](uint64_t got) { seen = got; };
        albireo::user_error why;
        auto nothing_left = [&]() { return !albireo::file_exists(file) && !albireo::file_exists(file + ".partial"); };
        bool ok = albireo::download_installer(address, file, installer.size(), sha, "9.9.9", progress, cancelled, why);
        check(!ok && why.code == "update_not_published" && why.args["file"].as_string() == address && nothing_left(),
            "an installer the folder of the versions lacks is not published yet (" + why.text + ")");
        dist_files.serve(name, blob(180000, 'j'));
        ok = albireo::download_installer(address, file, installer.size(), sha, "9.9.9", progress, cancelled, why);
        check(!ok && why.code == "update_installer_mismatch" && why.args["version"].as_string() == "9.9.9"
            && nothing_left(), "an installer of other bytes than the feed names is refused (" + why.text + ")");
        dist_files.serve(name, installer + "x");
        ok = albireo::download_installer(address, file, installer.size(), sha, "9.9.9", progress, cancelled, why);
        check(!ok && why.code == "update_installer_mismatch" && nothing_left(),
            "an installer larger than the feed names is refused (" + why.text + ")");
        dist_files.fault = html_200;
        ok = albireo::download_installer(address, file, installer.size(), sha, "9.9.9", progress, cancelled, why);
        dist_files.fault = no_fault;
        check(!ok && why.code == "update_download" && why.args["e"].as_string() == address + " cannot be downloaded: "
            + page_text && nothing_left(), "a web page in place of the installer fails its download (" + why.text
            + ")");
        dist_files.serve(name, installer);
        write_text(file + ".partial", "left by an earlier attempt");
        ok = albireo::download_installer(address, file, installer.size(), sha, "9.9.9", progress, cancelled, why);
        check(ok && why.code.empty() && read_text(file) == installer && !albireo::file_exists(file + ".partial")
            && seen == installer.size(), "the installer the feed names takes its name, over the partial file of an "
            "earlier attempt (" + why.text + ")");
        albireo::remove_file(file);
        cancelled = true;
        ok = albireo::download_installer(address, file, installer.size(), sha, "9.9.9", progress, cancelled, why);
        check(!ok && nothing_left(), "a download of the installer ended by the service leaves no file");
        dist_files.remove(name);
    }

    {
        /*
            The failures of the folder of the versions and of the official addresses, each with the bounds of
            the waits shortened to 1 s and of a whole request to 2 s: the operation fails with the address and
            the failure, no exception leaves it, and the local server still answers.
        */
        reset_server resetting;
        check(resetting.start(port + 1), "a server that resets its connections listens on the port "
            + std::to_string(port + 1));
        albireo::http_bounds_for_tests(1, 2);
        auto answers = [&]() {
            std::string alive, e;
            return albireo::http_get(base_url + "/alive", alive, e, 64) && alive == "alive";
        };
        albireo::store db(albireo::join_path(work, "albireo-4.db"));
        json catalog = json::object();
        catalog["updated"] = "2026-11-01T00:00:00Z";
        json list = json::array();
        list.push_back(catalog_entry("tiny", served, official + "model.bin"));
        catalog["models"] = list;
        db.set_value("catalog", catalog.dump());
        albireo::model_manager m(db, albireo::join_path(work, "models-4"));
        const std::string from = "the catalog cannot be downloaded from " + dist + "/catalog.json: ";
        struct failure_case
        {
            const char* what;
            int f;
            std::string expected;
        };
        const failure_case cases[] = {
            {"a catalog answered by a web page with 200", html_200, from + page_text},
            {"a catalog answered by a web page with 403", html_403, from + "the request is answered with the status "
                "403"},
            {"a catalog answered by a proxy that asks for its authentication", proxy_407,
                from + "the proxy asks for an authentication (status 407)"},
            {"a catalog from a server that stalls", stall, from + "no data arrives within 1 s"},
            {"a catalog sent byte by byte", trickle, from + "no complete answer arrives within 2 s"}
        };
        for (const auto& c : cases)
        {
            dist_files.fault = c.f;
            std::string error;
            bool ok = true, escaped = false;
            const auto begun = std::chrono::steady_clock::now();
            try
            {
                ok = m.refresh_catalog(error);
            }
            catch (...)
            {
                escaped = true;
            }
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begun).count();
            dist_files.fault = no_fault;
            check(!ok && !escaped && error == c.expected && seconds < 10 && answers(), std::string(c.what)
                + " fails with its message, in " + std::to_string(static_cast<int>(seconds)) + " s (" + error + ")");
        }
        // A folder of the versions whose server resets its connections, or does not listen.
        for (int to : { port + 1, port + 2 })
        {
            const std::string elsewhere = "http://127.0.0.1:" + std::to_string(to) + "/dist";
            albireo::distribution_for_tests(elsewhere);
            const std::string beginning = "the catalog cannot be downloaded from " + elsewhere + "/catalog.json: ";
            std::string error;
            bool ok = true, escaped = false;
            try
            {
                ok = m.refresh_catalog(error);
            }
            catch (...)
            {
                escaped = true;
            }
            check(!ok && !escaped && error.compare(0, beginning.size(), beginning) == 0
                && error.size() > beginning.size() && answers(), std::string(to == port + 1
                ? "a server that resets its connections" : "a server that does not listen")
                + " fails the catalog with its message (" + error + ")");
        }
        albireo::distribution_for_tests(dist);

        // The ranges of the downloads: a web page, a stall and a reset fail before any byte reaches the file.
        std::string written, error;
        auto keep = [&](const char* data, size_t n) {
            written.append(data, n);
            return true;
        };
        bool escaped = false;
        official_files.fault = html_200;
        const bool from_page = albireo::http_get_range(official + "model.bin", 0, 999, keep, error);
        const std::string page_error = error;
        official_files.fault = stall;
        const bool from_stall = albireo::http_get_range(official + "model.bin", 0, 999, keep, error);
        const std::string stall_error = error;
        official_files.fault = no_fault;
        const bool from_reset = albireo::http_get_range("http://127.0.0.1:" + std::to_string(port + 1)
            + "/official/model.bin", 1000, 1999, keep, error);
        // A receiver that throws: the exception becomes the error of the download.
        try
        {
            albireo::http_get_range(official + "model.bin", 0, 999, [](const char*, size_t) -> bool {
                throw std::runtime_error("the disk is full");
            }, error);
        }
        catch (...)
        {
            escaped = true;
        }
        check(!from_page && !from_stall && !from_reset && written.empty() && page_error == page_text
            && stall_error == "no data arrives within 1 s" && !escaped
            && error == "the transfer fails: the disk is full", "a range answered by a web page, a stall or a reset "
            "writes nothing, and an exception of its receiver becomes its error (" + page_error + "; " + stall_error
            + "; " + error + ")");

        // A model whose official address answers a web page, then the file.
        albireo::user_error started;
        official_files.fault = html_200;
        check(m.start_download("tiny", started), "the download of a model whose address answers a web page starts");
        json d = wait_download(m, "tiny");
        official_files.fault = no_fault;
        const std::string partial = albireo::join_path(m.models_dir(), "tiny.gguf.partial");
        const std::string paged = official + "model.bin cannot be downloaded: " + page_text;
        check(d["state"].as_string() == "error" && d["code"].as_string() == "download_failed"
            && d["error"].as_string() == paged && d["args"]["e"].as_string() == paged
            && read_text(partial).find("Access denied") == std::string::npos && answers(),
            "a model whose address answers a web page fails with it, its partial file free of the page ("
            + d.dump() + ")");
        check(m.start_download("tiny", started), "the download of the model starts again");
        d = wait_download(m, "tiny");
        albireo::installed_model im;
        check(d["state"].as_string() == "done" && installed(db, "tiny", im) && read_text(im.file) == served
            && im.sha256 == albireo::sha256_hex(served) && answers(), "the model comes once its address serves the "
            "file (" + d.dump() + ")");
        m.stop();
        albireo::http_bounds_for_tests(0, 0);
        resetting.stop();
    }

    {
        /*
            A model of eight parts, one of them compressed, the address of the last one failing at first: the
            download ends in error with its progress, then resumes with that part alone.  The catalog comes
            from the folder of the versions, its signature checked, and a download cancelled while its file
            arrives ends at once.
        */
        albireo::store db(albireo::join_path(work, "albireo-5.db"));
        json catalog = json::object();
        catalog["updated"] = "2026-11-01T00:00:00Z";
        json list = json::array();
        std::vector<std::string> contents, urls, packed;
        for (int i = 0; i < 8; ++i)
        {
            const std::string name = "part-" + std::to_string(i) + ".bin";
            contents.push_back(blob(20000 + 1000 * i, static_cast<char>('A' + i)));
            urls.push_back(official + name);
            packed.push_back(i == 3 ? deflated(contents.back()) : std::string());
            official_files.serve(name, packed.back().empty() ? contents.back() : packed.back());
        }
        // The address of the last part answers that its server fails.
        official_files.refuse("part-7.bin", 500);
        list.push_back(parts_entry("parts", contents, urls, packed));
        const std::string slow = blob(300000, 'v');
        list.push_back(catalog_entry("slow", slow, official + "slow.bin"));
        catalog["models"] = list;
        db.set_value("catalog", catalog.dump());
        official_files.serve("slow.bin", slow);
        albireo::model_manager m(db, albireo::join_path(work, "models-5"));
        albireo::user_error started;
        albireo::installed_model im;
        check(m.start_download("parts", started), "the download of a model of eight parts starts");
        json d = wait_download(m, "parts");
        const std::string last = official + "part-7.bin cannot be downloaded: the request is answered with the status "
            "500";
        check(d["state"].as_string() == "error" && d["code"].as_string() == "download_failed"
            && d["error"].as_string() == last && db.download_state("parts").is_object(),
            "a part whose address fails ends the download in error, its progress kept (" + d.dump() + ")");
        official_files.serve("part-7.bin", contents[7]);
        check(m.start_download("parts", started), "the download of the model of eight parts starts again");
        d = wait_download(m, "parts");
        std::string whole;
        bool each_once = true;
        for (int i = 0; i < 8; ++i)
        {
            whole += contents[static_cast<size_t>(i)];
            each_once = each_once && official_files.count("part-" + std::to_string(i) + ".bin") == (i < 7 ? 1 : 4);
        }
        check(d["state"].as_string() == "done" && installed(db, "parts", im) && read_text(im.file) == whole
            && im.sha256 == albireo::sha256_hex(whole) && d["received"].as_int(-1) == d["total"].as_int(-2)
            && each_once, "a model of eight parts, one compressed, resumes with the part it lacked (" + d.dump()
            + ")");

        // The catalog: the folder of the versions serves the signed catalog of the repository.
        if (repository_catalog.empty() || repository_signature.empty())
        {
            std::printf("skip the signed catalog, which the sources of this build do not give\n");
        }
        else
        {
            const json signed_catalog = json::parse_or_null(repository_catalog);
            const long long models = static_cast<long long>(signed_catalog["models"].size());
            const std::string address = dist + "/catalog.json";
            albireo::store cdb(albireo::join_path(work, "albireo-6.db"));
            albireo::model_manager cm(cdb, albireo::join_path(work, "models-6"));
            std::string error;
            dist_files.serve("catalog.json", repository_catalog);
            bool ok = cm.refresh_catalog(error);
            check(!ok && error == "the signature of the catalog cannot be downloaded from " + address + ".sig: the "
                "request is answered with the status 404", "a catalog whose signature the folder lacks fails with "
                "the address of the signature (" + error + ")");
            dist_files.serve("catalog.json.sig", other_signature);
            ok = cm.refresh_catalog(error);
            check(!ok && error == "the catalog of " + address + " is refused: the signature of the catalog is not "
                "valid" && cm.catalog_status()["models"].as_int() == 0, "a catalog with another signature is "
                "refused (" + error + ")");
            dist_files.serve("catalog.json.sig", repository_signature);
            const int lines = logged("models: catalog read from " + address);
            error.clear();
            ok = cm.refresh_catalog(error);
            const json s = cm.catalog_status();
            check(ok && s["models"].as_int() == models && s["state"].as_string() == "ok"
                && s["updated"].as_string() == signed_catalog["updated"].as_string()
                && logged("models: catalog read from " + address) == lines + 1,
                "the signed catalog of the repository, served by the folder of the versions, is installed (" + error
                + ")");
            dist_files.remove("catalog.json");
            dist_files.remove("catalog.json.sig");
            cm.stop();
        }

        // A download cancelled while its file arrives ends at once, its partial file removed.
        check(m.start_download("slow", started), "the download of a model whose address is slow starts");
        long long received = 0;
        for (int i = 0; i < 300 && received == 0; ++i)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            const json downloads = m.downloads();
            for (const auto& x : downloads.elements())
                if (x["id"].as_string() == "slow") received = x["received"].as_int(0);
        }
        const auto cancelled_at = std::chrono::steady_clock::now();
        m.cancel_download("slow");
        d = wait_download(m, "slow");
        const double cancel_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()
            - cancelled_at).count();
        check(received > 0 && received < static_cast<long long>(slow.size()) && d["state"].as_string() == "cancelled"
            && cancel_seconds < 5 && official_files.count("slow.bin") == 1 && !installed(db, "slow", im)
            && !albireo::file_exists(albireo::join_path(m.models_dir(), "slow.gguf.partial"))
            && !db.download_state("slow").is_object(), "a download cancelled while its file arrives ends in "
            + std::to_string(static_cast<int>(cancel_seconds)) + " s, its partial file and progress removed ("
            + d.dump() + ")");
        m.stop();
    }

    {
        // The settings of an earlier version: read without error, written again without what this version lacks.
        const std::string folder = albireo::join_path(work, "settings");
        albireo::make_dirs(folder);
        const std::string settings_file = albireo::join_path(folder, "settings.json");
        const std::string key_file = albireo::join_path(folder, "web_search.secret");
        write_text(settings_file, "{\"port\": 9123, \"web_search\": \"brave\", \"web_search_url\": "
            "\"https://searx.example.org\", \"web_search_key_set\": true, \"web_search_key\": \"BSA-by-hand-42\", "
            "\"public_link\": \"https://storage.example/link?code=0123456789\"}");
        write_text(key_file, "BSA-secret-0123456789");
        {
            albireo::settings_store store(settings_file);
            const std::string text = read_text(settings_file), copy = read_text(settings_file + ".bak");
            check(store.get().port == 9123 && store.get().web_search == "wikipedia"
                && text.find("storage.example") == std::string::npos
                && copy.find("storage.example") == std::string::npos && text.find("web_search_url") == std::string::npos
                && text.find("web_search_key") == std::string::npos && text.find("public_link") == std::string::npos
                && text.find("BSA-") == std::string::npos && !albireo::file_exists(key_file),
                "the settings of an earlier version are read, and written again without what this version lacks");
        }
        albireo::host_settings s;
        const char* const providers[] = { "auto", "brave", "searxng", "wikipedia" };
        bool wikipedia = s.web_search == "wikipedia";
        for (const char* p : providers)
        {
            json j = json::object();
            j["web_search"] = p;
            s.from_json(j);
            wikipedia = wikipedia && s.web_search == "wikipedia";
        }
        json none = json::object();
        none["web_search"] = "none";
        s.from_json(none);
        const bool off = s.web_search == "none";
        json number = json::object();
        number["web_search"] = 3;
        s.from_json(number);
        const json document = s.to_json();
        check(wikipedia && off && s.web_search == "wikipedia" && !document.contains("public_link")
            && !document.contains("web_search_url") && !document.contains("web_search_key_set"),
            "the search of the settings is wikipedia or none, and the documents give no link and no key");

        // The graph of OpenVINO: auto, the default before version 2 of the document, reads off.
        write_text(settings_file, "{\"port\": 9124, \"graph\": \"auto\"}");
        bool before = false;
        {
            albireo::settings_store store(settings_file);
            const json written = json::parse_or_null(read_text(settings_file));
            before = store.get().port == 9124 && store.get().graph == "off"
                && written["settings_version"].as_int() == 3 && written["graph"].as_string() == "off";
        }
        // The accelerator cpu, the graph on the processor chosen before version 2, keeps it.
        write_text(settings_file, "{\"port\": 9126, \"graph\": \"auto\", \"accelerator\": \"cpu\"}");
        bool kept = false;
        {
            albireo::settings_store store(settings_file);
            kept = store.get().port == 9126 && store.get().graph == "auto" && store.get().accelerator == "cpu";
        }
        write_text(settings_file, "{\"port\": 9125, \"graph\": \"auto\", \"settings_version\": 2}");
        bool chosen = false;
        {
            albireo::settings_store store(settings_file);
            chosen = store.get().port == 9125 && store.get().graph == "auto";
        }
        // A document of a later version keeps its version when this one writes it.
        write_text(settings_file, "{\"port\": 9127, \"graph\": \"auto\", \"settings_version\": 4}");
        bool later = false;
        {
            albireo::settings_store store(settings_file);
            store.update([](albireo::host_settings& s) { s.port = 9128; });
            const json written = json::parse_or_null(read_text(settings_file));
            later = store.get().graph == "auto" && written["port"].as_int() == 9128
                && written["settings_version"].as_int() == 4;
        }
        // The 8192 tokens of an answer of the relay, the default of version 2, read 16384; chosen since, they stay.
        write_text(settings_file, "{\"port\": 9129, \"relay\": {\"max_output\": 8192}, \"settings_version\": 2}");
        bool raised = false;
        {
            albireo::settings_store store(settings_file);
            const json written = json::parse_or_null(read_text(settings_file));
            raised = store.get().relay.max_output == 16384 && written["relay"]["max_output"].as_int() == 16384
                && written["settings_version"].as_int() == 3;
        }
        write_text(settings_file, "{\"port\": 9130, \"relay\": {\"max_output\": 8192}, \"settings_version\": 3}");
        bool output_kept = false;
        {
            albireo::settings_store store(settings_file);
            output_kept = store.get().port == 9130 && store.get().relay.max_output == 8192;
        }
        check(raised && output_kept && albireo::relay_settings().max_output == 16384,
            "the relay gives 16384 tokens to an answer by default, 8192 of a document of version 2 reads 16384, and "
            "8192 chosen since stays");
        json change = albireo::host_settings().to_json();
        change["graph"] = "auto";
        albireo::host_settings changed;
        changed.from_json(change);
        check(before && kept && chosen && later && albireo::host_settings().graph == "off" && changed.graph == "auto"
                && !change.contains("settings_version"),
            "the graph of OpenVINO is off by default, auto of a document before version 2 reads off unless the "
            "accelerator is cpu, auto chosen since then stays, and a document of a later version keeps its version");
    }

    {
        // A database damaged beyond its header fails its opening as malformed.
        const std::string path = albireo::join_path(work, "damaged.db");
        {
            albireo::store db(path);
            for (int i = 0; i < 200; ++i) db.set_value("key-" + std::to_string(i), blob(2000, static_cast<char>(i)));
        }
        for (const char* part : { "-wal", "-shm" }) albireo::remove_file(path + part);
        std::string bytes = read_text(path);
        check(bytes.size() > 8 * 4096, "the database spans several pages");
        // Its first page, the header and the schema, stays; the pages of its tables are erased.
        for (size_t i = 4096; i < bytes.size(); ++i) bytes[i] = 0;
        write_text(path, bytes);
        bool malformed = false;
        try
        {
            albireo::store damaged(path);
        }
        catch (const std::exception& e)
        {
            malformed = std::string(e.what()).find("malformed") != std::string::npos;
        }
        check(malformed, "a damaged database fails its opening as malformed");
    }

    {
        // A file written atomically replaces the one in place and leaves no temporary file.
        const std::string file = albireo::join_path(work, "atomic.txt");
        check(albireo::write_file_atomic(file, "first") && albireo::write_file_atomic(file, "second")
            && read_text(file) == "second", "a file written atomically replaces its content");
        bool temporary = false;
        for (const auto& n : albireo::list_dir(work)) temporary = temporary || n.find("atomic.txt.tmp-") == 0;
        check(!temporary, "no temporary file is left");
    }

    {
        // The public addresses: those that follow and precede each range that is not public, and its bounds.
        const char* const public_addresses[] = {
            "1.0.0.0", "9.255.255.255", "11.0.0.0", "100.63.255.255", "100.128.0.0", "126.255.255.255",
            "128.0.0.0", "169.253.255.255", "169.255.0.0", "172.15.255.255", "172.32.0.0", "191.255.255.255",
            "192.0.1.0", "192.0.1.255", "192.0.3.0", "192.88.98.255", "192.88.100.0", "192.167.255.255",
            "192.169.0.0", "198.17.255.255", "198.20.0.0", "198.51.99.255", "198.51.101.0", "203.0.112.255",
            "203.0.114.0", "223.255.255.255", "8.8.8.8", "::1:0:0", "ff:ffff:ffff:ffff:ffff:ffff:ffff:ffff",
            "100:0:0:1::", "2001:db7:ffff:ffff:ffff:ffff:ffff:ffff", "2001:db9::", "2000:ffff:ffff:ffff::",
            "2001:1::", "64:ff9b:0:ffff:ffff:ffff:ffff:ffff", "64:ff9b:2::",
            "fbff:ffff:ffff:ffff:ffff:ffff:ffff:ffff", "fe00::", "fe7f:ffff:ffff:ffff:ffff:ffff:ffff:ffff",
            "::fffe:ffff:ffff", "::1:0:0:0", "::ffff:8.8.8.8", "64:ff9a:ffff:ffff:ffff:ffff:ffff:ffff",
            "64:ff9b::1:0:0", "64:ff9b::808:808", "2001:ffff:ffff:ffff:ffff:ffff:ffff:ffff", "2003::",
            "2002:808:808::", "2606:4700:4700::1111"
        };
        const char* const private_addresses[] = {
            "0.0.0.0", "0.255.255.255", "10.0.0.0", "10.255.255.255", "100.64.0.0", "100.127.255.255",
            "127.0.0.0", "127.255.255.255", "169.254.0.0", "169.254.255.255", "172.16.0.0", "172.31.255.255",
            "192.0.0.0", "192.0.0.255", "192.0.2.0", "192.0.2.255", "192.88.99.0", "192.88.99.255",
            "192.168.0.0", "192.168.255.255", "198.18.0.0", "198.19.255.255", "198.51.100.0", "198.51.100.255",
            "203.0.113.0", "203.0.113.255", "224.0.0.0", "239.255.255.255", "240.0.0.0", "255.255.255.255",
            "::", "::1", "100::", "100::ffff:ffff:ffff:ffff", "2001:db8::", "2001:db8:ffff:ffff:ffff:ffff:ffff:ffff",
            "fc00::", "fdff:ffff:ffff:ffff:ffff:ffff:ffff:ffff", "fe80::", "febf:ffff:ffff:ffff:ffff:ffff:ffff:ffff",
            "fec0::", "feff:ffff:ffff:ffff:ffff:ffff:ffff:ffff", "ff00::", "ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff",
            "::ffff:0.0.0.0", "::ffff:127.0.0.1", "::ffff:10.1.2.3", "::ffff:192.168.1.1", "64:ff9b::7f00:1",
            "64:ff9b::a00:1", "2002:7f00:1::", "2002:c0a8:101::1", "2002:a9fe:1::", "::2", "::7f00:1",
            "::ffff:ffff", "64:ff9b:1::", "64:ff9b:1::a00:1", "64:ff9b:1:ffff:ffff:ffff:ffff:ffff", "2001::",
            "2001::1", "2001:0:ffff:ffff:ffff:ffff:ffff:ffff"
        };
        std::string wrong;
        for (const char* a : public_addresses)
            if (!albireo::public_address(a)) wrong += std::string(" ") + a;
        check(wrong.empty(), "the addresses beside the ranges that are not public are public" + wrong);
        wrong.clear();
        for (const char* a : private_addresses)
            if (albireo::public_address(a)) wrong += std::string(" ") + a;
        check(wrong.empty(), "the addresses of the ranges that are not public are not" + wrong);
        check(!albireo::public_address("example.org") && !albireo::public_address("127.1")
            && !albireo::public_address(""), "a text that is no address is not public");

        // The addresses refused before any connection: 400 for an invalid one, 403 for a local or private one.
        albireo::host_settings web;
        auto fetch = [&](const std::string& url, const albireo::host_settings& s, const std::string& language) {
            json request = json::object();
            request["url"] = url;
            if (!language.empty()) request["language"] = language;
            return albireo::web_fetch(request, s);
        };
        struct refusal
        {
            std::string url;
            int status;
        };
        const refusal refusals[] = {
            {"ftp://example.org/file", 400}, {"file:///etc/passwd", 400}, {"javascript:alert(1)", 400},
            {"http://user:secret@example.org/", 400}, {"http://user@example.org/", 400}, {"http:///no-host", 400},
            {"http://exa mple.org/", 400}, {"http://999.1.1.1/", 400}, {"http://example.org:99999/", 400},
            {"https://intranet/", 403}, {"http://localhost/", 403}, {"http://LOCALHOST./", 403},
            {"http://app.localhost:8080/", 403}, {"http://printer.local/", 403}, {"http://db.internal/", 403},
            {"http://nas.home.arpa/", 403}, {"http://2130706433/", 403}, {"http://0x7f.1/", 403},
            {"http://127.1/", 403}, {"http://017700000001/", 403}, {"http://[::1]/", 403},
            {"http://[::ffff:127.0.0.1]/", 403}, {"http://[::ffff:7f00:1]/", 403}, {"http://10.0.0.1/", 403},
            {"http://[fe80::1]/", 403}, {"http://169.254.169.254/latest/meta-data/", 403},
            {base_url + "/web/page.html", 403}
        };
        for (const auto& r : refusals)
        {
            const albireo::web_reply reply = fetch(r.url, web, "");
            check(reply.status == r.status, "the address " + r.url + " is refused with " + std::to_string(r.status)
                + " (" + std::to_string(reply.status) + " " + reply.code + ": " + reply.message + ")");
        }
        const albireo::web_reply local = fetch("http://[::ffff:127.0.0.1]/", web, "");
        check(local.code == "address_refused" && local.message == "the address of [::ffff:127.0.0.1] is local or "
            "private, which the web access of Albireo does not read",
            "a refusal names the host (" + local.message + ")");

        // The service offline and the web access turned off refuse both routes; the capability follows.
        albireo::host_settings offline = web, off = web, none = web;
        offline.offline = true;
        off.web_access = false;
        none.web_search = "none";
        json search_request = json::object();
        search_request["query"] = "Einstein relativit\xc3\xa9";
        albireo::web_reply reply = fetch("https://example.org/", offline, "");
        check(reply.status == 403 && reply.code == "offline", "a page is refused offline (" + reply.message + ")");
        reply = albireo::web_search(search_request, offline);
        check(reply.status == 403 && reply.code == "offline", "a search is refused offline");
        reply = fetch("https://example.org/", off, "");
        check(reply.status == 403 && reply.code == "web_access_off",
            "a page is refused with the web access turned off");
        reply = albireo::web_search(search_request, off);
        check(reply.status == 403 && reply.code == "web_access_off", "a search is refused with the web access off");
        reply = albireo::web_search(search_request, none);
        check(reply.status == 403 && reply.code == "no_search_provider" && reply.message == "no search provider is set",
            "a search without provider is refused");
        check(albireo::web_capability(web).dump() == "{\"available\":true,\"search\":\"wikipedia\"}"
            && albireo::web_capability(offline).dump() == "{\"available\":false,\"search\":\"none\"}"
            && albireo::web_capability(off).dump() == "{\"available\":false,\"search\":\"none\"}"
            && albireo::web_capability(none).dump() == "{\"available\":true,\"search\":\"none\"}"
            && albireo::web_search_provider(web) == "wikipedia" && albireo::web_search_provider(none) == "none",
            "the capability gives the web access and its provider of search, wikipedia or none");

        // The pages of the local server, the loopback allowed for the tests.
        albireo::web_allow_loopback_for_tests(true);
        reply = fetch(base_url + "/web/page.html", web, "");
        const json& b = reply.body;
        check(reply.status == 200 && b["status"].as_int() == 200 && b["content_type"].as_string() == "text/html"
            && b["charset"].as_string() == "utf-8" && !b["truncated"].as_bool()
            && b["size"].as_int() == static_cast<long long>(page.size())
            && albireo::base64_decode(b["data"].as_string()) == page && b["url"].as_string() == base_url
            + "/web/page.html" && b["final_url"].as_string() == base_url + "/web/page.html",
            "a page is read with its status, its type and its bytes (" + reply.message + ")");
        reply = fetch(base_url + "/web/large.txt", web, "");
        check(reply.status == 200 && reply.body["truncated"].as_bool() && reply.body["size"].as_int() == (2 << 20)
            && albireo::base64_decode(reply.body["data"].as_string()) == large_text.substr(0, 2u << 20),
            "a text is cut at 2 MB (" + reply.message + ")");
        reply = fetch(base_url + "/web/image.png", web, "");
        check(reply.status == 415 && reply.code == "unsupported_type" && reply.message.find("image/png")
            != std::string::npos, "a type the web access does not read is refused (" + reply.message + ")");
        reply = fetch(base_url + "/web/small.pdf", web, "");
        check(reply.status == 200 && reply.body["content_type"].as_string() == "application/pdf"
            && albireo::base64_decode(reply.body["data"].as_string()) == "%PDF-1.4\n%%EOF\n", "a PDF file is read");
        reply = fetch(base_url + "/web/large.pdf", web, "");
        check(reply.status == 413 && reply.code == "too_large", "a PDF file announced above 20 MB is refused ("
            + reply.message + ")");
        reply = fetch(base_url + "/web/stream.pdf", web, "");
        check(reply.status == 413 && reply.code == "too_large", "a PDF file that passes 20 MB while it is read is "
            "refused (" + reply.message + ")");
        reply = fetch(base_url + "/web/missing", web, "");
        check(reply.status == 200 && reply.body["status"].as_int() == 404
            && albireo::base64_decode(reply.body["data"].as_string()) == "<p>no such page</p>",
            "a page that answers 404 is given with its status and its body");
        reply = fetch(base_url + "/web/to-private", web, "");
        check(reply.status == 403 && reply.code == "address_refused" && reply.message.find("192.168.1.10")
            != std::string::npos, "a redirection to a private address is refused (" + reply.message + ")");
        reply = fetch(base_url + "/web/relative", web, "");
        check(reply.status == 200 && reply.body["final_url"].as_string() == base_url + "/web/page.html?from=relative"
            && albireo::base64_decode(reply.body["data"].as_string()) == page,
            "a relative redirection is followed to its address (" + reply.message + ")");
        reply = fetch(base_url + "/web/loop", web, "");
        check(reply.status == 502 && reply.code == "too_many_redirects",
            "redirections are followed five times at most");
        reply = fetch(base_url + "/web/headers", web, "fr-FR");
        check(reply.status == 200 && albireo::base64_decode(reply.body["data"].as_string()) == std::string("Albireo/")
            + ALBIREO_VERSION + " (+https://github.com/Cydral/Dlib-Transformer-extensions)\nfr-FR\n",
            "a page receives the User-Agent of Albireo, the language asked and no cookie");
        albireo::http_cancel_all("the service stops");
        reply = fetch(base_url + "/web/page.html", web, "");
        check(reply.status == 503 && reply.code == "cancelled", "a service that stops ends the reading of pages");
        albireo::http_restore();

        // The search of Wikipedia, answered by the local server.
        albireo::web_provider_origin_for_tests(base_url);
        search_request["count"] = 5;
        search_request["language"] = "fr";
        reply = albireo::web_search(search_request, web);
        const json results = reply.body["results"];
        check(reply.status == 200 && reply.body["provider"].as_string() == "wikipedia" && results.size() == 2
            && results[0]["title"].as_string() == "Albert Einstein"
            && results[0]["url"].as_string() == "https://fr.wikipedia.org/wiki/Albert_Einstein"
            && results[0]["snippet"].as_string() == "Albert Einstein was a \"physicist\""
            && results[1]["url"].as_string() == "https://fr.wikipedia.org/wiki/Einstein_(crater)"
            && results[1]["snippet"].as_string() == "Lunar crater",
            "Wikipedia gives its pages (" + reply.message + ")");
        {
            std::lock_guard<std::mutex> lock(seen_m);
            check(seen_query == "Einstein relativit\xc3\xa9" && seen_count == "5"
                && seen_agent == std::string("Albireo/") + ALBIREO_VERSION
                + " (https://github.com/Cydral/Dlib-Transformer-extensions; contact@cydral-technology.eu)",
                "Wikipedia receives the query, the count and the User-Agent with a contact (" + seen_agent + ")");
        }
        search_request["query"] = "too many";
        reply = albireo::web_search(search_request, web);
        check(reply.status == 429 && reply.code == "rate_limited" && reply.retry_after == 30
            && reply.message.find("Wikipedia limits the rate") != std::string::npos,
            "a limit of the rate of Wikipedia is reported with its delay (" + reply.message + ")");
        json invalid = json::object();
        invalid["query"] = "   ";
        const bool empty_refused = albireo::web_search(invalid, web).code == "invalid_query";
        invalid["query"] = std::string(401, 'q');
        const bool long_refused = albireo::web_search(invalid, web).code == "invalid_query";
        std::string four_hundred;
        for (int i = 0; i < 400; ++i) four_hundred += "\xc3\xa9";
        invalid["query"] = four_hundred;
        const bool characters_counted = albireo::web_search(invalid, web).status == 200;
        invalid["query"] = "ok";
        invalid["count"] = 11;
        const bool count_refused = albireo::web_search(invalid, web).code == "invalid_count";
        invalid["count"] = 2;
        invalid["language"] = "french";
        const bool language_refused = albireo::web_search(invalid, web).code == "invalid_language";
        check(empty_refused && long_refused && characters_counted && count_refused && language_refused,
            "a query of 1 to 400 characters, a count of 1 to 10 and a code of language are required");

        albireo::web_provider_origin_for_tests("");
        albireo::web_allow_loopback_for_tests(false);

        // The log names the hosts read and the provider, never a path or a query.
        bool leaked = false, read_line = false, search_line = false;
        for (const auto& line : albireo::log_file::instance().recent())
        {
            leaked = leaked || line.find("relativit") != std::string::npos || line.find("/web/") != std::string::npos
                || line.find("q=") != std::string::npos;
            read_line = read_line || line.find("web: 127.0.0.1 read (200, ") != std::string::npos;
            search_line = search_line || line.find("web: search through wikipedia (2 results)") != std::string::npos;
        }
        check(!leaked && read_line && search_line, "the log names the hosts and the provider, never a path or a "
            "query");
    }

    {
        // The relay: its secrets in the settings, the restoration of the substitutes, the memory of the
        // pseudonymization, and the requests of its four providers to a local server that answers as each.
        const std::string folder = albireo::join_path(work, "relay-settings");
        albireo::make_dirs(folder);
        const std::string file = albireo::join_path(folder, "settings.json");
        const std::string secret_file = albireo::join_path(folder, "relay.secret");
        const std::string key = "sk-ant-test-0123456789";
        {
            albireo::settings_store store(file);
            store.update([&](albireo::host_settings& s) {
                s.relay.enabled = true;
                s.relay.provider = "claude";
                s.relay.model = "claude-opus-5-5";
                s.relay.secret = key;
            });
        }
        const std::string text = read_text(file);
        bool reread = false;
        {
            albireo::settings_store store(file);
            reread = store.get().relay.secret == key && store.get().relay.to_json()["secret"].as_string() == "********";
        }
        // On Windows, relay.secret holds the key encrypted for the account (DPAPI).
#if defined(_WIN32)
        const bool sealed = read_text(secret_file).find(key) == std::string::npos;
#else
        const bool sealed = true;
#endif
        check(text.find(key) == std::string::npos && text.find("\"secret\": \"********\"") != std::string::npos
            && read_text(file + ".bak").find(key) == std::string::npos && albireo::file_exists(secret_file) && reread
            && sealed, "the key of the relay stays out of settings.json and its copy, kept in relay.secret and read "
            "again");
        json edited = json::parse_or_null(text);
        edited["relay"]["provider"] = "ollama";
        write_text(file, edited.dump());
        bool elsewhere = false;
        {
            albireo::settings_store store(file);
            elsewhere = store.get().relay.secret.empty();
            store.update([](albireo::host_settings& s) { s.relay.enabled = false; });
        }
        check(elsewhere && !albireo::file_exists(secret_file),
            "a settings.json that names another provider reads no key, and relay.secret goes with the key");

        /*
            The profiles: the relay keeps what was given for each provider, its key included, while
            it points to another one, turned off or not, and a return to a provider finds it again.
        */
        {
            const std::string profiles = albireo::join_path(work, "relay-profiles");
            albireo::make_dirs(profiles);
            const std::string profiles_file = albireo::join_path(profiles, "settings.json");
            const std::string claude_key = "sk-ant-profile-1111", openai_key = "sk-oai-profile-2222";
            // check_secrets: test value
            const std::string password = "basic-profile-3333";
            auto change = [](const albireo::relay_settings& from, const std::string& changes,
                albireo::relay_settings& to) { return from.merge(json::parse_or_null(changes), to); };
            bool merged = false, mask_elsewhere = false;
            {
                albireo::settings_store store(profiles_file);
                albireo::relay_settings first, second, third, refused;
                merged = change(store.get().relay, "{\"enabled\": true, \"provider\": \"claude\", \"model\": "
                    "\"claude-opus-5-5\", \"secret\": \"" + claude_key + "\"}", first)
                    && change(first, "{\"provider\": \"chatgpt\", \"model\": \"gpt-6.2-sol\", \"secret\": \""
                        + openai_key + "\"}", second)
                    && second.provider == "chatgpt" && second.secret == openai_key && second.saved.count("claude") == 1
                    && second.saved["claude"].secret == claude_key && second.saved["claude"].model == "claude-opus-5-5"
                    && second.saved.count("openai") == 0;
                // The mask of the key of the provider left gives no key to the provider taken.
                mask_elsewhere = !change(second, "{\"provider\": \"ollama\", \"secret\": \"********\"}", refused);
                merged = merged && change(second, "{\"provider\": \"openai\", \"url\": \"http://127.0.0.1:9/v1\", "
                    "\"auth\": \"basic\", \"user\": \"anna\", \"secret\": \"" + password + "\", \"model\": \"local\", "
                    "\"context\": 8192}", third)
                    && third.saved.size() == 2 && third.saved["chatgpt"].secret == openai_key;
                store.update([&](albireo::host_settings& s) { s.relay = third; });
            }
            const std::string written = read_text(profiles_file) + read_text(profiles_file + ".bak");
            bool hidden = true;
            for (const std::string& secret : { claude_key, openai_key, password })
                hidden = hidden && written.find(secret) == std::string::npos;
            const json document = json::parse_or_null(read_text(profiles_file));
            hidden = hidden && document["relay"]["saved"]["claude"]["secret"].as_string() == "********"
                && document["relay"]["saved"]["chatgpt"]["model"].as_string() == "gpt-6.2-sol";
            bool reread = false, back_again = false, moved_refused = false, same_address = false, cleared = false;
            {
                albireo::settings_store store(profiles_file);
                const albireo::relay_settings r = store.get().relay;
                reread = r.provider == "openai" && r.secret == password && r.saved.count("claude") == 1
                    && r.saved.at("claude").secret == claude_key && r.saved.at("chatgpt").secret == openai_key;
                albireo::relay_settings off, back, moved, same, emptied;
                // The relay turned off, then back to Claude with the mask of its key.
                back_again = change(r, "{\"enabled\": false}", off) && !off.enabled && off.secret == password
                    && off.saved.size() == 2
                    && change(off, "{\"enabled\": true, \"provider\": \"claude\", \"secret\": \"********\"}", back)
                    && back.enabled && back.provider == "claude" && back.secret == claude_key
                    && back.model == "claude-opus-5-5" && back.url.empty() && back.saved.count("claude") == 0
                    && back.saved.at("openai").secret == password && back.saved.at("openai").user == "anna"
                    && back.saved.at("openai").context == 8192 && back.saved.at("chatgpt").secret == openai_key
                    && back.to_json().dump().find(openai_key) == std::string::npos
                    && back.to_json()["saved"]["openai"]["secret"].as_string() == "********";
                // The stored password goes back to its own address, and to no other one.
                moved_refused = !change(back, "{\"provider\": \"openai\", \"url\": \"http://127.0.0.1:10/v1\", "
                    "\"secret\": \"********\"}", moved);
                same_address = change(back, "{\"provider\": \"openai\", \"secret\": \"********\"}", same)
                    && same.secret == password && same.url == "http://127.0.0.1:9/v1" && same.auth == "basic"
                    && same.user == "anna" && same.model == "local" && same.saved.at("claude").secret == claude_key;
                // A key emptied for a provider leaves those of the others.
                cleared = change(back, "{\"provider\": \"chatgpt\", \"secret\": \"\"}", emptied)
                    && emptied.secret.empty() && emptied.model == "gpt-6.2-sol"
                    && emptied.saved.at("claude").secret == claude_key;
                store.update([&](albireo::host_settings& s) { s.relay = back; });
            }
            check(merged && mask_elsewhere && hidden && reread,
                "the relay keeps the model and the key given for each provider while it points to another one, the "
                "keys out of settings.json and read again at the next start");
            check(back_again && moved_refused && same_address && cleared,
                "a return to a provider finds its model and its key again, the relay turned off in between, the mask "
                "standing for the key of that provider at its own address only");
            // A settings.json edited so that a saved profile names another address reads no secret for it.
            json tampered = json::parse_or_null(read_text(profiles_file));
            tampered["relay"]["saved"]["openai"]["url"] = "http://evil.example/v1";
            write_text(profiles_file, tampered.dump());
            bool withheld = false;
            {
                albireo::settings_store store(profiles_file);
                const albireo::relay_settings r = store.get().relay;
                withheld = r.secret == claude_key && r.saved.at("openai").secret.empty()
                    && r.saved.at("chatgpt").secret == openai_key;
            }
            // A document of an earlier version, without profiles, reads as before and gains none.
            write_text(profiles_file, "{\"relay\": {\"enabled\": true, \"provider\": \"ollama\", \"model\": "
                "\"gemma4:31b\", \"secret\": \"sk-clear-4444\"}, \"settings_version\": 3}");
            bool earlier = false;
            {
                albireo::settings_store store(profiles_file);
                earlier = store.get().relay.provider == "ollama" && store.get().relay.secret == "sk-clear-4444"
                    && store.get().relay.saved.empty()
                    && read_text(profiles_file).find("sk-clear") == std::string::npos;
            }
            check(withheld && earlier, "a saved profile edited to name another address reads no secret, and a "
                "document without profiles reads as before, its key in clear moved to relay.secret");

            /*
                The profiles typed for the other providers, which the tray sends with the one it
                shows, and the account and the base of GitHub Copilot, which its sign-in alone sets.
            */
            albireo::relay_settings base, typed, refused_mask, kept, replaced;
            base.provider = "chatgpt";
            base.secret = "sk-c";
            base.model = "gpt-6.2-sol";
            base.saved["claude"].secret = "sk-a";
            base.saved["claude"].model = "claude-opus-5-5";
            const bool all_typed = change(base, "{\"provider\": \"claude\", \"secret\": \"********\", \"profiles\": "
                "{\"chatgpt\": {\"model\": \"gpt-6-luna\", \"secret\": \"********\"}, \"ollama\": {\"model\": "
                "\"gpt-oss:20b\", \"secret\": \"sk-o\"}, \"openai\": {\"url\": \"\"}}}", typed)
                && typed.provider == "claude" && typed.secret == "sk-a"
                && typed.saved.at("chatgpt").model == "gpt-6-luna"
                && typed.saved.at("chatgpt").secret == "sk-c" && typed.saved.at("ollama").secret == "sk-o"
                && typed.saved.count("openai") == 0 && typed.saved.count("claude") == 0;
            const bool mask_refused = !change(base, "{\"profiles\": {\"ollama\": {\"secret\": \"********\"}}}",
                refused_mask);
            albireo::relay_profile& github = base.saved["copilot"];
            github.secret = "gho_kept";
            github.user = "octocat";
            github.url = "https://api.individual.githubcopilot.com";
            github.model = "claude-test";
            const bool account_kept = change(base, "{\"profiles\": {\"copilot\": {\"model\": \"gpt-test\", "
                "\"secret\": \"********\", \"user\": \"mallory\", \"url\": \"https://evil.example\"}}}", kept)
                && kept.saved.at("copilot").secret == "gho_kept" && kept.saved.at("copilot").user == "octocat"
                && kept.saved.at("copilot").url == "https://api.individual.githubcopilot.com"
                && kept.saved.at("copilot").model == "gpt-test"
                && change(base, "{\"provider\": \"copilot\", \"secret\": \"github_pat_typed\"}", replaced)
                && replaced.secret == "github_pat_typed" && replaced.user.empty() && replaced.url.empty()
                && replaced.model == "claude-test" && replaced.saved.at("chatgpt").secret == "sk-c";
            {
                albireo::settings_store store(profiles_file);
                store.update([&](albireo::host_settings& s) { s.relay = kept; });
            }
            bool github_reread = false;
            {
                albireo::settings_store store(profiles_file);
                const albireo::relay_settings r = store.get().relay;
                github_reread = r.saved.count("copilot") == 1 && r.saved.at("copilot").secret == "gho_kept"
                    && r.saved.at("copilot").user == "octocat"
                    && read_text(profiles_file).find("gho_kept") == std::string::npos;
            }
            check(all_typed && mask_refused && account_kept && github_reread,
                "a saving keeps what was typed for every provider shown, the mask standing for a stored key alone, "
                "and the account of GitHub Copilot stays the one of its sign-in");
        }

        // The values come back in an answer cut at any place, at the boundaries of words only.
        std::map<std::string, std::string> values;
        values["Xoydoeh Nuggwdfsorn"] = "Jean Dupont";
        values["Qbspm"] = "Paris";
        values["[[PERSON:Xoydoeh Nuggwdfsorn#EKR]]"] = "Jean Dupont";
        {
            albireo::stream_restorer r(values);
            std::string out;
            for (const char* chunk : { "Bonjour Xoy", "doeh Nugg", "wdfsorn, de Qbs", "pm et Qbspmx. ",
                     "M. Nuggwdfsorn", " et [[PERSON:Xoydoeh", " Nuggwdfsorn#EKR]], d\xE2\x80\x99Xoydoeh" })
                out += r.feed(chunk);
            out += r.finish();
            check(out == "Bonjour Jean Dupont, de Paris et Qbspmx. M. Dupont et Jean Dupont, d\xE2\x80\x99Jean",
                "the substitutes of an answer cut anywhere come back as their values, their words alone too ("
                + out + ")");
            std::map<std::string, std::string> both;
            both["Mxrtin"] = "Durand";
            both["Jxan Mxrtin"] = "Paul Dupont";
            albireo::stream_restorer w(both);
            const std::string kept = w.feed("Ask Mxrtin, then Jxan Mxrtin.") + w.finish();
            check(kept == "Ask Durand, then Paul Dupont.", "a whole substitute keeps its value when it is also a word "
                "of another one (" + kept + ")");
        }

        // A local server that answers as Pseudalis and as the providers.
        struct relay_mock
        {
            std::mutex m;
            int anonymized = 0;
            int responses = 0;      // the requests of the Responses interface received
            std::string mode = "ok";
            json body;
            httplib::Headers headers;
        } mock;
        const std::vector<std::pair<std::string, std::string>> people = { { "Jean Dupont", "Xoydoeh Nuggwdfsorn" },
            { "Paris", "Qbspm" }, { "Marie Curie", "Lsyiq Bfksz" }, { "Lyon", "Wpzq" } };
        auto tag_of = [](const std::string& substitute) { return "[[PERSON:" + substitute + "#EKR]]"; };
        httplib::Server relay_server;
        relay_server.Post("/v1/text/anonymize", [&](const httplib::Request& req, httplib::Response& res) {
            const json in = json::parse_or_null(req.body);
            const bool tags = in["tags"].as_bool(true);
            std::string text = in["text"].as_string(), out;
            json spans = json::array(), subs = json::array();
            for (size_t i = 0; i < text.size();)
            {
                bool hit = false;
                for (const auto& p : people)
                    if (text.compare(i, p.first.size(), p.first) == 0)
                    {
                        const std::string written = tags ? tag_of(p.second) : p.second;
                        json span = json::object();
                        span["begin"] = static_cast<long long>(out.size());
                        out += written;
                        span["end"] = static_cast<long long>(out.size());
                        span["type"] = "PERSON";
                        spans.push_back(span);
                        json sub = json::object();
                        sub["substitute"] = p.second;
                        sub["tag"] = tag_of(p.second);
                        subs.push_back(sub);
                        i += p.first.size();
                        hit = true;
                        break;
                    }
                if (!hit) out += text[i++];
            }
            json o = json::object();
            o["text"] = out;
            o["tags"] = spans;
            if (!tags) o["substitutions"] = subs;
            {
                std::lock_guard<std::mutex> lock(mock.m);
                ++mock.anonymized;
            }
            res.set_content(o.dump(), "application/json");
        });
        relay_server.Post("/v1/text/restore", [&](const httplib::Request& req, httplib::Response& res) {
            const json in = json::parse_or_null(req.body);
            const std::string text = in["text"].as_string();
            std::string out;
            json spans = json::array();
            for (size_t i = 0; i < text.size();)
            {
                bool hit = false;
                for (const auto& p : people)
                    for (const std::string& token : { tag_of(p.second), p.second })
                        if (!hit && text.compare(i, token.size(), token) == 0)
                        {
                            json span = json::object();
                            span["begin"] = static_cast<long long>(out.size());
                            out += p.first;
                            span["end"] = static_cast<long long>(out.size());
                            spans.push_back(span);
                            i += token.size();
                            hit = true;
                        }
                if (!hit) out += text[i++];
            }
            json o = json::object();
            o["text"] = out;
            o["restored"] = spans;
            res.set_content(o.dump(), "application/json");
        });
        auto event = [](const json& data) { return "data: " + data.dump() + "\n\n"; };
        auto record = [&](const httplib::Request& req) {
            std::lock_guard<std::mutex> lock(mock.m);
            mock.body = json::parse_or_null(req.body);
            mock.headers = req.headers;
            return mock.mode;
        };
        relay_server.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
            const std::string mode = record(req);
            if (mode == "unauthorized")
            {
                // A gateway that echoes the header of the authentication in its refusal.
                json refusal = json::object(), inner = json::object();
                inner["message"] = "invalid key: " + req.get_header_value("Authorization");
                refusal["error"] = inner;
                res.status = 401;
                res.set_content(refusal.dump(), "application/json");
                return;
            }
            if (mode == "credit")
            {
                res.status = 402;
                res.set_content("{\"error\": {\"message\": \"insufficient credits\"}}", "application/json");
                return;
            }
            if (mode == "whole")
            {
                res.set_content("{\"choices\": [{\"message\": {\"content\": \"Xoydoeh Nuggwdfsorn habite Qbspm.\"}, "
                    "\"finish_reason\": \"stop\"}], \"usage\": {\"prompt_tokens\": 5, \"completion_tokens\": 6}}",
                    "application/json");
                return;
            }
            if (mode == "page")
            {
                res.set_content("<html><body>Sign in</body></html>", "text/html");
                return;
            }
            std::string sse;
            for (const char* r : { "Xoydoeh vit \xC3\xA0 Qbs", "pm." })
            {
                json d = json::object(), c = json::object(), e = json::object();
                d["reasoning"] = r;
                c["delta"] = d;
                e["choices"] = json::array();
                e["choices"].push_back(c);
                sse += event(e);
            }
            for (const char* t : { "Xoydoeh Nugg", "wdfsorn habite Qbspm." })
            {
                json d = json::object(), c = json::object(), e = json::object();
                d["content"] = t;
                c["delta"] = d;
                e["choices"] = json::array();
                e["choices"].push_back(c);
                sse += event(e);
            }
            json c = json::object(), e = json::object(), u = json::object(), last = json::object();
            c["delta"] = json::object();
            c["finish_reason"] = "stop";
            e["choices"] = json::array();
            e["choices"].push_back(c);
            sse += event(e);
            u["prompt_tokens"] = 12;
            u["completion_tokens"] = 7;
            last["choices"] = json::array();
            last["usage"] = u;
            sse += event(last) + "data: [DONE]\n\n";
            res.set_content(sse, "text/event-stream");
        });
        relay_server.Post("/v1/messages", [&](const httplib::Request& req, httplib::Response& res) {
            record(req);
            // A search of the web: its query in parts, its results, then a text that cites one of them.
            if (json::parse_or_null(req.body)["tools"].is_array())
            {
                const char* const searched[] = {
                    "{\"type\": \"message_start\", \"message\": {\"usage\": {\"input_tokens\": 30}}}",
                    "{\"type\": \"content_block_start\", \"index\": 0, \"content_block\": {\"type\": "
                        "\"server_tool_use\", \"id\": \"srvtoolu_1\", \"name\": \"web_search\"}}",
                    "{\"type\": \"content_block_delta\", \"index\": 0, \"delta\": {\"type\": \"input_json_delta\", "
                        "\"partial_json\": \"{\\\"query\\\": \\\"capitale\"}}",
                    "{\"type\": \"content_block_delta\", \"index\": 0, \"delta\": {\"type\": \"input_json_delta\", "
                        "\"partial_json\": \" Italie\\\"}\"}}",
                    "{\"type\": \"content_block_stop\", \"index\": 0}",
                    "{\"type\": \"content_block_start\", \"index\": 1, \"content_block\": {\"type\": "
                        "\"web_search_tool_result\", \"tool_use_id\": \"srvtoolu_1\", \"content\": [{\"type\": "
                        "\"web_search_result\", \"title\": \"Rome\", \"url\": "
                        "\"https://fr.wikipedia.org/wiki/Rome\"}]}}",
                    "{\"type\": \"content_block_stop\", \"index\": 1}",
                    "{\"type\": \"content_block_start\", \"index\": 2, \"content_block\": {\"type\": \"text\", "
                        "\"text\": \"\"}}",
                    "{\"type\": \"content_block_delta\", \"index\": 2, \"delta\": {\"type\": \"citations_delta\", "
                        "\"citation\": {\"type\": \"web_search_result_location\", \"url\": "
                        "\"https://www.fr.wikipedia.org/wiki/Rome_(ville)\", \"title\": \"Rome\"}}}",
                    "{\"type\": \"content_block_delta\", \"index\": 2, \"delta\": {\"type\": \"text_delta\", "
                        "\"text\": \"Rome est la capitale.\"}}",
                    "{\"type\": \"content_block_stop\", \"index\": 2}",
                    "{\"type\": \"message_delta\", \"delta\": {\"stop_reason\": \"end_turn\"}, \"usage\": "
                        "{\"output_tokens\": 12, \"server_tool_use\": {\"web_search_requests\": 1}}}",
                    "{\"type\": \"message_stop\"}" };
                std::string sse;
                for (const char* e : searched)
                    sse += "event: " + json::parse_or_null(e)["type"].as_string() + "\ndata: " + e + "\n\n";
                res.set_content(sse, "text/event-stream");
                return;
            }
            const char* const events[] = {
                "{\"type\": \"message_start\", \"message\": {\"usage\": {\"input_tokens\": 20, "
                    "\"cache_read_input_tokens\": 5}}}",
                "{\"type\": \"content_block_start\", \"index\": 0, \"content_block\": {\"type\": \"thinking\"}}",
                "{\"type\": \"content_block_delta\", \"index\": 0, \"delta\": {\"type\": \"thinking_delta\", "
                    "\"thinking\": \"Let me think.\"}}",
                "{\"type\": \"content_block_delta\", \"index\": 0, \"delta\": {\"type\": \"signature_delta\", "
                    "\"signature\": \"abc\"}}",
                "{\"type\": \"content_block_stop\", \"index\": 0}",
                "{\"type\": \"content_block_delta\", \"index\": 1, \"delta\": {\"type\": \"text_delta\", "
                    "\"text\": \"Bonjour\"}}",
                "{\"type\": \"content_block_delta\", \"index\": 1, \"delta\": {\"type\": \"text_delta\", "
                    "\"text\": \" !\"}}",
                "{\"type\": \"message_delta\", \"delta\": {\"stop_reason\": \"end_turn\"}, \"usage\": "
                    "{\"output_tokens\": 9}}",
                "{\"type\": \"message_stop\"}" };
            std::string sse;
            for (const char* e : events)
                sse += "event: " + json::parse_or_null(e)["type"].as_string() + "\ndata: " + e + "\n\n";
            res.set_content(sse, "text/event-stream");
        });
        // The Responses interface of OpenAI: the events of a response, or the refusals and the ends of its modes.
        relay_server.Post("/v1/responses", [&](const httplib::Request& req, httplib::Response& res) {
            const std::string mode = record(req);
            const json in = json::parse_or_null(req.body);
            {
                std::lock_guard<std::mutex> lock(mock.m);
                ++mock.responses;
            }
            // Each event on one line, as a stream gives it.
            auto stream = [&](const std::vector<std::string>& events) {
                std::string sse;
                for (const std::string& e : events)
                {
                    const json one = json::parse_or_null(e);
                    sse += "event: " + one["type"].as_string() + "\ndata: " + one.dump() + "\n\n";
                }
                res.set_content(sse, "text/event-stream");
            };
            // An account that OpenAI did not verify: no summary of the reasoning, then no stream.
            const bool unverified = mode == "unverified";
            if (unverified && (in["reasoning"].contains("summary") || in["stream"].as_bool(false)))
            {
                const std::string param = in["reasoning"].contains("summary") ? "reasoning.summary" : "stream";
                res.status = 400;
                res.set_content("{\"error\": {\"message\": \"Your organization must be verified to use " + param
                    + ".\", \"type\": \"invalid_request_error\", \"param\": \"" + param
                    + "\", \"code\": \"unsupported_value\"}}", "application/json");
                return;
            }
            if (unverified)
            {
                res.set_content(R"({"object": "response", "status": "completed", "output": [
                    {"type": "reasoning", "summary": [{"type": "summary_text", "text": "One idea."}]},
                    {"type": "web_search_call", "status": "completed", "action": {"type": "search",
                        "queries": ["capitale Italie", "Rome"]}},
                    {"type": "message", "role": "assistant", "phase": "final_answer", "content": [
                        {"type": "output_text", "text": "Entier.", "annotations": [
                            {"type": "url_citation", "url": "https://example.org/a", "title": "A"}]}]}],
                    "usage": {"input_tokens": 7, "output_tokens": 3}})", "application/json");
                return;
            }
            if (mode == "incomplete")
            {
                // The accented letter as an escape of JSON, written outside a raw string.
                stream({ "{\"type\": \"response.output_text.delta\", \"output_index\": 0, \"content_index\": 0, "
                        "\"delta\": \"Le d\\u00e9but\"}",
                    R"({"type": "response.incomplete", "response": {"status": "incomplete", "incomplete_details":
                        {"reason": "max_output_tokens"}, "usage": {"input_tokens": 9, "output_tokens": 16}}})" });
                return;
            }
            if (mode == "unauthorized")
            {
                // The refusal of OpenAI, which quotes the first and the last characters of the key.
                res.status = 401;
                res.set_content("{\"error\": {\"message\": \"Incorrect API key provided: sk-test-****cret. You can "
                    "find your API key at https://platform.openai.com/account/api-keys.\", \"type\": "
                    "\"invalid_request_error\", \"code\": \"invalid_api_key\"}}", "application/json");
                return;
            }
            if (mode == "failed")
            {
                // An error that quotes the key, which the answer masks.
                stream({ R"({"type": "response.failed", "response": {"status": "failed", "error": {"code":
                    "server_error", "message": "The model failed for sk-test-secret."}}})" });
                return;
            }
            // A search of the web: a search, a page opened, then a text that cites two sources, one in its words.
            if (in["tools"].is_array())
            {
                stream({ R"({"type": "response.output_item.added", "output_index": 0, "item": {"type":
                        "web_search_call", "id": "ws_1", "status": "in_progress"}})",
                    R"({"type": "response.web_search_call.searching", "item_id": "ws_1", "output_index": 0})",
                    R"({"type": "response.output_item.done", "output_index": 0, "item": {"type": "web_search_call",
                        "id": "ws_1", "status": "completed", "action": {"type": "search", "query":
                        "capitale Italie"}}})",
                    R"({"type": "response.output_item.done", "output_index": 1, "item": {"type": "web_search_call",
                        "id": "ws_2", "status": "completed", "action": {"type": "open_page", "url":
                        "https://fr.wikipedia.org/wiki/Rome"}}})",
                    R"({"type": "response.output_item.added", "output_index": 2, "item": {"type": "message", "id":
                        "msg_1", "role": "assistant", "phase": "final_answer", "content": []}})",
                    R"({"type": "response.output_text.delta", "item_id": "msg_1", "output_index": 2, "content_index":
                        0, "delta": "Rome est la capitale ([fr.wikipedia.org](https://fr.wikipedia.org/wiki/Rome))."})",
                    R"({"type": "response.content_part.done", "item_id": "msg_1", "output_index": 2, "content_index":
                        0, "part": {"type": "output_text", "text":
                        "Rome est la capitale ([fr.wikipedia.org](https://fr.wikipedia.org/wiki/Rome)).",
                        "annotations": [{"type": "url_citation", "url": "https://fr.wikipedia.org/wiki/Rome",
                        "title": "Rome"}, {"type": "url_citation", "url": "https://www.governo.it/it", "title":
                        "Governo"}]}})",
                    R"({"type": "response.completed", "response": {"status": "completed", "usage": {"input_tokens":
                        40, "output_tokens": 15}}})" });
                return;
            }
            stream({ R"({"type": "response.created", "response": {"status": "in_progress"}})",
                R"({"type": "response.output_item.added", "output_index": 0, "item": {"type": "reasoning", "id":
                    "rs_1", "summary": []}})",
                R"({"type": "response.reasoning_summary_part.added", "item_id": "rs_1", "output_index": 0,
                    "summary_index": 0, "part": {"type": "summary_text", "text": ""}})",
                R"({"type": "response.reasoning_summary_text.delta", "item_id": "rs_1", "output_index": 0,
                    "summary_index": 0, "delta": "First "})",
                R"({"type": "response.reasoning_summary_text.delta", "item_id": "rs_1", "output_index": 0,
                    "summary_index": 0, "delta": "idea."})",
                R"({"type": "response.reasoning_summary_text.delta", "item_id": "rs_1", "output_index": 0,
                    "summary_index": 1, "delta": "Second idea."})",
                R"({"type": "response.output_item.added", "output_index": 1, "item": {"type": "message", "id":
                    "msg_0", "role": "assistant", "phase": "commentary", "content": []}})",
                R"({"type": "response.output_text.delta", "item_id": "msg_0", "output_index": 1, "content_index": 0,
                    "delta": "I check the facts."})",
                R"({"type": "response.output_item.added", "output_index": 2, "item": {"type": "message", "id":
                    "msg_1", "role": "assistant", "phase": "final_answer", "content": []}})",
                R"({"type": "response.output_text.delta", "item_id": "msg_1", "output_index": 2, "content_index": 0,
                    "delta": "Bon"})",
                R"({"type": "response.output_text.delta", "item_id": "msg_1", "output_index": 2, "content_index": 0,
                    "delta": "jour !"})",
                R"({"type": "response.content_part.done", "item_id": "msg_1", "output_index": 2, "content_index": 0,
                    "part": {"type": "output_text", "text": "Bonjour !", "annotations": []}})",
                R"({"type": "response.completed", "response": {"status": "completed", "usage": {"input_tokens": 21,
                    "output_tokens": 11, "input_tokens_details": {"cached_tokens": 4}, "output_tokens_details":
                    {"reasoning_tokens": 6}}}})" });
        });
        relay_server.Get("/v1/models", [&](const httplib::Request& req, httplib::Response& res) {
            if (req.get_header_value("Authorization") != "Bearer sk-test-secret")
            {
                res.status = 401;
                res.set_content("{\"error\": \"unauthorized\"}", "application/json");
                return;
            }
            res.set_content("{\"data\": [{\"id\": \"m1\"}, {\"id\": \"m2\"}]}", "application/json");
        });
        /*
            GitHub and GitHub Copilot: the device flow of the sign-in, the account and the base of a
            token, the models of the account, and its interfaces of chat completions and responses.
        */
        struct copilot_mock
        {
            std::mutex m;
            std::map<std::string, int> polls;
            std::string model, path, authorization, integration;
        } copilot;
        const std::string github_token = "gho_test_token";
        auto form_field = [](const std::string& body, const std::string& name) {
            for (size_t at = 0; at < body.size();)
            {
                const size_t end = std::min(body.find('&', at), body.size());
                const std::string pair = body.substr(at, end - at);
                if (pair.compare(0, name.size() + 1, name + "=") == 0) return pair.substr(name.size() + 1);
                at = end + 1;
            }
            return std::string();
        };
        relay_server.Post("/login/device/code", [&](const httplib::Request& req, httplib::Response& res) {
            const std::string client = form_field(req.body, "client_id");
            if (client == "Iv23unknown")
            {
                res.status = 404;
                res.set_content("{\"error\": \"Not Found\"}", "application/json");
                return;
            }
            if (client == "Iv23off")
            {
                res.set_content("{\"error\": \"device_flow_disabled\"}", "application/json");
                return;
            }
            json o = json::object();
            o["device_code"] = "dev-" + client;
            o["user_code"] = "ABCD-1234";
            o["verification_uri"] = "https://github.com/login/device";
            o["expires_in"] = 60;
            o["interval"] = 1;
            res.set_content(o.dump(), "application/json");
        });
        relay_server.Post("/login/oauth/access_token", [&](const httplib::Request& req, httplib::Response& res) {
            const std::string device = form_field(req.body, "device_code");
            const bool grant = form_field(req.body, "grant_type")
                == "urn%3Aietf%3Aparams%3Aoauth%3Agrant-type%3Adevice_code";
            int polls = 0;
            {
                std::lock_guard<std::mutex> lock(copilot.m);
                polls = ++copilot.polls[device];
            }
            json o = json::object();
            if (!grant) o["error"] = "unsupported_grant_type";
            else if (device == "dev-Iv23deny") o["error"] = "access_denied";
            else if (polls == 1) o["error"] = "authorization_pending";
            else
            {
                o["access_token"] = github_token;
                o["token_type"] = "bearer";
                o["scope"] = "";
            }
            res.set_content(o.dump(), "application/json");
        });
        relay_server.Get("/user", [&](const httplib::Request& req, httplib::Response& res) {
            if (req.get_header_value("Authorization") != "Bearer " + github_token)
            {
                res.status = 401;
                return;
            }
            res.set_content("{\"login\": \"octocat\"}", "application/json");
        });
        relay_server.Post("/graphql", [&](const httplib::Request& req, httplib::Response& res) {
            const bool ok = req.get_header_value("Authorization") == "Bearer " + github_token
                && json::parse_or_null(req.body)["query"].as_string().find("copilotEndpoints") != std::string::npos;
            res.set_content(ok ? "{\"data\": {\"viewer\": {\"copilotEndpoints\": {\"api\": "
                "\"https://api.individual.githubcopilot.com\"}}}}" : "{\"errors\": [{\"message\": \"no\"}]}",
                "application/json");
        });
        // A request of GitHub Copilot: the token as its bearer and the integration that it names.
        auto copilot_request = [&](const httplib::Request& req) {
            std::lock_guard<std::mutex> lock(copilot.m);
            copilot.path = req.path;
            copilot.model = json::parse_or_null(req.body)["model"].as_string();
            copilot.authorization = req.get_header_value("Authorization");
            copilot.integration = req.get_header_value("Copilot-Integration-Id");
            return copilot.authorization == "Bearer " + github_token && !copilot.integration.empty();
        };
        relay_server.Get("/copilot/models", [&](const httplib::Request& req, httplib::Response& res) {
            if (req.get_header_value("Authorization") != "Bearer " + github_token
                || req.get_header_value("Copilot-Integration-Id").empty())
            {
                res.status = 401;
                res.set_content("{\"error\": {\"message\": \"bad token\"}}", "application/json");
                return;
            }
            res.set_content(R"({"data": [
                {"id": "gpt-test", "name": "GPT Test", "model_picker_enabled": true, "capabilities": {"type": "chat",
                    "limits": {"max_context_window_tokens": 128000, "max_output_tokens": 16384},
                    "supports": {"vision": true, "reasoning_effort": ["low", "medium", "high"]}},
                    "supported_endpoints": ["/chat/completions", "/responses"]},
                {"id": "claude-test", "name": "Claude Test", "is_chat_default": true, "model_picker_enabled": true,
                    "capabilities": {"type": "chat", "limits": {"max_context_window_tokens": 200000,
                    "max_output_tokens": 32000}, "supports": {"vision": false}},
                    "supported_endpoints": ["/chat/completions", "/v1/messages"]},
                {"id": "resp-only", "name": "Responses Only", "model_picker_enabled": true,
                    "capabilities": {"type": "chat", "limits": {"max_output_tokens": 8000}},
                    "supported_endpoints": ["/responses"]},
                {"id": "embed-test", "capabilities": {"type": "embeddings"}},
                {"id": "hidden-test", "model_picker_enabled": false, "capabilities": {"type": "chat"}},
                {"id": "off-test", "policy": {"state": "disabled"}, "capabilities": {"type": "chat"}}]})",
                "application/json");
        });
        relay_server.Post("/copilot/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
            if (!copilot_request(req))
            {
                res.status = 401;
                return;
            }
            res.set_content("data: {\"choices\": [{\"delta\": {\"content\": \"Bonjour Copilot\"}}]}\n\n"
                "data: {\"choices\": [{\"delta\": {}, \"finish_reason\": \"stop\"}], \"usage\": "
                "{\"prompt_tokens\": 5, \"completion_tokens\": 2}}\n\ndata: [DONE]\n\n", "text/event-stream");
        });
        relay_server.Post("/copilot/responses", [&](const httplib::Request& req, httplib::Response& res) {
            if (!copilot_request(req))
            {
                res.status = 401;
                return;
            }
            res.set_content("event: response.output_text.delta\ndata: {\"type\": \"response.output_text.delta\", "
                "\"output_index\": 0, \"content_index\": 0, \"delta\": \"R\u00e9ponse\"}\n\n"
                "event: response.completed\ndata: {\"type\": \"response.completed\", \"response\": {\"status\": "
                "\"completed\", \"usage\": {\"input_tokens\": 4, \"output_tokens\": 1}}}\n\n", "text/event-stream");
        });
        /*
            Microsoft Foundry: the deployments of a resource, its chat completions and its interface
            of the messages, which the key of the resource opens in the header api-key.
        */
        struct foundry_mock
        {
            std::mutex m;
            std::string path, key, authorization, version;
            json body;
        } foundry;
        const std::string foundry_key = "foundry-test-key";
        auto foundry_request = [&](const httplib::Request& req) {
            std::lock_guard<std::mutex> lock(foundry.m);
            foundry.path = req.path;
            foundry.body = json::parse_or_null(req.body);
            foundry.key = req.get_header_value("api-key");
            foundry.authorization = req.get_header_value("Authorization");
            foundry.version = req.get_header_value("anthropic-version");
            return foundry.key == foundry_key && foundry.authorization.empty();
        };
        relay_server.Get("/openai/deployments", [&](const httplib::Request& req, httplib::Response& res) {
            if (req.get_header_value("api-key") != foundry_key || req.get_param_value("api-version") != "2022-12-01")
            {
                res.status = 401;
                // Azure names the resource in some of its messages, which the relay masks.
                res.set_content("{\"error\": {\"code\": \"401\", \"message\": \"Access denied due to invalid "
                    "subscription key or wrong API endpoint of res-1.\"}}", "application/json");
                return;
            }
            res.set_content(R"({"data": [
                {"scale_settings": {"scale_type": "standard"}, "model": "gpt-6.2-astra", "owner": "organization-owner",
                    "id": "astra-prod", "status": "succeeded", "object": "deployment"},
                {"model": "DeepSeek-R2", "id": "deepseek", "status": "succeeded", "object": "deployment"},
                {"model": "claude-sonnet-5-5", "id": "sonnet", "status": "succeeded", "object": "deployment"},
                {"model": "text-embedding-3-large", "id": "embeddings", "status": "succeeded", "object": "deployment"},
                {"model": "gpt-6-sol", "id": "sol-next", "status": "creating", "object": "deployment"},
                {"model": "gpt-5.3-codex", "id": "coder", "status": "succeeded", "object": "deployment"},
                {"model": "gpt-5.4-pro", "id": "pro", "status": "succeeded", "object": "deployment"},
                {"model": "gpt-4.1-2025-04-14.ft-0123abcd", "id": "tuned", "status": "succeeded",
                    "object": "deployment"},
                {"model": "DeepSeek-V4-Pro", "id": "v4", "status": "succeeded", "object": "deployment"},
                {"model": "mistral-large-4-latest", "id": "large", "status": "succeeded", "object": "deployment"},
                {"model": "mistral-medium-3-5", "id": "medium", "status": "succeeded", "object": "deployment"}],
                "object": "list"})", "application/json");
        });
        relay_server.Post("/openai/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
            if (!foundry_request(req))
            {
                res.status = 401;
                res.set_content("{\"error\": {\"code\": \"401\", \"message\": \"Access denied\"}}", "application/json");
                return;
            }
            // Azure gives first the results of the filters of the prompt, without a choice.
            res.set_content("data: {\"choices\": [], \"prompt_filter_results\": [{\"prompt_index\": 0, "
                "\"content_filter_results\": {}}]}\n\n"
                "data: {\"choices\": [{\"index\": 0, \"delta\": {\"content\": \"Bonjour Foundry\"}}]}\n\n"
                "data: {\"choices\": [{\"index\": 0, \"delta\": {}, \"finish_reason\": \"stop\"}]}\n\n"
                "data: {\"choices\": [], \"usage\": {\"prompt_tokens\": 7, \"completion_tokens\": 3}}\n\n"
                "data: [DONE]\n\n", "text/event-stream");
        });
        relay_server.Post("/anthropic/v1/messages", [&](const httplib::Request& req, httplib::Response& res) {
            if (!foundry_request(req) || req.get_header_value("anthropic-version").empty())
            {
                res.status = 401;
                res.set_content("{\"error\": {\"code\": \"401\", \"message\": \"Access denied\"}}", "application/json");
                return;
            }
            const char* const events[] = {
                "{\"type\": \"message_start\", \"message\": {\"usage\": {\"input_tokens\": 9}}}",
                "{\"type\": \"content_block_start\", \"index\": 0, \"content_block\": {\"type\": \"text\", "
                    "\"text\": \"\"}}",
                "{\"type\": \"content_block_delta\", \"index\": 0, \"delta\": {\"type\": \"text_delta\", "
                    "\"text\": \"Bonjour Claude\"}}",
                "{\"type\": \"content_block_stop\", \"index\": 0}",
                "{\"type\": \"message_delta\", \"delta\": {\"stop_reason\": \"end_turn\"}, \"usage\": "
                    "{\"output_tokens\": 4}}",
                "{\"type\": \"message_stop\"}" };
            std::string sse;
            for (const char* e : events)
                sse += "event: " + json::parse_or_null(e)["type"].as_string() + "\ndata: " + e + "\n\n";
            res.set_content(sse, "text/event-stream");
        });
        const int relay_port = port + 7;
        const bool relay_listening = relay_server.bind_to_port("127.0.0.1", relay_port);
        std::thread relay_listener([&]() { if (relay_listening) relay_server.listen_after_bind(); });
        const std::string origin = "http://127.0.0.1:" + std::to_string(relay_port);
        check(relay_listening, "the server of the relay listens on the port " + std::to_string(relay_port));
        albireo::pseudalis_client::endpoint_for_tests(origin);
        albireo::relay_origin_for_tests("chatgpt", origin);
        albireo::relay_origin_for_tests("claude", origin);
        albireo::relay_origin_for_tests("ollama", origin);
        albireo::relay_origin_for_tests("copilot", origin + "/copilot");
        albireo::relay_origin_for_tests("github", origin);
        albireo::relay_origin_for_tests("foundry", origin);

        // The memory of the pseudonymization: a text served again without Pseudalis, its values forgotten.
        {
            albireo::pseudalis_client client;
            albireo::pseudonym_memory::limits limits;
            limits.values = 3;
            limits.max_idle = 100;
            albireo::pseudonym_memory memory(limits);
            memory.set_time_for_tests(1000);
            std::map<std::string, std::string> found;
            std::string out, error;
            const bool first = memory.protect("Jean Dupont habite Paris.", false, client, nullptr, out, found, error);
            const int calls = mock.anonymized;
            std::map<std::string, std::string> again;
            std::string out2;
            const bool second = memory.protect("Jean Dupont habite Paris.", false, client, nullptr, out2, again, error);
            check(first && out == "Xoydoeh Nuggwdfsorn habite Qbspm." && found["Xoydoeh Nuggwdfsorn"] == "Jean Dupont"
                && found["Qbspm"] == "Paris" && second && out2 == out && again == found && mock.anonymized == calls,
                "a text is protected once, its substitutes known with their values, and served again from memory ("
                + out + ", " + error + ")");
            memory.protect("Marie Curie habite Lyon.", false, client, nullptr, out, found, error);
            const bool bounded = memory.stats()["values"].as_int() == 3;
            memory.protect("Jean Dupont habite Paris.", false, client, nullptr, out, found, error);
            const bool again_asked = mock.anonymized == calls + 2;
            memory.set_time_for_tests(1000 + 200);
            const bool idle = memory.stats()["values"].as_int() == 0 && memory.stats()["texts"].as_int() == 0;
            check(bounded && again_asked && idle, "the memory keeps its bounds, protects again a text whose values "
                "went, and forgets what stays unused");
        }

        // The relay with each provider.
        struct answer
        {
            std::mutex m;
            std::condition_variable cv;
            std::string content, reasoning, done, error;
            bool finished = false;
        };
        std::mutex settings_m;
        albireo::host_settings hs;
        int described = 0;
        albireo::relay_service relay(
            [&]() {
                std::lock_guard<std::mutex> lock(settings_m);
                return hs;
            },
            [&](const std::string&, const std::atomic<bool>&, std::string& description, std::string&) {
                ++described;
                description = "Une photo de Jean Dupont devant la tour Eiffel.";
                return true;
            },
            // The token of a sign-in to GitHub Copilot, kept as the service keeps it.
            [&](const std::string& token, const std::string& account, const std::string& base,
                const std::string& client) {
                std::lock_guard<std::mutex> lock(settings_m);
                albireo::relay_profile& p = hs.relay.saved["copilot"];
                p.secret = token;
                p.user = account;
                p.url = base;
                p.client_id = client;
                return true;
            },
            // The default model of the account, which the profiles of its token without a model take.
            [&](const std::string& token, const std::string& model) {
                std::lock_guard<std::mutex> lock(settings_m);
                auto settle = [&](albireo::relay_profile& p) {
                    if (p.secret == token && (p.model.empty() || p.model == "auto")) p.model = model;
                };
                if (hs.relay.provider == "copilot") settle(hs.relay);
                const auto saved = hs.relay.saved.find("copilot");
                if (saved != hs.relay.saved.end()) settle(saved->second);
            });
        auto ask = [&](const json& request, std::shared_ptr<answer>& a, int& status, std::string& code) {
            a = std::make_shared<answer>();
            const std::shared_ptr<answer> target = a;
            uint64_t id = 0;
            std::string error;
            if (!relay.submit(request, [target](int kind, const std::string& data) {
                    std::lock_guard<std::mutex> lock(target->m);
                    if (kind == ALBIREO_EVENT_CONTENT) target->content += data;
                    if (kind == ALBIREO_EVENT_REASONING) target->reasoning += data;
                    if (kind == ALBIREO_EVENT_DONE) target->done = data;
                    if (kind == ALBIREO_EVENT_ERROR) target->error = data;
                    if (kind == ALBIREO_EVENT_DONE || kind == ALBIREO_EVENT_ERROR)
                    {
                        target->finished = true;
                        target->cv.notify_all();
                    }
                }, id, error, status, code))
                return false;
            std::unique_lock<std::mutex> lock(a->m);
            return a->cv.wait_for(lock, std::chrono::seconds(30), [&]() { return a->finished; });
        };
        auto set_relay = [&](const std::function<void(albireo::relay_settings&)>& change) {
            std::lock_guard<std::mutex> lock(settings_m);
            hs.relay = albireo::relay_settings();
            hs.relay.enabled = true;
            change(hs.relay);
        };
        const json picture = json::parse_or_null("{\"type\": \"image_url\", \"image_url\": {\"url\": "
            "\"data:image/png;base64,iVBORw0KGgoAAAANSUhEUg==\"}}");

        // An engine of the interface of OpenAI, the texts pseudonymized, the image described here.
        set_relay([&](albireo::relay_settings& r) {
            r.provider = "openai";
            r.url = origin + "/v1/";
            r.model = "local-test";
            r.secret = "sk-test-secret";
            r.pseudonymize = true;
        });
        json request = json::object();
        request["model"] = albireo::relay_model_id;
        request["stream"] = true;
        request["messages"] = json::parse_or_null("[{\"role\": \"system\", \"content\": \"Tu aides Jean Dupont.\"}, "
            "{\"role\": \"user\", \"content\": [{\"type\": \"text\", \"text\": "
            "\"O\u00f9 habite Jean Dupont, Paris ?\"}]}]");
        request["messages"].at(1)["content"].push_back(picture);
        request["stop"] = "\nJean Dupont:";
        request["temperature"] = "Jean Dupont";
        request["top_p"] = 0.9;
        std::shared_ptr<answer> a;
        int status = 0;
        std::string code;
        bool answered = ask(request, a, status, code);
        std::string sent;
        std::string authorization;
        {
            std::lock_guard<std::mutex> lock(mock.m);
            sent = mock.body.dump();
            const auto h = mock.headers.find("Authorization");
            authorization = h == mock.headers.end() ? std::string() : h->second;
        }
        check(answered && a->error.empty() && a->content == "Jean Dupont habite Paris."
            && a->reasoning == "Jean vit \xC3\xA0 Paris."
            && json::parse_or_null(a->done)["usage"]["prompt_tokens"].as_int() == 12,
            "the answer of an engine of the interface of OpenAI streams back with its values (" + a->content + " | "
            + a->reasoning + " | " + a->error + ")");
        check(sent.find("Jean") == std::string::npos && sent.find("Paris") == std::string::npos
            && sent.find("\"stop\"") == std::string::npos && sent.find("\"temperature\"") == std::string::npos
            && sent.find("\"top_p\":0.9") != std::string::npos
            && sent.find("Xoydoeh Nuggwdfsorn") != std::string::npos
            && sent.find("image_url") == std::string::npos && sent.find("[Picture 1, described") != std::string::npos
            && described == 1 && authorization == "Bearer sk-test-secret" && sent.find("sk-test") == std::string::npos,
            "the texts, the description of the image and no stop sequence leave pseudonymized, the sampling as "
            "numbers alone, the key in its header alone");
        ask(request, a, status, code);
        check(described == 1 && a->content == "Jean Dupont habite Paris.", "the description of an image serves again");

        // A refused key: the error names neither the key nor the address.
        {
            std::lock_guard<std::mutex> lock(mock.m);
            mock.mode = "unauthorized";
        }
        answered = ask(request, a, status, code);
        check(answered && json::parse_or_null(a->error)["code"].as_string() == "relay_refused"
            && a->error.find("refuses the key") != std::string::npos && a->error.find("sk-test") == std::string::npos
            && a->error.find("127.0.0.1") == std::string::npos, "a refused key ends the answer with its reason, the "
            "key that the engine echoes masked (" + a->error + ")");
        // An answer sent whole despite the stream, then a web page in place of an answer.
        {
            std::lock_guard<std::mutex> lock(mock.m);
            mock.mode = "whole";
        }
        const bool whole = ask(request, a, status, code) && a->content == "Jean Dupont habite Paris."
            && json::parse_or_null(a->done)["usage"]["completion_tokens"].as_int() == 6;
        {
            std::lock_guard<std::mutex> lock(mock.m);
            mock.mode = "page";
        }
        const bool page = ask(request, a, status, code)
            && json::parse_or_null(a->error)["code"].as_string() == "relay_failed";
        check(whole && page, "an answer sent whole comes back with its values, a web page ends the answer with an "
            "error");
        {
            std::lock_guard<std::mutex> lock(mock.m);
            mock.mode = "ok";
        }
        albireo::relay_settings tested = hs.relay;
        const json listed = relay.test(tested);
        tested.secret = "wrong";
        const json refused_test = relay.test(tested);
        check(listed["ok"].as_bool(false) && listed["models"].size() == 2 && !refused_test["ok"].as_bool(true),
            "the test of the relay lists the models of the engine, and fails with a wrong key");

        // An account without credit, then the substitutes left in the answer, a check of what left.
        {
            std::lock_guard<std::mutex> lock(mock.m);
            mock.mode = "credit";
        }
        const bool credit = ask(request, a, status, code)
            && json::parse_or_null(a->error)["message"].as_string().find("no credit left") != std::string::npos
            && a->error.find("insufficient credits") != std::string::npos;
        {
            std::lock_guard<std::mutex> lock(mock.m);
            mock.mode = "ok";
        }
        set_relay([&](albireo::relay_settings& r) {
            r.provider = "openai";
            r.url = origin + "/v1/";
            r.model = "local-test";
            r.secret = "sk-test-secret";
            r.pseudonymize = true;
            r.keep_substitutes = true;
        });
        const bool kept = ask(request, a, status, code) && a->content == "Xoydoeh Nuggwdfsorn habite Qbspm."
            && a->reasoning == "Xoydoeh vit \xC3\xA0 Qbspm."
            && albireo::relay_description(hs.relay)["keep_substitutes"].as_bool(false);
        check(credit && kept, "an account without credit ends the answer with its reason, and the check of what "
            "left keeps the substitutes in the answer (" + a->content + ")");

        // An address without /v1, which the relay completes, one with the path of an operation, and their failures.
        set_relay([&](albireo::relay_settings& r) {
            r.provider = "openai";
            r.url = origin;
            r.model = "local-test";
            r.secret = "sk-test-secret";
        });
        json plain = json::object();
        plain["model"] = albireo::relay_model_id;
        plain["stream"] = true;
        plain["messages"] = json::parse_or_null("[{\"role\": \"user\", \"content\": \"Bonjour\"}]");
        const bool completed = ask(plain, a, status, code) && a->error.empty()
            && a->content == "Xoydoeh Nuggwdfsorn habite Qbspm.";
        albireo::relay_settings bare = hs.relay;
        const json found = relay.test(bare);
        bare.url = origin + "/v1/chat/completions";
        const json pasted = relay.test(bare);
        bare.url = origin + "/nothing";
        const json nowhere = relay.test(bare);
        bare.url = origin + "/v1";
        bare.secret = "wrong";
        const json refused_key = relay.test(bare);
        check(completed && found["ok"].as_bool(false) && found["url"].as_string() == origin + "/v1"
            && pasted["ok"].as_bool(false) && pasted["url"].as_string() == origin + "/v1"
            && !nowhere["ok"].as_bool(true) && nowhere["code"].as_string() == "relay_http_address"
            && nowhere["args"]["s"].as_string() == "404" && refused_key["code"].as_string() == "relay_http_key"
            && refused_key["args"]["s"].as_string() == "401" && refused_key["detail"].as_string() == "unauthorized"
            && !refused_key.contains("url"),
            "an address without /v1 or with the path of an operation reaches the interface at /v1, and the failures "
            "of the test give their code, their status and the message of the engine (" + nowhere.dump() + ")");
        // A user, a query or a fragment beside the host is refused; an engine out of reach is named by its code.
        bare.url = "http://evil.example?.localhost/v1";
        const json hidden = relay.test(bare);
        bare.url = "http://user@127.0.0.1:" + std::to_string(relay_port) + "/v1";
        const json with_user = relay.test(bare);
        bare.url = "http://127.0.0.1:1/v1";
        const json closed = relay.test(bare);
        check(hidden["code"].as_string() == "relay_address" && with_user["code"].as_string() == "relay_address"
            && albireo::valid_relay_url("http://gpu_box.lan:8000/v1") && albireo::valid_relay_url("http://[::1]:8080")
            && !albireo::valid_relay_url("http://host:70000/v1") && !albireo::valid_relay_url("http://host#x/v1")
            && closed["code"].as_string() == "relay_unreachable",
            "an address whose host carries a user, a query or a fragment is refused, and an engine out of reach gives "
            "its code (" + closed.dump() + ")");

        // Claude: the system apart, the reasoning summarized with its effort, no temperature, the image as is.
        set_relay([&](albireo::relay_settings& r) {
            r.provider = "claude";
            r.model = "claude-opus-5-5";
            r.secret = key;
        });
        json claude = json::object();
        claude["model"] = albireo::relay_model_id;
        claude["temperature"] = 0.7;
        claude["reasoning_effort"] = "high";
        claude["messages"] = json::parse_or_null("[{\"role\": \"system\", \"content\": \"Be brief.\"}, "
            "{\"role\": \"user\", \"content\": [{\"type\": \"text\", \"text\": \"Hello\"}]}]");
        claude["messages"].at(1)["content"].push_back(picture);
        answered = ask(claude, a, status, code);
        json body;
        std::string api_key;
        {
            std::lock_guard<std::mutex> lock(mock.m);
            body = mock.body;
            const auto h = mock.headers.find("x-api-key");
            api_key = h == mock.headers.end() ? std::string() : h->second;
        }
        const json done = json::parse_or_null(a->done);
        check(answered && a->content == "Bonjour !" && a->reasoning == "Let me think."
            && done["usage"]["prompt_tokens"].as_int() == 25 && done["usage"]["completion_tokens"].as_int() == 9
            && done["finish_reason"].as_string() == "stop", "the answer of Claude streams back with its reasoning and "
            "its usage (" + a->content + " | " + a->error + ")");
        check(body["system"].as_string() == "Be brief." && body["thinking"]["type"].as_string() == "adaptive"
            && body["thinking"]["display"].as_string() == "summarized"
            && body["output_config"]["effort"].as_string() == "high" && !body.contains("temperature")
            && static_cast<const json&>(body)["messages"][0]["content"][1]["source"]["media_type"].as_string()
                == "image/png"
            && body["max_tokens"].as_int() == 64000 && api_key == key,
            "the request of Claude has its system, its reasoning, its effort, its image and 64000 tokens of answer "
            "without a bound of the request, no temperature, the key in x-api-key");

        // The search of the web of Claude: its tool, its query with the reasoning, its source after the text.
        json searching = claude;
        searching["web_search"] = true;
        answered = ask(searching, a, status, code);
        {
            std::lock_guard<std::mutex> lock(mock.m);
            body = mock.body;
        }
        const json searched_done = json::parse_or_null(a->done);
        const json tool = static_cast<const json&>(body)["tools"][0];
        const std::string searched_text = a->content + " | " + a->reasoning;
        const bool searched = answered && tool["type"].as_string() == "web_search_20250305"
            && tool["max_uses"].as_int() == 5
            && a->content
                == "Rome est la capitale. ([fr.wikipedia.org](https://www.fr.wikipedia.org/wiki/Rome_%28ville%29))"
            && a->reasoning.find("web_search: capitale Italie") != std::string::npos
            && searched_done["usage"]["web_search_requests"].as_int() == 1;
        {
            std::lock_guard<std::mutex> lock(settings_m);
            hs.web_access = false;
        }
        const bool web_off = !ask(searching, a, status, code) && status == 403 && code == "web_access_off";
        {
            std::lock_guard<std::mutex> lock(settings_m);
            hs.web_access = true;
        }
        // Pseudalis replaces the names before they leave: the searches would look for its substitutes.
        set_relay([&](albireo::relay_settings& r) {
            r.provider = "claude";
            r.model = "claude-opus-5-5";
            r.secret = key;
            r.pseudonymize = true;
        });
        const bool pseudonymized = !ask(searching, a, status, code) && status == 400
            && code == "web_search_pseudonymized";
        check(searched && web_off && pseudonymized, "Claude searches the web when the request asks for it, its query "
            "shown with the reasoning and its source as a link after the text, and the web access turned off or the "
            "pseudonymization of the relay refuses it (" + searched_text + ")");

        /*
            ChatGPT, the Responses interface of OpenAI: the system in its role, the earlier answer as a
            final answer, the image as a data URL, the effort and the summary of the reasoning, the bound
            of the answer, no sampling, no copy kept; the summary and the commentary come as the reasoning.
        */
        set_relay([&](albireo::relay_settings& r) {
            r.provider = "chatgpt";
            r.model = "gpt-6.2-astra";
            r.secret = "sk-test-secret";
        });
        json chatgpt = json::object();
        chatgpt["model"] = albireo::relay_model_id;
        chatgpt["temperature"] = 0.7;
        chatgpt["top_p"] = 0.9;
        chatgpt["stop"] = "END";
        chatgpt["max_tokens"] = 4;
        chatgpt["reasoning_effort"] = "high";
        chatgpt["messages"] = json::parse_or_null("[{\"role\": \"system\", \"content\": \"Be brief.\"}, "
            "{\"role\": \"user\", \"content\": \"Hi\"}, {\"role\": \"assistant\", \"content\": \"Hello.\"}, "
            "{\"role\": \"user\", \"content\": [{\"type\": \"text\", \"text\": \"Hello again\"}]}]");
        chatgpt["messages"].at(3)["content"].push_back(picture);
        int asked_before = 0;
        {
            std::lock_guard<std::mutex> lock(mock.m);
            asked_before = mock.responses;
        }
        answered = ask(chatgpt, a, status, code);
        std::string bearer;
        int asked_after = 0;
        {
            std::lock_guard<std::mutex> lock(mock.m);
            body = mock.body;
            const auto h = mock.headers.find("Authorization");
            bearer = h == mock.headers.end() ? std::string() : h->second;
            asked_after = mock.responses;
        }
        const json chatgpt_done = json::parse_or_null(a->done);
        check(answered && a->error.empty() && a->content == "Bonjour !"
            && a->reasoning == "First idea.\n\nSecond idea.\n\nI check the facts."
            && chatgpt_done["usage"]["prompt_tokens"].as_int() == 21
            && chatgpt_done["usage"]["completion_tokens"].as_int() == 11
            && chatgpt_done["usage"]["cached_tokens"].as_int() == 4
            && chatgpt_done["finish_reason"].as_string() == "stop" && asked_after == asked_before + 1,
            "the answer of ChatGPT streams back, the summary of its reasoning and its commentary as the reasoning, "
            "with its usage (" + a->content + " | " + a->reasoning + " | " + a->error + ")");
        {
            const json& sent_body = body;
            const json& input = sent_body["input"];
            check(sent_body["model"].as_string() == "gpt-6.2-astra" && input.size() == 4
                && input[0]["role"].as_string() == "system" && input[0]["content"].as_string() == "Be brief."
                && input[1]["content"][0]["type"].as_string() == "input_text"
                && input[2]["role"].as_string() == "assistant" && input[2]["content"].as_string() == "Hello."
                && input[2]["phase"].as_string() == "final_answer"
                && input[3]["content"][0]["text"].as_string() == "Hello again"
                && input[3]["content"][1]["type"].as_string() == "input_image"
                && input[3]["content"][1]["image_url"].as_string().compare(0, 22, "data:image/png;base64,") == 0
                && sent_body["reasoning"]["effort"].as_string() == "high"
                && sent_body["reasoning"]["summary"].as_string() == "auto"
                && sent_body["store"].is_bool() && !sent_body["store"].as_bool(true)
                && sent_body["stream"].as_bool(false) && sent_body["max_output_tokens"].as_int() == 16
                && !sent_body.contains("temperature") && !sent_body.contains("top_p") && !sent_body.contains("stop")
                && !sent_body.contains("tools") && !sent_body.contains("messages")
                && bearer == "Bearer sk-test-secret",
                "the request of ChatGPT has its roles, its image, its effort, the summary of its reasoning and its "
                "bound of 16 tokens at least, no sampling, no copy kept, the key in its header (" + body.dump() + ")");
        }

        // The search of the web of ChatGPT: its tool, its query with the reasoning, the source its text does not name.
        json chatgpt_search = chatgpt;
        chatgpt_search["web_search"] = true;
        chatgpt_search["reasoning_effort"] = "none";
        answered = ask(chatgpt_search, a, status, code);
        {
            std::lock_guard<std::mutex> lock(mock.m);
            body = mock.body;
        }
        {
            const json& sent_body = body;
            const json found_done = json::parse_or_null(a->done);
            check(answered && sent_body["tools"][0]["type"].as_string() == "web_search"
                && sent_body["max_tool_calls"].as_int() == 10 && !sent_body["reasoning"].contains("effort")
                && a->content == "Rome est la capitale ([fr.wikipedia.org](https://fr.wikipedia.org/wiki/Rome))."
                    " ([governo.it](https://www.governo.it/it))"
                && a->reasoning == "\nweb_search: capitale Italie\n"
                && found_done["usage"]["web_search_requests"].as_int() == 1,
                "ChatGPT searches the web when the request asks for it, its query shown with the reasoning, the "
                "sources of its text as links, those its words name already left as they are, and a level of effort "
                "its model does not take left out (" + a->content + " | " + a->reasoning + " | " + a->error + ")");
        }
        // A model that takes the level none receives it, without the summary of a reasoning it does not make.
        set_relay([&](albireo::relay_settings& r) {
            r.provider = "chatgpt";
            r.model = "gpt-6.1-terra";
            r.secret = "sk-test-secret";
        });
        chatgpt_search.erase("web_search");
        answered = ask(chatgpt_search, a, status, code);
        {
            std::lock_guard<std::mutex> lock(mock.m);
            body = mock.body;
        }
        {
            const json& sent_body = body;
            check(answered && sent_body["reasoning"]["effort"].as_string() == "none"
                && !sent_body["reasoning"].contains("summary") && sent_body["model"].as_string() == "gpt-6.1-terra",
                "a model of OpenAI that takes the level none receives it without the summary of the reasoning");
        }
        // An answer cut at its bound, then one that fails with an error that quotes the key.
        {
            std::lock_guard<std::mutex> lock(mock.m);
            mock.mode = "incomplete";
        }
        const bool cut = ask(chatgpt, a, status, code) && a->content == "Le d\xC3\xA9" "but"
            && json::parse_or_null(a->done)["finish_reason"].as_string() == "length"
            && json::parse_or_null(a->done)["usage"]["completion_tokens"].as_int() == 16;
        {
            std::lock_guard<std::mutex> lock(mock.m);
            mock.mode = "failed";
        }
        const bool failed = ask(chatgpt, a, status, code)
            && json::parse_or_null(a->error)["code"].as_string() == "relay_failed"
            && a->error.find("The model failed") != std::string::npos && a->error.find("sk-test") == std::string::npos;
        const std::string failed_text = a->error;
        {
            std::lock_guard<std::mutex> lock(mock.m);
            mock.mode = "unauthorized";
        }
        const bool key_refused = ask(chatgpt, a, status, code)
            && json::parse_or_null(a->error)["code"].as_string() == "relay_refused"
            && a->error.find("Incorrect API key provided: ********.") != std::string::npos
            && a->error.find("cret") == std::string::npos && a->error.find("sk-test") == std::string::npos;
        check(cut && failed && key_refused, "an answer of ChatGPT cut at its bound ends as length, one that fails ends "
            "with its error, and a refused key with its reason, the key they quote masked, whole or in part ("
            + failed_text + " | " + a->error + ")");
        /*
            An account that OpenAI did not verify: the request goes again without the summary of the
            reasoning, then without the stream, the answer is read whole, and the next request of the
            key leaves both out at once.
        */
        {
            std::lock_guard<std::mutex> lock(mock.m);
            mock.mode = "unverified";
            asked_before = mock.responses;
        }
        const bool retried = ask(chatgpt, a, status, code) && a->error.empty()
            && a->content == "Entier. ([example.org](https://example.org/a))"
            && a->reasoning == "One idea.\nweb_search: capitale Italie\n\nweb_search: Rome\n"
            && json::parse_or_null(a->done)["usage"]["prompt_tokens"].as_int() == 7
            && json::parse_or_null(a->done)["usage"]["web_search_requests"].as_int() == 1;
        const std::string retried_text = a->content + " | " + a->reasoning + " | " + a->error;
        int asked_first = 0;
        {
            std::lock_guard<std::mutex> lock(mock.m);
            asked_first = mock.responses - asked_before;
            asked_before = mock.responses;
        }
        const bool remembered = ask(chatgpt, a, status, code) && a->content.compare(0, 7, "Entier.") == 0;
        {
            std::lock_guard<std::mutex> lock(mock.m);
            asked_after = mock.responses - asked_before;
            body = mock.body;
            mock.mode = "ok";
        }
        {
            const json& sent_body = body;
            check(retried && asked_first == 3 && remembered && asked_after == 1
                && !sent_body["reasoning"].contains("summary") && sent_body["stream"].is_bool()
                && !sent_body["stream"].as_bool(true),
                "a request that OpenAI refuses for the summary of its reasoning, then for its stream, goes again "
                "without them and is read whole, as the next request of the key is at once (" + retried_text + ", "
                + std::to_string(asked_first) + " and " + std::to_string(asked_after) + " requests)");
        }
        // The catalog and the test of the provider, which needs the Internet.
        {
            const json catalog = albireo::relay_catalog();
            const json& listed_providers = catalog["providers"];
            std::string order;
            for (const json& p : listed_providers.elements()) order += p["id"].as_string() + " ";
            albireo::relay_settings openai_itself = hs.relay;
            const json reached = relay.test(openai_itself);
            const json described_relay = albireo::relay_description(openai_itself);
            std::string offline_why;
            check(order == "openai chatgpt claude ollama copilot foundry " && listed_providers[1]["models"].size() == 5
                && listed_providers[4]["models"].size() == 0 && listed_providers[4]["application"].is_bool()
                && listed_providers[5]["models"].size() == 0 && listed_providers[5]["url"].as_string().empty()
                && listed_providers[5]["auths"].size() == 1 && !albireo::relay_provider_searches("foundry")
                && listed_providers[1]["models"][0]["id"].as_string() == "gpt-6.2-astra"
                && listed_providers[1]["models"][0]["efforts"].size() == 5
                && listed_providers[1]["models"][2]["efforts"][0].as_string() == "none"
                && listed_providers[1]["auths"].size() == 1 && albireo::known_relay_models("chatgpt").size() == 5
                && albireo::relay_provider_searches("chatgpt") && albireo::relay_provider_searches("claude")
                && !albireo::relay_provider_searches("ollama") && !albireo::relay_provider_searches("openai")
                && reached["ok"].as_bool(false) && reached["models"].size() == 2
                && described_relay["provider_name"].as_string() == "OpenAI"
                && described_relay["context"].as_int() == 922000 && described_relay["max_output"].as_int() == 128000
                && described_relay["images"].as_bool(false)
                && !albireo::relay_offline_ready(openai_itself, offline_why)
                && offline_why.find("needs the Internet") != std::string::npos,
                "the catalog lists the six providers and the five models of OpenAI with their traits, the test of "
                "its key lists its models, and the offline mode refuses it (" + order + reached.dump() + ")");
        }

        // Ollama: the reasoning of a model that turns it on or off, the image as is.
        set_relay([&](albireo::relay_settings& r) {
            r.provider = "ollama";
            r.model = "gemma4:31b";
            r.secret = "sk-test-secret";
        });
        json ollama = request;
        ollama["reasoning"] = false;
        answered = ask(ollama, a, status, code);
        {
            std::lock_guard<std::mutex> lock(mock.m);
            body = mock.body;
        }
        check(answered && body["reasoning_effort"].as_string() == "none" && body["model"].as_string() == "gemma4:31b"
            && body.dump().find("image_url") != std::string::npos
            && body.dump().find("Jean Dupont") != std::string::npos,
            "Ollama receives the reasoning turned off and the image itself without pseudonymization");
        json ollama_web = ollama;
        ollama_web["web_search"] = true;
        check(!ask(ollama_web, a, status, code) && status == 400 && code == "web_search_not_supported",
            "the search of the web of the relay takes the providers whose models search the web themselves");

        // The refusals before any request.
        json tools = request;
        tools["tools"] = json::parse_or_null("[{\"type\": \"function\"}]");
        const bool no_tools = !ask(tools, a, status, code) && status == 400 && code == "tools_not_supported";
        {
            std::lock_guard<std::mutex> lock(settings_m);
            hs.offline = true;
        }
        const bool offline = !ask(request, a, status, code) && status == 503 && code == "offline";
        set_relay([&](albireo::relay_settings& r) {
            r.provider = "claude";
            r.model = "claude-opus-5-5";
        });
        const bool no_key = !ask(request, a, status, code) && status == 404 && code == "relay_unavailable";
        check(no_tools && offline && no_key, "the relay refuses the tools, the offline mode and a missing key");

        /*
            Offline, an engine of this computer answers, reached directly whatever the cancellation
            of the downloads, which the offline mode holds, Pseudalis included; the providers of the
            Internet and a public address are refused before any connection.
        */
        albireo::http_cancel_all("offline mode");
        {
            // The names of the offline relay resolve whatever the cancellation of the downloads.
            std::vector<std::string> local_addresses, download_addresses;
            std::string local_error, download_error;
            const bool local = albireo::http_resolve_local("localhost", local_addresses, local_error);
            const bool download = albireo::http_resolve("localhost", download_addresses, download_error);
            check(local && !local_addresses.empty() && !download,
                "offline, the names of the relay resolve while the downloads are cancelled (" + local_error + " | "
                + download_error + ")");
        }
        set_relay([&](albireo::relay_settings& r) {
            r.provider = "openai";
            r.url = origin + "/v1";
            r.model = "local-test";
            r.secret = "sk-test-secret";
            r.pseudonymize = true;
        });
        const bool local = ask(request, a, status, code) && a->error.empty()
            && a->content == "Jean Dupont habite Paris.";
        const std::string local_error = a ? a->error : std::string();
        std::string why;
        albireo::relay_settings remote = hs.relay;
        remote.url = "http://93.184.215.14/v1";
        const bool remote_refused = !albireo::relay_offline_ready(remote, why)
            && why.find("neither") != std::string::npos;
        const json remote_test = relay.test(remote);
        remote.url = "http://[2606:4700:4700::1111]/v1";
        const bool remote6_refused = !albireo::relay_offline_ready(remote, why);
        albireo::relay_settings loopback6 = hs.relay;
        loopback6.url = "http://[::1]:8080/v1";
        albireo::relay_settings cloud = hs.relay;
        cloud.provider = "claude";
        cloud.model = "claude-opus-5-5";
        cloud.secret = key;
        const bool cloud_refused = !albireo::relay_offline_ready(cloud, why)
            && why.find("Internet") != std::string::npos;
        const json cloud_test = relay.test(cloud);
        albireo::relay_settings named = hs.relay;
        named.url = "http://localhost:" + std::to_string(relay_port) + "/v1";
        const json named_test = relay.test(named);
        /*
            A name of the local network leads the request to the address checked, a name the
            resolver of the system does not know here; a name with a public address among its
            own is refused.
        */
        albireo::relay_name_for_tests("engine.albireo-test", { "127.0.0.1" });
        albireo::relay_name_for_tests("mixed.albireo-test", { "10.0.0.5", "93.184.215.14" });
        albireo::relay_settings pinned = hs.relay;
        pinned.url = "http://Engine.Albireo-Test:" + std::to_string(relay_port) + "/v1";
        const json pinned_test = relay.test(pinned);
        albireo::relay_settings mixed = hs.relay;
        mixed.url = "http://mixed.albireo-test:" + std::to_string(relay_port) + "/v1";
        const json mixed_test = relay.test(mixed);
        albireo::relay_name_for_tests("engine.albireo-test", {});
        albireo::relay_name_for_tests("mixed.albireo-test", {});
        // A name under .localhost reaches 127.0.0.1 whatever the resolver; the local network alone stays in reach.
        albireo::relay_settings dotted = hs.relay;
        dotted.url = "http://engine.localhost:" + std::to_string(relay_port) + "/v1";
        const json dotted_test = relay.test(dotted);
        albireo::relay_settings nearby = hs.relay;
        nearby.url = "http://100.64.1.1:8080/v1";
        const bool shared_refused = !albireo::relay_offline_ready(nearby, why);
        nearby.url = "http://[64:ff9b:1::1]:8080/v1";
        const bool translated_refused = !albireo::relay_offline_ready(nearby, why);
        nearby.url = "http://192.168.1.20:8080/v1";
        const bool lan_ready = albireo::relay_offline_ready(nearby, why);
        nearby.url = "http://[fd00::1]:8080/v1";
        const bool unique_local_ready = albireo::relay_offline_ready(nearby, why);
        check(pinned_test["ok"].as_bool(false) && mixed_test["code"].as_string() == "relay_offline_remote"
            && dotted_test["ok"].as_bool(false) && shared_refused && translated_refused && lan_ready
            && unique_local_ready,
            "offline, a name of the local network leads the request to the address checked, a name under .localhost "
            "to 127.0.0.1, and the addresses outside the local network are refused (" + pinned_test.dump() + " | "
            + mixed_test.dump() + " | " + dotted_test.dump() + ")");
        albireo::http_restore();
        check(local && remote_refused && remote6_refused && remote_test["code"].as_string() == "relay_offline_remote"
            && albireo::relay_offline_ready(loopback6, why) && cloud_refused
            && cloud_test["code"].as_string() == "relay_offline" && named_test["ok"].as_bool(false),
            "offline, the relay answers through an engine of this computer and Pseudalis whatever the cancellation of "
            "the downloads, and refuses the providers of the Internet and a public address before any connection ("
            + local_error + " | " + named_test.dump() + ")");
        bool leaked = false;
        for (const auto& line : albireo::log_file::instance().recent())
            leaked = leaked || line.find("sk-test") != std::string::npos || line.find(key) != std::string::npos
                || line.find("Jean Dupont") != std::string::npos;
        check(!leaked, "the log names no key and no value of the discussions");

        // GitHub Copilot: the sign-in through the device flow of GitHub, without and with an application.
        {
            {
                std::lock_guard<std::mutex> lock(settings_m);
                hs.offline = false;
            }
            const json none = relay.copilot_sign_in("");
            const bool no_application = std::strlen(ALBIREO_GITHUB_CLIENT_ID) > 0
                || none["code"].as_string() == "copilot_no_application";
            const json unknown = relay.copilot_sign_in("Iv23unknown");
            const json off = relay.copilot_sign_in("Iv23off");
            const json started = relay.copilot_sign_in("Iv23test");
            json state;
            for (int i = 0; i < 100; ++i)
            {
                state = relay.copilot_sign_in_state();
                if (state["state"].as_string() != "waiting") break;
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            albireo::relay_profile kept_profile;
            {
                std::lock_guard<std::mutex> lock(settings_m);
                kept_profile = hs.relay.saved["copilot"];
            }
            check(no_application && unknown["code"].as_string() == "copilot_application"
                && off["code"].as_string() == "copilot_device_flow" && started["ok"].as_bool(false)
                && started["user_code"].as_string() == "ABCD-1234"
                && started["verification_uri"].as_string() == "https://github.com/login/device"
                && started.dump().find("dev-") == std::string::npos,
                "the sign-in to GitHub Copilot starts with an application that GitHub knows, its code to type at an "
                "address of GitHub, the code of the device kept by the service (" + started.dump() + ")");
            check(state["state"].as_string() == "done" && state["user"].as_string() == "octocat"
                && state.dump().find(github_token) == std::string::npos && kept_profile.secret == github_token
                && kept_profile.user == "octocat" && kept_profile.url == "https://api.individual.githubcopilot.com"
                && kept_profile.client_id == "Iv23test" && kept_profile.model == "claude-test",
                "the token of the sign-in goes to the settings with its account and its base, never to its state, "
                "and the profile takes the default model of the account (" + state.dump() + " | "
                + kept_profile.model + ")");
            const json denied_start = relay.copilot_sign_in("Iv23deny");
            json denied;
            for (int i = 0; i < 100; ++i)
            {
                denied = relay.copilot_sign_in_state();
                if (denied["state"].as_string() != "waiting") break;
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            relay.copilot_cancel_sign_in();
            check(denied_start["ok"].as_bool(false) && denied["state"].as_string() == "denied"
                && denied["code"].as_string() == "copilot_denied"
                && relay.copilot_sign_in_state()["state"].as_string() == "idle",
                "a sign-in refused on GitHub ends with its refusal (" + denied.dump() + ")");

            // The models of the account, those of chat that its picker offers, and the account of the token.
            albireo::relay_settings listing;
            listing.provider = "copilot";
            listing.secret = github_token;
            listing.model = "gpt-test";
            const json listed = relay.test(listing);
            const json& details = listed["details"];
            bool traits = details.size() == 3;
            for (const json& d : details.elements())
            {
                const std::string id = d["id"].as_string();
                if (id == "gpt-test")
                    traits = traits && d["images"].as_bool(false) && d["efforts"].size() == 3
                        && d["endpoint"].as_string() == "/chat/completions" && d["context"].as_int(0) == 128000;
                if (id == "claude-test") traits = traits && d["default"].as_bool(false) && !d["images"].as_bool(true);
                if (id == "resp-only") traits = traits && d["endpoint"].as_string() == "/responses";
            }
            albireo::relay_settings wrong = listing;
            wrong.secret = "gho_wrong";
            const json refused_token = relay.test(wrong);
            check(listed["ok"].as_bool(false) && listed["models"].size() == 3 && traits
                && listed["user"].as_string() == "octocat"
                && refused_token["code"].as_string() == "copilot_token_refused",
                "the list of the models of GitHub Copilot keeps the models of chat of the account with their traits, "
                "its default one marked, and a token refused says so (" + listed.dump() + ")");
            // The relay with the token refused waits for a new sign-in; the token of the sign-in is ready.
            albireo::relay_settings refused_relay = wrong;
            refused_relay.enabled = true;
            albireo::relay_settings signed_relay = listing;
            signed_relay.enabled = true;
            const json refused_state = albireo::relay_description(refused_relay);
            const json signed_state = albireo::relay_description(signed_relay);
            check(!refused_state["ready"].as_bool(true)
                && refused_state["reason_code"].as_string() == "copilot_token_refused"
                && signed_state["ready"].as_bool(false) && !signed_state.contains("reason_code"),
                "a token that GitHub Copilot refuses leaves the relay waiting for a new sign-in, which another token "
                "ends (" + refused_state.dump() + ")");

            /*
                "auto", which the versions before 1.1.2 wrote in place of a model: the default model of
                the account, through its chat completions, which the settings then take; a model of
                responses alone.
            */
            set_relay([&](albireo::relay_settings& r) {
                r.provider = "copilot";
                r.model = "auto";
                r.secret = github_token;
            });
            json question = json::object();
            question["model"] = albireo::relay_model_id;
            question["stream"] = true;
            question["messages"] = json::parse_or_null("[{\"role\": \"user\", \"content\": \"Bonjour\"}]");
            std::shared_ptr<answer> automatic, responses;
            int s1 = 0, s2 = 0;
            std::string c1, c2;
            const bool auto_answered = ask(question, automatic, s1, c1);
            std::string auto_model, auto_path, integration, settled;
            {
                std::lock_guard<std::mutex> lock(copilot.m);
                auto_model = copilot.model;
                auto_path = copilot.path;
                integration = copilot.integration;
            }
            {
                std::lock_guard<std::mutex> lock(settings_m);
                settled = hs.relay.model;
            }
            set_relay([&](albireo::relay_settings& r) {
                r.provider = "copilot";
                r.model = "resp-only";
                r.secret = github_token;
            });
            const bool responses_answered = ask(question, responses, s2, c2);
            std::string responses_path;
            {
                std::lock_guard<std::mutex> lock(copilot.m);
                responses_path = copilot.path;
            }
            check(auto_answered && automatic->content == "Bonjour Copilot" && automatic->error.empty()
                && auto_model == "claude-test" && auto_path == "/copilot/chat/completions"
                && integration == "copilot-developer-cli" && settled == "claude-test",
                "\"auto\" of the earlier versions sends a question to the default model of the account of GitHub "
                "Copilot, which the settings then take, the token as its bearer and the integration named ("
                + automatic->error + " | " + settled + ")");
            check(responses_answered && responses->content == "R\u00e9ponse" && responses_path == "/copilot/responses",
                "a model of GitHub Copilot served by its responses alone goes there (" + responses->error + ")");
            const json description = albireo::relay_description(hs.relay);
            check(description["provider_name"].as_string() == "GitHub Copilot"
                && description["model"].as_string() == "resp-only",
                "the state of the relay names GitHub Copilot and its model");

            // An answer whose token GitHub Copilot refuses names the refusal, and the relay then waits for a sign-in.
            set_relay([&](albireo::relay_settings& r) {
                r.provider = "copilot";
                r.model = "gpt-test";
                r.secret = "gho_revoked";
            });
            std::shared_ptr<answer> revoked;
            int s3 = 0;
            std::string c3;
            const bool revoked_ended = ask(question, revoked, s3, c3);
            albireo::relay_settings revoked_settings;
            {
                std::lock_guard<std::mutex> lock(settings_m);
                revoked_settings = hs.relay;
            }
            const json waiting = albireo::relay_description(revoked_settings);
            check(revoked_ended && json::parse_or_null(revoked->error)["code"].as_string() == "copilot_token_refused"
                && !waiting["ready"].as_bool(true) && waiting["reason_code"].as_string() == "copilot_token_refused",
                "an answer whose token GitHub Copilot refuses names the refusal, and the relay waits for a new "
                "sign-in (" + revoked->error + ")");
        }

        // Microsoft Foundry: the deployments of a resource, its chat completions and its messages.
        {
            // The hosts of Azure of a resource lead to its two interfaces; a gateway keeps its own root.
            albireo::relay_origin_for_tests("foundry", "");
            albireo::relay_settings azure;
            azure.provider = "foundry";
            azure.url = "https://Res-1.services.ai.azure.com/api/projects/proj?api-version=v1";
            const std::string chat_base = albireo::relay_base_url(azure);
            const std::string messages_base = albireo::foundry_messages_url(azure);
            azure.url = "https://gateway.example.com/foundry/openai/v1/";
            const std::string gateway = albireo::relay_base_url(azure);
            albireo::relay_origin_for_tests("foundry", origin);
            check(chat_base == "https://res-1.openai.azure.com/openai/v1"
                && messages_base == "https://res-1.services.ai.azure.com/anthropic/v1"
                && gateway == "https://gateway.example.com/foundry/openai/v1"
                && albireo::valid_foundry_url("https://res-1.openai.azure.com/openai/deployments/x?api-version=v1")
                && !albireo::valid_foundry_url("http://res-1.openai.azure.com"),
                "an endpoint of a resource of Microsoft Foundry leads to its chat completions and to its messages ("
                + chat_base + ", " + messages_base + ", " + gateway + ")");

            // The deployments of the resource: those of chat that are ready, with the traits of the models known.
            albireo::relay_settings resource;
            resource.provider = "foundry";
            resource.url = "https://res-1.openai.azure.com";
            resource.secret = foundry_key;
            resource.context = 64000;
            const json deployments = relay.test(resource);
            std::string names;
            for (const auto& id : deployments["models"].elements()) names += id.as_string() + " ";
            auto deployment = [&](const std::string& id) {
                for (const auto& d : deployments["details"].elements())
                    if (d["id"].as_string() == id) return d;
                return json();
            };
            const json astra = deployment("astra-prod"), deepseek = deployment("deepseek");
            const json sonnet = deployment("sonnet"), tuned = deployment("tuned"), v4 = deployment("v4");
            const json large = deployment("large"), medium = deployment("medium");
            check(deployments["ok"].as_bool(false) && names == "astra-prod deepseek sonnet tuned v4 large medium "
                && astra["deployed"].as_string() == "gpt-6.2-astra" && astra["known"].as_bool(false)
                && astra["name"].as_string() == "GPT-6.2 Astra" && astra["context"].as_int(0) == 922000
                && astra["efforts"].size() == 5 && deepseek["known"].is_bool() && !deepseek["known"].as_bool(true)
                && deepseek["context"].as_int(0) == 64000 && deepseek["thinking"].as_string() == "none"
                && sonnet["known"].as_bool(false) && sonnet["name"].as_string() == "Claude Sonnet 5.5"
                && tuned["known"].as_bool(false) && tuned["name"].as_string() == "GPT-4.1"
                && tuned["thinking"].as_string() == "none" && tuned["max_output"].as_int(0) == 32768
                && v4["known"].as_bool(false) && v4["name"].as_string() == "DeepSeek V4 Pro"
                && v4["thinking"].as_string() == "always" && v4["efforts"].size() == 0,
                "the deployments of models of chat of a resource of Microsoft Foundry come with the traits of the "
                "models known, a model fine-tuned with those of its base, without the models that the responses "
                "serve alone (" + deployments.dump().substr(0, 400) + ")");
            check(large["known"].as_bool(false) && large["name"].as_string() == "Mistral Large 4"
                && large["thinking"].as_string() == "always" && large["efforts"].size() == 3
                && large["efforts"][0].as_string() == "low" && large["default_effort"].as_string() == "high"
                && large["context"].as_int(0) == 1000000 && large["max_output"].as_int(0) == 384000
                && large["images"].as_bool(false) && medium["known"].as_bool(false)
                && medium["name"].as_string() == "Mistral Medium 3.5" && medium["thinking"].as_string() == "toggle"
                && medium["efforts"].size() == 0,
                "Mistral Large 4 deployed under its name of the catalog of Foundry always reasons at low, medium or "
                "high, high by default, and Mistral Medium 3.5 has its reasoning turned on or off (" + large.dump()
                + " | " + medium.dump() + ")");
            albireo::relay_settings wrong = resource;
            // check_secrets: test value
            wrong.secret = "wrong-foundry-key";
            const json refusal = relay.test(wrong);
            albireo::relay_settings elsewhere = resource;
            elsewhere.url = "http://res-1.openai.azure.com";
            const json in_clear = relay.test(elsewhere);
            check(!refusal["ok"].as_bool(true) && refusal["code"].as_string() == "relay_http_key"
                && refusal.dump().find("wrong-foundry-key") == std::string::npos
                && refusal.dump().find("res-1") == std::string::npos
                && in_clear["code"].as_string() == "foundry_address",
                "a key that the resource refuses is named so, without the key nor the resource, and an address in "
                "clear is refused (" + refusal.dump() + " | " + in_clear.dump() + ")");

            // What the fake resource received last: the path, the body and the headers of the request.
            struct foundry_seen
            {
                std::string path, key, authorization, version;
                json body;
            };
            auto seen = [&]() {
                std::lock_guard<std::mutex> lock(foundry.m);
                foundry_seen s;
                s.path = foundry.path;
                s.key = foundry.key;
                s.authorization = foundry.authorization;
                s.version = foundry.version;
                s.body = foundry.body;
                return s;
            };

            // A deployment of a model of OpenAI: its chat completions, its level of effort, no sampling.
            set_relay([&](albireo::relay_settings& r) {
                r.provider = "foundry";
                r.url = "https://res-1.openai.azure.com";
                r.model = "astra-prod";
                r.secret = foundry_key;
            });
            json question = json::object();
            question["model"] = albireo::relay_model_id;
            question["stream"] = true;
            question["messages"] = json::parse_or_null("[{\"role\": \"user\", \"content\": \"Bonjour\"}]");
            question["reasoning_effort"] = "xhigh";
            question["temperature"] = 0.5;
            question["max_tokens"] = 900;
            std::shared_ptr<answer> chat, plain, claude;
            int s1 = 0, s2 = 0, s3 = 0;
            std::string c1, c2, c3;
            const bool chat_answered = ask(question, chat, s1, c1);
            const foundry_seen chat_seen = seen();
            const json& sent = chat_seen.body;
            check(chat_answered && chat->content == "Bonjour Foundry" && chat->error.empty()
                && chat_seen.path == "/openai/v1/chat/completions" && sent["model"].as_string() == "astra-prod"
                && sent["reasoning_effort"].as_string() == "xhigh" && !sent.contains("temperature")
                && !sent.contains("max_tokens") && sent["max_completion_tokens"].as_int(0) == 900
                && chat_seen.key == foundry_key && chat_seen.authorization.empty(),
                "a question goes to the chat completions of the deployment, the key in api-key, with the level of "
                "effort of its model and without the sampling a model that reasons refuses (" + chat->error + " | "
                + sent.dump().substr(0, 300) + ")");

            // A deployment of a model the relay does not know: the traits of the settings, the sampling given.
            set_relay([&](albireo::relay_settings& r) {
                r.provider = "foundry";
                r.url = "https://res-1.openai.azure.com";
                r.model = "deepseek";
                r.secret = foundry_key;
            });
            const bool plain_answered = ask(question, plain, s2, c2);
            const foundry_seen plain_seen = seen();
            const json& given = plain_seen.body;
            check(plain_answered && plain->content == "Bonjour Foundry" && given["model"].as_string() == "deepseek"
                && given["temperature"].as_double(0) == 0.5 && given["max_tokens"].as_int(0) == 900
                && !given.contains("reasoning_effort"),
                "a deployment of another model takes the traits of the settings and the sampling of the request ("
                + plain->error + " | " + given.dump().substr(0, 300) + ")");

            // A model of another publisher that reasons keeps the sampling and max_tokens of the request.
            set_relay([&](albireo::relay_settings& r) {
                r.provider = "foundry";
                r.url = "https://res-1.openai.azure.com";
                r.model = "v4";
                r.secret = foundry_key;
            });
            std::shared_ptr<answer> partner;
            int s4 = 0;
            std::string c4;
            const bool partner_answered = ask(question, partner, s4, c4);
            const foundry_seen partner_seen = seen();
            const json& kept = partner_seen.body;
            check(partner_answered && partner->content == "Bonjour Foundry" && kept["model"].as_string() == "v4"
                && kept["temperature"].as_double(0) == 0.5 && kept["max_tokens"].as_int(0) == 900
                && !kept.contains("max_completion_tokens") && !kept.contains("reasoning_effort"),
                "a deployment of a model of another publisher that reasons keeps the sampling of the request ("
                + partner->error + " | " + kept.dump().substr(0, 300) + ")");

            /*
                The levels of the models of Mistral: Mistral Large 4 takes the level of the request,
                its own default without one, and its lowest level, low, for a request that turns the
                reasoning off; Mistral Medium 3.5 reasons at high when the reasoning is on, and takes
                none when it is off.
            */
            auto mistral = [&](const std::string& deployed, const char* effort, int reasoning) {
                set_relay([&](albireo::relay_settings& r) {
                    r.provider = "foundry";
                    r.url = "https://res-1.openai.azure.com";
                    r.model = deployed;
                    r.secret = foundry_key;
                });
                json q = json::object();
                q["model"] = albireo::relay_model_id;
                q["stream"] = true;
                q["messages"] = json::parse_or_null("[{\"role\": \"user\", \"content\": \"Bonjour\"}]");
                q["temperature"] = 0.7;
                if (effort) q["reasoning_effort"] = effort;
                if (reasoning >= 0) q["reasoning"] = reasoning == 1;
                std::shared_ptr<answer> m;
                int s = 0;
                std::string c;
                const bool ok = ask(q, m, s, c) && m->content == "Bonjour Foundry";
                const json sent_body = seen().body;
                return ok ? sent_body : json();
            };
            const json large_low = mistral("large", nullptr, 0), large_medium = mistral("large", "medium", 0);
            const json large_default = mistral("large", nullptr, -1), large_on = mistral("large", nullptr, 1);
            const json medium_off = mistral("medium", nullptr, 0), medium_on = mistral("medium", nullptr, 1);
            const json medium_default = mistral("medium", nullptr, -1);
            check(large_low["reasoning_effort"].as_string() == "low" && large_low["model"].as_string() == "large"
                && large_low["temperature"].as_double(0) == 0.7
                && large_medium["reasoning_effort"].as_string() == "medium"
                && large_default.is_object() && !large_default.contains("reasoning_effort")
                && large_on.is_object() && !large_on.contains("reasoning_effort")
                && medium_off["reasoning_effort"].as_string() == "none"
                && medium_on["reasoning_effort"].as_string() == "high"
                && medium_default.is_object() && !medium_default.contains("reasoning_effort"),
                "Mistral Large 4 takes the level of the request, its own default, and low when the reasoning is "
                "turned off; Mistral Medium 3.5 reasons at high or takes none (" + large_low.dump().substr(0, 200)
                + " | " + medium_off.dump().substr(0, 200) + ")");

            // A deployment of a model of Anthropic: the interface of the messages of the resource.
            set_relay([&](albireo::relay_settings& r) {
                r.provider = "foundry";
                r.url = "https://res-1.openai.azure.com";
                r.model = "sonnet";
                r.secret = foundry_key;
            });
            const bool claude_answered = ask(question, claude, s3, c3);
            const foundry_seen claude_seen = seen();
            albireo::relay_settings shown;
            {
                std::lock_guard<std::mutex> lock(settings_m);
                shown = hs.relay;
            }
            const json description = albireo::relay_description(shown);
            check(claude_answered && claude->content == "Bonjour Claude" && claude->error.empty()
                && claude_seen.path == "/anthropic/v1/messages" && claude_seen.body["model"].as_string() == "sonnet"
                && claude_seen.key == foundry_key && claude_seen.version == "2023-06-01"
                && description["provider_name"].as_string() == "Foundry AI"
                && description["model"].as_string() == "sonnet"
                && description["name"].as_string() == "Claude Sonnet 5.5" && description["efforts"].size() == 5,
                "a deployment of a model of Anthropic answers through the messages of the resource, and the state of "
                "the relay names it with the traits of its model (" + claude->error + " | " + description.dump() + ")");

            // A deployment named after its model, before any list, and an address that is not one of a resource.
            albireo::relay_settings named;
            named.provider = "foundry";
            named.enabled = true;
            named.url = "https://res-2.openai.azure.com";
            named.model = "GPT-6.1-Terra";
            named.secret = "another-key";
            albireo::relay_model terra;
            std::string why;
            const bool terra_known = albireo::relay_model_of(named, terra) && terra.name == "GPT-6.1 Terra"
                && terra.id == "GPT-6.1-Terra" && terra.efforts.size() == 6;
            named.url = "http://res-2.openai.azure.com";
            check(terra_known && !albireo::relay_ready(named, why) && why == "the relay has no valid address",
                "a deployment named after a model known takes its traits, and an address in clear is refused ("
                + why + ")");

            // The key of a resource never goes to another endpoint.
            albireo::relay_settings stored;
            stored.provider = "foundry";
            stored.url = "https://res-1.openai.azure.com";
            stored.model = "astra-prod";
            stored.secret = foundry_key;
            json moved = json::object();
            moved["url"] = "https://other.openai.azure.com";
            moved["secret"] = albireo::relay_secret_mask;
            json same = json::object();
            same["model"] = "deepseek";
            same["auth"] = "basic";
            same["secret"] = albireo::relay_secret_mask;
            albireo::relay_settings out_moved, out_same;
            const bool refused_elsewhere = !stored.merge(moved, out_moved);
            check(refused_elsewhere && stored.merge(same, out_same) && out_same.secret == foundry_key
                && out_same.auth == "key" && out_same.model == "deepseek",
                "the key of a resource of Microsoft Foundry stays with its endpoint, a key alone");
        }
        relay.stop();
        albireo::pseudalis_client::endpoint_for_tests("");
        // The state of Pseudalis names by a code why it is not reached, whether this computer holds it or not.
        {
            albireo::pseudalis_client client;
            const json s = client.status();
            const std::string code = s["code"].as_string();
            const bool coherent = s["found"].as_bool(false) ? code.empty() && s["reason"].as_string().empty()
                : (code == "not_installed" || code == "no_authority" || code == "unprotected" || code == "failed")
                    && !s["reason"].as_string().empty();
            check(coherent, "the state of Pseudalis names by a code why it is not reached (" + s.dump() + ")");
        }
        albireo::relay_origin_for_tests("chatgpt", "");
        albireo::relay_origin_for_tests("claude", "");
        albireo::relay_origin_for_tests("ollama", "");
        albireo::relay_origin_for_tests("copilot", "");
        albireo::relay_origin_for_tests("github", "");
        albireo::relay_origin_for_tests("foundry", "");
        relay_server.stop();
        relay_listener.join();
    }

    /*
        The storage the browsers keep for the web application, which the uninstaller deletes (common/browser_storage.h):
        the names of the origins, the profiles of an account, the ports marked by the storage of a profile, the
        folders of the origins, and their deletion through no link.
    */
    {
        namespace bs = albireo::browser_storage;
        using albireo::join_path;
        check(bs::chromium_identifier("localhost", 8443) == "https_localhost_8443"
            && bs::chromium_identifier("[::1]", 8443) == "https_[__1]_8443"
            && bs::chromium_identifier("127.0.0.1", 443) == "https_127.0.0.1_0"
            && bs::origin_address("localhost", 8443) == "https://localhost:8443/"
            && bs::origin_address("[::1]", 443) == "https://[::1]/",
            "the names Chromium gives to the storage of the origins of the application");
        check(bs::firefox_folder("localhost", 8443) == "https+++localhost+8443"
            && bs::firefox_folder("[::1]", 9443) == "https+++[++1]+9443" && bs::firefox_folder("127.0.0.1", 443)
            == "https+++127.0.0.1", "the folders Firefox gives to the origins of the application");
        check(bs::firefox_database_part("albireo") == "aolebri" && bs::firefox_database_part("html5test") == "httsmelt5"
            && bs::firefox_database_part("pushapi") == "piupsah" && bs::firefox_database_part("wawc") == "wcaw"
            && bs::firefox_database_part("a b").empty(), "the part of the name of a database Firefox gives its file");
        check(bs::parse_ports("8443, 9443,x,0,70000,8443") == std::set<int>({ 8443, 9443 })
            && bs::add_port("8443", 9443) == "8443,9443" && bs::add_port("8443,9443", 8443) == "8443,9443"
            && bs::add_port("", 8443) == "8443" && bs::add_port("8443", 0) == "8443", "the list of the ports served");
        std::string folder_host;
        int folder_port = 0;
        const bool container = bs::parse_firefox_folder("https+++localhost+8443^userContextId=2", folder_host,
            folder_port) && folder_host == "localhost" && folder_port == 8443;
        const bool default_port = bs::parse_firefox_folder("https+++[++1]", folder_host, folder_port)
            && folder_host == "[::1]" && folder_port == 443;
        check(container && default_port
            && !bs::parse_firefox_folder("https+++localhost.example+8443", folder_host, folder_port)
            && !bs::parse_firefox_folder("http+++localhost+8443", folder_host, folder_port)
            && !bs::parse_firefox_folder("https+++localhost+844300", folder_host, folder_port),
            "the folders of the local origins of Firefox, a container included, and no other");
        check(bs::indexed_ports(std::string("\x0a\x0c" "albireo-copy" "\x12\x17" "https://localhost:9443/")
            + "https://127.0.0.1/x https://localhost.example:1/ https://[::1]:7000/ https://localhost:80")
            == std::set<int>({ 443, 7000, 9443 }), "the ports of the local origins that an index of Chromium names");

        // An account: Edge and two profiles of Firefox, one of them out of the folder of Firefox.
        const std::string home = join_path(work, "account");
        const std::string local = join_path(join_path(home, "AppData"), "Local");
        const std::string roaming = join_path(join_path(home, "AppData"), "Roaming");
        const std::string edge = join_path(join_path(join_path(join_path(local, "Microsoft"), "Edge"), "User Data"),
            "Default");
        const std::string idb = join_path(edge, "IndexedDB");
        const std::string caches = join_path(join_path(edge, "Service Worker"), "CacheStorage");
        auto put = [](const std::string& path, const std::string& text) {
            albireo::make_dirs(albireo::parent_path(path));
            write_text(path, text);
        };
        put(join_path(join_path(idb, "https_localhost_8443.indexeddb.leveldb"), "000003.log"), "records");
        put(join_path(join_path(join_path(idb, "https_localhost_8443.indexeddb.blob"), "1"), "00"), "image");
        put(join_path(join_path(idb, "https_127.0.0.1_9555.indexeddb.leveldb"), "CURRENT"), "records");
        put(join_path(join_path(idb, "https_example.com_0.indexeddb.leveldb"), "CURRENT"), "other site");
        put(join_path(join_path(idb, "https_localhost_84430.indexeddb.leveldb"), "CURRENT"), "other port");
        // The cache storage of https://localhost:8443, named by the digest of its identifier, without its index.
        put(join_path(join_path(caches, "ab48f2bb9620dded33d72793d13dbc5cd8c6a87e"), "entry"), "copy");
        put(join_path(join_path(caches, "aaaa"), "index.txt"), std::string("\x0a\x0c" "albireo-copy" "\x12")
            + "https://127.0.0.1:9555/");
        put(join_path(join_path(caches, "bbbb"), "index.txt"), "https://example.com/ albireo-copy");
        albireo::make_dirs(join_path(join_path(join_path(local, "Google"), "Chrome"), "User Data"));
        const std::string firefox = join_path(join_path(roaming, "Mozilla"), "Firefox");
        const std::string ff = join_path(join_path(firefox, "Profiles"), "abc.default");
        const std::string other_ff = join_path(work, "elsewhere.profile");
        put(join_path(firefox, "profiles.ini"), "[Install1]\r\nDefault=Profiles/abc.default\r\n\r\n[Profile0]\r\n"
            "Name=default\r\nIsRelative=1\r\nPath=Profiles/abc.default\r\n\r\n[Profile1]\r\nName=other\r\n"
            "IsRelative=0\r\nPath=" + other_ff + "\r\n");
        const std::string ff_default = join_path(join_path(ff, "storage"), "default");
        put(join_path(join_path(join_path(ff_default, "https+++localhost+8443"), "idb"), "3561208386aolebri.sqlite"),
            "records");
        put(join_path(join_path(join_path(ff_default, "https+++localhost+8443^userContextId=1"), "ls"), "data.sqlite"),
            "values");
        put(join_path(join_path(join_path(ff_default, "https+++localhost+7777"), "idb"), "3561208386aolebri.sqlite"),
            "records");
        put(join_path(join_path(join_path(ff_default, "https+++localhost+6666"), "idb"), "1234567abc.sqlite"), "other");
        put(join_path(join_path(join_path(ff_default, "https+++example.com"), "idb"), "1x.sqlite"), "other site");
        const std::string other_cache = join_path(join_path(join_path(join_path(join_path(other_ff, "storage"),
            "default"), "https+++127.0.0.1+5555"), "cache"), "caches.sqlite");
        put(other_cache, std::string("SQLite") + std::string("a\0l\0b\0i\0r\0e\0o\0-\0c\0o\0p\0y\0", 24));

        const std::vector<bs::profile> profiles = bs::find_profiles(local, roaming);
        bool edge_found = false, ff_found = false, other_found = false;
        for (const auto& p : profiles)
        {
            edge_found = edge_found || (p.folder == edge && !p.firefox && p.browser == "Microsoft Edge");
            ff_found = ff_found || (p.folder == ff && p.firefox && p.browser == "Mozilla Firefox");
            other_found = other_found || (p.folder == other_ff && p.firefox);
        }
        check(profiles.size() == 3 && edge_found && ff_found && other_found,
            "the profiles of an account: Edge, and Firefox by its folder Profiles and by profiles.ini ("
            + std::to_string(profiles.size()) + ")");
        std::set<int> edge_marks, ff_marks, other_marks;
        for (const auto& p : profiles)
        {
            if (p.folder == edge) edge_marks = bs::marked_ports(p);
            if (p.folder == ff) ff_marks = bs::marked_ports(p);
            if (p.folder == other_ff) other_marks = bs::marked_ports(p);
        }
        check(edge_marks == std::set<int>({ 9555 }) && ff_marks == std::set<int>({ 7777, 8443 })
            && other_marks == std::set<int>({ 5555 }),
            "the ports whose storage holds the copy or the database of the application, profile by profile");
        size_t found = 0, removed = 0;
        for (const auto& p : profiles)
        {
            std::set<int> ports = { 8443 };
            for (int m : bs::marked_ports(p)) ports.insert(m);
            // A profile outside the folder of the account is reached from its own folder.
            const std::string base = p.folder == other_ff ? other_ff : home;
            for (const auto& path : bs::find_storage(p, ports))
            {
                ++found;
                if (albireo::remove_tree_link_free(path, base, p.folder) == albireo::tree_removal::removed) ++removed;
            }
        }
        const bool kept_others = albireo::dir_exists(join_path(idb, "https_example.com_0.indexeddb.leveldb"))
            && albireo::dir_exists(join_path(idb, "https_localhost_84430.indexeddb.leveldb"))
            && albireo::dir_exists(join_path(caches, "bbbb")) && albireo::dir_exists(join_path(ff_default,
            "https+++example.com")) && albireo::dir_exists(join_path(ff_default, "https+++localhost+6666"));
        const bool gone = !albireo::dir_exists(join_path(idb, "https_localhost_8443.indexeddb.leveldb"))
            && !albireo::dir_exists(join_path(idb, "https_localhost_8443.indexeddb.blob"))
            && !albireo::dir_exists(join_path(idb, "https_127.0.0.1_9555.indexeddb.leveldb"))
            && !albireo::dir_exists(join_path(caches, "ab48f2bb9620dded33d72793d13dbc5cd8c6a87e"))
            && !albireo::dir_exists(join_path(caches, "aaaa"))
            && !albireo::dir_exists(join_path(ff_default, "https+++localhost+8443"))
            && !albireo::dir_exists(join_path(ff_default, "https+++localhost+8443^userContextId=1"))
            && !albireo::dir_exists(join_path(ff_default, "https+++localhost+7777"))
            && !albireo::file_exists(other_cache);
        size_t aside = 0;
        for (const auto& p : profiles)
            for (const auto& name : albireo::list_dir(p.folder)) aside += name.find(".removed-") != std::string::npos;
        check(found == 9 && removed == 9 && gone && kept_others && aside == 0,
            "the storage of the origins of the application leaves every profile, that of the other sites stays ("
            + std::to_string(removed) + " of " + std::to_string(found) + ")");
        check(albireo::remove_tree_link_free(join_path(idb, "https_localhost_8443.indexeddb.leveldb"), home, edge)
            == albireo::tree_removal::absent, "a folder already deleted is absent");
#if defined(_WIN32)
        // A folder of which a program holds a file open stays whole, whatever the sharing of that file.
        for (const DWORD share : { static_cast<DWORD>(FILE_SHARE_READ),
                 static_cast<DWORD>(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE) })
        {
            const std::string open_folder = join_path(idb, "https_localhost_8443.indexeddb.leveldb");
            put(join_path(open_folder, "000007.log"), "records");
            put(join_path(open_folder, "LOCK"), "lock");
            const HANDLE held_open = CreateFileW(albireo::widen(join_path(open_folder, "000007.log")).c_str(),
                GENERIC_READ, share, nullptr, OPEN_EXISTING, 0, nullptr);
            const albireo::tree_removal while_open = albireo::remove_tree_link_free(open_folder, home, edge);
            const bool whole = albireo::file_exists(join_path(open_folder, "LOCK"))
                && albireo::file_exists(join_path(open_folder, "000007.log"));
            if (held_open != INVALID_HANDLE_VALUE) CloseHandle(held_open);
            const albireo::tree_removal after = albireo::remove_tree_link_free(open_folder, home, edge);
            check(held_open != INVALID_HANDLE_VALUE && while_open == albireo::tree_removal::busy && whole
                && after == albireo::tree_removal::removed && !albireo::dir_exists(open_folder),
                "a folder of which a program holds a file open (sharing " + std::to_string(share)
                + ") stays whole, then leaves once the file is closed");
        }
#endif
#if !defined(_WIN32)
        // Links inside the storage go alone; a link on the way from the folder of the account leaves everything.
        const std::string victim = join_path(work, "victim");
        put(join_path(victim, "keep.txt"), "kept");
        const std::string held = join_path(idb, "https_localhost_8443.indexeddb.leveldb");
        put(join_path(held, "000005.ldb"), "records");
        make_symlink(victim, join_path(held, "linked"));
        make_symlink(join_path(victim, "keep.txt"), join_path(held, "file-link"));
        const albireo::tree_removal inner = albireo::remove_tree_link_free(held, home, edge);
        const std::string swapped = join_path(idb, "https_localhost_9443.indexeddb.leveldb");
        make_symlink(victim, swapped);
        const albireo::tree_removal itself = albireo::remove_tree_link_free(swapped, home, edge);
        const std::string real_edge = join_path(work, "edge-elsewhere");
        const std::string real_current = join_path(join_path(join_path(real_edge, "IndexedDB"),
            "https_localhost_8443.indexeddb.leveldb"), "CURRENT");
        put(real_current, "records");
        const std::string via = join_path(join_path(local, "Microsoft"), "Edge Beta");
        make_symlink(real_edge, via);
        const albireo::tree_removal through = albireo::remove_tree_link_free(join_path(join_path(via, "IndexedDB"),
            "https_localhost_8443.indexeddb.leveldb"), home, via);
        check(inner == albireo::tree_removal::removed && itself == albireo::tree_removal::removed
            && through == albireo::tree_removal::failed && !albireo::dir_exists(held) && !albireo::is_link(swapped)
            && read_text(join_path(victim, "keep.txt")) == "kept"
            && albireo::file_exists(real_current),
            "the deletion takes the links away without following them, and refuses a link on the way");
#endif
    }

    contents_server.stop();
    contents_listener.join();
    server.stop();
    listener.join();
    if (failures == 0) albireo::remove_tree(work);
    std::printf(failures ? "%d checks FAILED\n" : "all checks passed\n", failures);
    return failures ? 1 : 0;
}
