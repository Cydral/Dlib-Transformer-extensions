// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_TESTS_FAKE_RELAY_H_
#define ALBIREO_TRAINING_TESTS_FAKE_RELAY_H_

#include <dlib/external/httplib/httplib.h>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "../../albireo/common/json.h"
#include "../core/keys.h"

namespace test_support
{
    class fake_relay
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                A relay of the tests on the loopback (0.10.0), which answers the routes of the relay of the website
                as its programs read them and keeps nothing but what the checks of the flows ask: the tokens it
                knows, the identifiers of the sessions it was asked to create, and the requests it received by
                route, each part that names a session, a key, an object or a position written *. A request whose
                route holds the text hold waits until release() or twenty seconds; the other settings give the
                failures a check needs, read at the arrival of each request.
        !*/
    public:
        fake_relay()
        {
            // Every route, its body read (a handler before the routing would see none).
            const auto every = [this](const httplib::Request& q, httplib::Response& r) { answer(q, r); };
            srv_.Get(".*", every);
            srv_.Post(".*", every);
            srv_.Put(".*", every);
            srv_.Delete(".*", every);
            port_ = srv_.bind_to_any_port("127.0.0.1");
            thread_ = std::thread([this] { srv_.listen_after_bind(); });
            srv_.wait_until_ready();
        }

        ~fake_relay()
        {
            release();
            srv_.stop();
            thread_.join();
        }

        fake_relay(const fake_relay&) = delete;
        fake_relay& operator=(const fake_relay&) = delete;

        std::string base() const { return "http://127.0.0.1:" + std::to_string(port_) + "/api/training/v1/"; }

        // The requests whose route holds what (the method, a space, then the route) wait from now on.
        void hold_requests(const std::string& what)
        {
            std::lock_guard<std::mutex> lock(m);
            hold = what;
            released = false;
        }

        // The requests held go on, and no request waits any more.
        void release()
        {
            {
                std::lock_guard<std::mutex> lock(m);
                hold.clear();
                released = true;
            }
            cv.notify_all();
        }

        // The requests received on a route (method, space, route), and those waiting there now.
        int count(const std::string& route)
        {
            std::lock_guard<std::mutex> lock(m);
            const auto it = counts.find(route);
            return it == counts.end() ? 0 : it->second;
        }

        int waiting()
        {
            std::lock_guard<std::mutex> lock(m);
            return held_now;
        }

        bool wait_for_count(const std::string& route, int at_least, int milliseconds = 10000)
        {
            for (int k = 0; k < milliseconds / 10; ++k)
            {
                if (count(route) >= at_least)
                    return true;
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            return false;
        }

        // What the checks set, under m, before the requests they concern.
        std::mutex m;
        bool named = true;                  // the answers name the routes poll and bans (X-Training-Relay)
        bool poll_known = true;             // the route poll exists
        bool forget = false;                // every token is unknown (401 unknown) to the requests that arrive
        int register_delay_ms = 0;          // what a registration takes
        int register_status = 200;          // 429: a registration refused for the rate, with a pause of a minute
        std::string create_answer = "ok";   // ok, id (409, the name is taken), grant (403) or failed (500)
        bool refuse_chunks = false;         // a chunk put is refused for the transfers of the day (429)
        bool refuse_joins = false;          // a join is refused for the joins of the hour of its session (429)
        std::vector<std::string> created;   // the identifiers of the sessions asked, in order
        int not_modified = 0;               // the directories answered 304
        bool always_304 = false;            // the directory answers 304 whatever the request names
        std::string directory_tag = "\"" + std::string(32, 'a') + "\"";   // its revision, none when empty
        int delay_304_ms = 0;               // what a 304 of the directory takes
        std::string last_if_none_match;     // what the last reading of the directory named
        bool chunk_304 = false;             // a chunk read is answered 304, 404 otherwise
        std::vector<std::string> bans;      // the keys the requests of removals named

    private:
        static bool hex32(const std::string& s)
        {
            if (s.size() != 32)
                return false;
            for (char c : s)
                if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')))
                    return false;
            return true;
        }

        static std::vector<std::string> parts_of(const std::string& path)
        {
            std::vector<std::string> out;
            size_t at = 0;
            while (at <= path.size())
            {
                const size_t next = path.find('/', at);
                out.push_back(path.substr(at, next == std::string::npos ? std::string::npos : next - at));
                if (next == std::string::npos)
                    break;
                at = next + 1;
            }
            return out;
        }

        static void error(httplib::Response& r, int status, const std::string& code, long long retry = 0,
            const std::string& limit = std::string())
        {
            albireo::json j = albireo::json::object();
            j["error"] = code;
            j["message"] = "refused by the relay of the test";
            if (!limit.empty())
            {
                j["limit"] = limit;
                r.set_header("X-Training-Limit", limit);
            }
            if (retry > 0)
                r.set_header("Retry-After", std::to_string(retry));
            r.status = status;
            r.set_content(j.dump(), "application/json");
        }

        static void ok(httplib::Response& r, const albireo::json& j)
        {
            r.status = 200;
            r.set_content(j.dump(), "application/json");
        }

        static albireo::json room()
        {
            albireo::json j = albireo::json::object();
            j["objects"] = 1LL << 30;
            j["messages"] = 1LL << 30;
            j["members"] = 1LL << 32;
            j["member_limit"] = 1LL << 30;
            return j;
        }

        static albireo::json box(const std::string& name)
        {
            albireo::json b = albireo::json::object();
            b["box"] = name;
            b["messages"] = albireo::json::array();
            b["more"] = false;
            return b;
        }

        void answer(const httplib::Request& q, httplib::Response& r)
        {
            const size_t at = q.path.find("/index.php/");
            const std::string path = at == std::string::npos ? std::string() : q.path.substr(at + 11);
            const std::vector<std::string> parts = parts_of(path);
            std::string shape;
            for (size_t k = 0; k < parts.size(); ++k)
            {
                const std::string& p = parts[k];
                const bool named_part = hex32(p) || (p.size() == 34 && p.compare(0, 2, "s.") == 0) ||
                    (!p.empty() && p.find_first_not_of("0123456789") == std::string::npos);
                shape += (k ? "/" : "") + (named_part ? std::string("*") : p);
            }
            const std::string route = q.method + " " + shape;
            const std::string token = q.get_header_value("X-Training-Token");
            bool known_then = false, wait_here = false, named_now = true;
            {
                std::lock_guard<std::mutex> lock(m);
                ++counts[route];
                known_then = known_.count(token) > 0 && !forget;
                wait_here = !hold.empty() && route.find(hold) != std::string::npos;
                named_now = named;
                if (wait_here)
                    ++held_now;
            }
            if (wait_here)
            {
                std::unique_lock<std::mutex> lock(m);
                cv.wait_for(lock, std::chrono::seconds(20), [this] { return released; });
                --held_now;
            }
            if (named_now)
                r.set_header("X-Training-Relay", "poll, bans");
            if (route == "POST installations")
            {
                int delay = 0, status = 200;
                {
                    std::lock_guard<std::mutex> lock(m);
                    delay = register_delay_ms;
                    status = register_status;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(delay));
                if (status != 200)
                {
                    error(r, status, "rate", 60, "registration");
                    return;
                }
                std::lock_guard<std::mutex> lock(m);
                known_.insert(token);
                forget = false;
                albireo::json j = albireo::json::object();
                j["installation"] = albireo::training::to_hex(albireo::training::sha256("installation|" +
                    albireo::training::to_hex(albireo::training::sha256(token)))).substr(0, 32);
                ok(r, j);
                return;
            }
            if (!known_then)
            {
                error(r, 401, "unknown");
                return;
            }
            const std::string session = parts.size() >= 2 ? parts[1] : std::string();
            if (route == "POST sessions")
            {
                const albireo::json body = albireo::json::parse_or_null(q.body);
                std::string answer_now;
                {
                    std::lock_guard<std::mutex> lock(m);
                    created.push_back(body["id"].as_string());
                    answer_now = create_answer;
                }
                if (answer_now == "id")
                    error(r, 409, "id");
                else if (answer_now == "grant")
                    error(r, 403, "grant");
                else if (answer_now == "failed")
                    error(r, 500, "server");
                else
                {
                    albireo::json j = albireo::json::object();
                    j["session"] = body["id"].as_string();
                    ok(r, j);
                }
                return;
            }
            if (route == "GET sessions")
            {
                std::string tag;
                bool unchanged = false;
                int delay = 0;
                {
                    std::lock_guard<std::mutex> lock(m);
                    tag = directory_tag;
                    last_if_none_match = q.get_header_value("If-None-Match");
                    unchanged = (!tag.empty() && last_if_none_match == tag) || always_304;
                    delay = delay_304_ms;
                    if (unchanged)
                        ++not_modified;
                }
                if (!tag.empty())
                    r.set_header("ETag", tag);
                if (unchanged)
                {
                    if (delay > 0)
                        std::this_thread::sleep_for(std::chrono::milliseconds(delay));
                    r.status = 304;
                    return;
                }
                albireo::json one = albireo::json::object();
                one["session"] = std::string(32, 'b');
                one["state"] = "open";
                one["created"] = 1000;
                one["description"] = "eA==";
                albireo::json list = albireo::json::array();
                list.push_back(one);
                albireo::json j = albireo::json::object();
                j["sessions"] = list;
                ok(r, j);
                return;
            }
            if (route == "GET sessions/*")
            {
                albireo::json j = albireo::json::object();
                j["session"] = session;
                j["state"] = "open";
                j["created"] = 1000;
                j["description"] = "";
                ok(r, j);
                return;
            }
            if (route == "DELETE sessions/*")
            {
                albireo::json j = albireo::json::object();
                j["state"] = "closed";
                ok(r, j);
                return;
            }
            if (route == "POST sessions/*/members")
            {
                bool refused = false;
                {
                    std::lock_guard<std::mutex> lock(m);
                    refused = refuse_joins;
                }
                if (refused)
                    error(r, 429, "joins", 3600, "joins");
                else
                    ok(r, albireo::json::object());
                return;
            }
            if (route == "DELETE sessions/*/members/*")
            {
                albireo::json j = albireo::json::object();
                j["removed"] = 1;
                ok(r, j);
                return;
            }
            if (route == "POST sessions/*/bans")
            {
                const albireo::json body = albireo::json::parse_or_null(q.body);
                std::lock_guard<std::mutex> lock(m);
                for (const albireo::json& k : body["keys"].elements())
                    bans.push_back(k.as_string());
                albireo::json j = albireo::json::object();
                j["removed"] = static_cast<long long>(body["keys"].size());
                ok(r, j);
                return;
            }
            if (route == "POST sessions/*/boxes/all" || route == "POST sessions/*/boxes/master" ||
                route == "POST sessions/*/boxes/*")
            {
                std::lock_guard<std::mutex> lock(m);
                albireo::json j = albireo::json::object();
                j["position"] = ++position_;
                ok(r, j);
                return;
            }
            if (route == "POST sessions/*/boxes")
            {
                // The records of a batch: the length of the name of each box, the name, then the length of the
                // message on four bytes and the message.
                long long records = 0;
                size_t p = 0;
                const std::string& b = q.body;
                while (p < b.size())
                {
                    const size_t name = static_cast<unsigned char>(b[p]);
                    p += 1 + name;
                    if (p + 4 > b.size())
                        break;
                    const uint32_t length = (static_cast<uint32_t>(static_cast<unsigned char>(b[p])) << 24) |
                        (static_cast<uint32_t>(static_cast<unsigned char>(b[p + 1])) << 16) |
                        (static_cast<uint32_t>(static_cast<unsigned char>(b[p + 2])) << 8) |
                        static_cast<uint32_t>(static_cast<unsigned char>(b[p + 3]));
                    p += 4 + length;
                    ++records;
                }
                std::lock_guard<std::mutex> lock(m);
                albireo::json j = albireo::json::object();
                j["first"] = position_ + 1;
                position_ += records;
                j["last"] = position_;
                ok(r, j);
                return;
            }
            const auto starts = [&route](const std::string& prefix) {
                return route.compare(0, prefix.size(), prefix) == 0;
            };
            if (starts("GET sessions/*/boxes/"))
            {
                albireo::json j = albireo::json::object();
                j["messages"] = albireo::json::array();
                ok(r, j);
                return;
            }
            if (starts("DELETE sessions/*/boxes/") || route == "DELETE sessions/*/objects/*")
            {
                albireo::json j = albireo::json::object();
                j["removed"] = 0;
                ok(r, j);
                return;
            }
            if (route == "POST sessions/*/objects")
            {
                albireo::json j = albireo::json::object();
                j["dropped"] = 0;
                ok(r, j);
                return;
            }
            if (route == "PUT sessions/*/objects/*/chunks/*")
            {
                bool refused = false;
                {
                    std::lock_guard<std::mutex> lock(m);
                    refused = refuse_chunks;
                }
                if (refused)
                {
                    error(r, 429, "daily_transfer", 600, "transfer");
                    return;
                }
                albireo::json j = albireo::json::object();
                j["bytes"] = static_cast<long long>(q.body.size());
                ok(r, j);
                return;
            }
            if (route == "GET sessions/*/space")
            {
                ok(r, room());
                return;
            }
            if (route == "GET sessions/*/objects/*/chunks/*")
            {
                bool unchanged = false;
                {
                    std::lock_guard<std::mutex> lock(m);
                    unchanged = chunk_304;
                }
                if (unchanged)
                    r.status = 304;
                else
                    error(r, 404, "chunk");
                return;
            }
            if (route == "GET sessions/*/poll")
            {
                bool known_route = true;
                {
                    std::lock_guard<std::mutex> lock(m);
                    known_route = poll_known;
                }
                if (!known_route)
                {
                    error(r, 404, "route");
                    return;
                }
                albireo::json boxes = albireo::json::array();
                if (q.has_param("key"))
                    boxes.push_back(box("s." + q.get_param_value("key")));
                if (q.has_param("all"))
                    boxes.push_back(box("all"));
                if (q.has_param("master"))
                    boxes.push_back(box("master"));
                albireo::json j = albireo::json::object();
                j["state"] = "open";
                j["boxes"] = boxes;
                if (q.has_param("space"))
                    j["space"] = room();
                ok(r, j);
                return;
            }
            error(r, 404, "route");
        }

        httplib::Server srv_;
        int port_ = 0;
        std::thread thread_;
        std::condition_variable cv;
        std::string hold;
        bool released = false;
        int held_now = 0;
        std::map<std::string, int> counts;
        std::set<std::string> known_;
        long long position_ = 0;
    };
}

#endif // ALBIREO_TRAINING_TESTS_FAKE_RELAY_H_
