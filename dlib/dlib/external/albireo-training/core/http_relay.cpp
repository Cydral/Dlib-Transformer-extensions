// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "http_relay.h"

#include <dlib/external/httplib/httplib.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <thread>
#include "../../albireo/host/crypto.h"
#include "../../albireo/host/http_fetch.h"
#include "../common/version.h"
#include "protection.h"

namespace albireo
{
namespace training
{
    namespace
    {
        bool hex_text(const std::string& s, size_t n)
        {
            if (s.size() != n) return false;
            for (char c : s)
                if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
            return true;
        }

        // The parts of the path of a route, its query aside.
        std::vector<std::string> parts_of(const std::string& route)
        {
            std::vector<std::string> parts;
            const std::string path = route.substr(0, route.find('?'));
            size_t at = 0;
            while (at <= path.size())
            {
                const size_t next = path.find('/', at);
                parts.push_back(path.substr(at, next == std::string::npos ? std::string::npos : next - at));
                if (next == std::string::npos)
                    break;
                at = next + 1;
            }
            return parts;
        }

        // The messages of a box as the relay answers them, after the position after, each checked.
        std::vector<std::pair<long long, std::string>> messages_of(const json& list, long long after)
        {
            std::vector<std::pair<long long, std::string>> out;
            long long last = after;
            for (const json& m : list.elements())
            {
                const long long position = m[0].as_int(-1);
                if (position <= last)
                    throw relay_failure(200, "answer", "the relay answered positions out of order");
                const std::string text = m[1].as_string();
                const std::string blob = base64_decode(text);
                // A message the relay altered is refused whole, its position with it.
                if (blob.empty() || base64_encode(blob) != text)
                    throw relay_failure(200, "answer", "the relay answered a message outside its form");
                last = position;
                out.emplace_back(position, blob);
            }
            return out;
        }

        // The room of a participant as the relay answers it.
        relay_space space_of(const json& j)
        {
            const auto bytes = [&j](const char* name) {
                const long long v = j[name].as_int(-1);
                if (v < 0 || v > (1LL << 50))
                    throw relay_failure(200, "answer", "the relay answered a room outside its form");
                return v;
            };
            relay_space out;
            out.objects = bytes("objects");
            out.messages = bytes("messages");
            out.members = bytes("members");
            out.member_limit = bytes("member_limit");
            out.retry_after = std::max(0LL, std::min(3600LL, j["retry_after"].as_int(0)));
            return out;
        }

        session_entry entry_of(const json& j)
        {
            session_entry e;
            e.session = j["session"].as_string();
            e.state = j["state"].as_string();
            e.created = j["created"].as_int();
            e.description = base64_decode(j["description"].as_string());
            if (!hex_text(e.session, 32))
                throw relay_failure(0, "answer", "the relay answered a session outside its form");
            return e;
        }
    }

    namespace
    {
        // The rates of the transfers of this process with the relay (http_relay::set_transfer_rates()).
        struct transfer_pace
        {
            std::mutex m;
            rate_limiter up{0}, down{0};
        };

        transfer_pace& pace()
        {
            static transfer_pace p;
            return p;
        }

        // Waits what the bucket of a direction asks for a transfer of 64 KiB or more, a minute at most, by slices
        // that http_cancel_all(), the stop of the scope of the thread and the cancel of the installation end.
        void pace_bytes(rate_limiter transfer_pace::*bucket, uint64_t bytes, const std::atomic<bool>& cancelled)
        {
            transfer_pace& p = pace();
            if (bytes < (64u << 10) || http_cancelled() || cancelled)
                return;
            double delay = 0;
            {
                std::lock_guard<std::mutex> lock(p.m);
                const double now = std::chrono::duration<double>(
                    std::chrono::steady_clock::now().time_since_epoch()).count();
                delay = (p.*bucket).delay_for(bytes, now);
            }
            const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(
                static_cast<long long>(std::min(delay, 60.0) * 1000));
            while (!http_cancelled() && !thread_stopped() && !cancelled && std::chrono::steady_clock::now() < until)
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }

        /*
            The code of a refusal of the relay, a short word the programs compare: lowercase letters, digits and
            underscores, 64 at most; another, which no relay of Albireo-Training writes, is left empty (0.19.0).
        */
        std::string refusal_code(const json& value)
        {
            const std::string& code = value.as_string();
            if (code.size() > 64)
                return std::string();
            for (const char c : code)
                if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_'))
                    return std::string();
            return code;
        }

        /*
            The message of a refusal of the relay, which goes into the events and the log: 256 bytes at most, cut where
            a character starts (0.19.0), so that a relay names its refusals without filling them.
        */
        std::string refusal_message(const json& refusal)
        {
            std::string m = refusal["message"].as_string();
            if (m.size() > 256)
            {
                size_t cut = 253;
                while (cut > 0 && (static_cast<unsigned char>(m[cut]) & 0xC0) == 0x80)
                    --cut;
                m.resize(cut);
                m += "...";
            }
            return m;
        }

        // httplib waits for a connection being opened before it stops it: the client is stopped from a thread of its
        // own, which keeps it alive, so that no caller waits.
        void stop_client(const std::shared_ptr<httplib::Client>& c)
        {
            try
            {
                std::thread([c]() { c->stop(); }).detach();
            }
            catch (const std::exception&)
            {
                c->stop();
            }
        }
    }

    void http_relay::set_transfer_rates(double upload_bytes_per_second, double download_bytes_per_second)
    {
        transfer_pace& p = pace();
        std::lock_guard<std::mutex> lock(p.m);
        p.up.set_rate(upload_bytes_per_second);
        p.down.set_rate(download_bytes_per_second);
    }

    http_relay::http_relay(const std::string& base, const std::string& token, int timeout_seconds)
        : token_(token), timeout_(timeout_seconds)
    {
        url_parts u;
        if (!parse_url(base, u) || !hex_text(token, 64))
            throw std::invalid_argument("http_relay: an address and a token of 64 hexadecimal digits are expected");
        origin_ = u.origin;
        prefix_ = u.target;
        if (prefix_.empty() || prefix_.back() != '/') prefix_ += '/';
        prefix_ += "index.php/";
    }

    std::vector<std::string> http_relay::scopes_of(const std::string& method, const std::string& route)
    {
        std::vector<std::string> out(1, "*");
        const std::vector<std::string> parts = parts_of(route);
        const bool session = parts.size() >= 2 && parts[0] == "sessions" && hex_text(parts[1], 32);
        out.push_back(session ? "s:" + parts[1] : "x");
        if (session)
            out.push_back("sessions");
        if (session && parts.size() == 6 && parts[2] == "objects" && parts[4] == "chunks" &&
                (method == "PUT" || method == "GET"))
            out.push_back("chunks");
        if (session && parts.size() == 3 && parts[2] == "members" && method == "POST")
            out.push_back("join:" + parts[1]);
        if (parts.size() == 1 && parts[0] == "installations" && method == "POST")
            out.push_back("register");
        if (session && parts.size() == 3 && (parts[2] == "poll" || parts[2] == "bans"))
            out.push_back("feature:" + parts[2]);
        return out;
    }

    std::string http_relay::scope_of(int status, const std::string& code, const std::string& limit,
        const std::string& method, const std::string& route)
    {
        const std::vector<std::string> scopes = scopes_of(method, route);
        const auto has = [&scopes](const std::string& prefix) {
            for (const std::string& s : scopes)
                if (s.compare(0, prefix.size(), prefix) == 0)
                    return s;
            return std::string();
        };
        // A busy relay, a database out of reach or being brought up to date, or the rate of the address: every request.
        if ((status == 503 && (code.empty() || code == "busy" || code == "schema" || code == "migration")) ||
                limit == "address" || limit == "database")
            return "*";
        // Any other pause that is not for the rate, as a relay without the key of its operator gives: the scope of the
        // request alone, the session it names or those that name none.
        if (status != 429)
            return scopes[1];
        if (code == "daily_transfer" || limit == "transfer")
            return "chunks";
        if ((code == "joins" || limit == "joins") && !has("join:").empty())
            return has("join:");
        if (code == "registrations" || limit == "registration" || !has("register").empty())
            return "register";
        if (code == "refused" && !has("feature:").empty())
            return has("feature:");
        // The rate of the open sessions an installation owns: every request that names a session.
        if (limit == "owner")
            return scopes.size() > 2 && scopes[2] == "sessions" ? "sessions" : scopes[1];
        // The rate of an installation, or a refusal the relay does not place: the session refused, or the
        // requests that name none.
        return scopes[1];
    }

    void http_relay::cancel()
    {
        std::vector<std::shared_ptr<httplib::Client>> clients;
        {
            std::lock_guard<std::mutex> lock(active_m_);
            cancelled_ = true;
            clients.assign(active_.begin(), active_.end());
        }
        for (const auto& c : clients)
            stop_client(c);
    }

    bool http_relay::feature(const std::string& name)
    {
        std::lock_guard<std::mutex> lock(blocked_m_);
        if (!features_.count(name))
            return false;
        const auto off = features_off_.find(name);
        return off == features_off_.end() || std::chrono::steady_clock::now() >= off->second;
    }

    std::string http_relay::call(const char* method, const std::string& route, const std::string& body,
        const char* content_type, size_t max_answer, int* status_out, const std::string& if_none_match,
        std::string* etag)
    {
        // A thread whose scope stopped asks nothing more, and neither does an installation cancelled (0.10.0).
        if (thread_stopped())
            throw relay_failure(0, "network", "the runner stops");
        if (cancelled_)
            throw relay_failure(0, "network", "the installation stops");
        // After a refusal for the rate, nothing of its scope is asked before the time the relay gave (0.10.0).
        const std::vector<std::string> scopes = scopes_of(method, route);
        {
            const auto now = std::chrono::steady_clock::now();
            std::lock_guard<std::mutex> lock(blocked_m_);
            for (const std::string& scope : scopes)
            {
                const auto b = blocks_.find(scope);
                if (b != blocks_.end() && now < b->second.until)
                    throw relay_failure(b->second.status, b->second.code, "the relay asked to wait before the next "
                        "request", std::max<long long>(1, std::chrono::duration_cast<std::chrono::seconds>(
                        b->second.until - now).count()));
            }
        }
        std::string error;
        std::shared_ptr<httplib::Client> c = http_client(origin_, timeout_, error);
        if (!c)
            throw relay_failure(0, "network", "the relay cannot be reached: " + error);
        http_registration registered(c);
        /*
            The request in flight ends with the stop of the scope of its thread and with the cancel of its installation
            (0.10.0): either the stop finds the client, or the client finds the stop.
        */
        struct in_flight
        {
            http_relay& r;
            stop_scope* scope;
            std::shared_ptr<httplib::Client> client;
            in_flight(http_relay& relay, const std::shared_ptr<httplib::Client>& c)
                : r(relay), scope(thread_scope()), client(c)
            {
                {
                    std::lock_guard<std::mutex> lock(r.active_m_);
                    r.active_.insert(client);
                }
                if (scope)
                    scope->hold([c] { stop_client(c); });
            }
            ~in_flight()
            {
                if (scope)
                    scope->release();
                std::lock_guard<std::mutex> lock(r.active_m_);
                r.active_.erase(client);
            }
            in_flight(const in_flight&) = delete;
            in_flight& operator=(const in_flight&) = delete;
        } held(*this, c);
        if (thread_stopped() || cancelled_)
            throw relay_failure(0, "network", "the request to the relay was stopped");
        /*
            The last check before the connection opens (0.10.0): a stop or a cancel that comes after the check above and
            before the connection finds no request in flight to end, so the socket checks them itself, on this thread,
            with the cancel of all the requests of the process that the hook of make_client() checked and this one
            replaces. The exception leaves httplib before it connects, its locks released by their guards.
        */
        c->set_socket_options([this](socket_t sock) {
            if (!http_cancelled() && !thread_stopped() && !cancelled_)
                return;
            httplib::detail::close_socket(sock);
            throw relay_failure(0, "network", "the request to the relay was stopped");
        });
        // The whole exchange, and not only each wait, is bounded in time.
        c->set_max_timeout(std::chrono::seconds(4 * timeout_ + 30));
        httplib::Request req;
        req.method = method;
        req.path = prefix_ + route;
        req.headers = {{"X-Training-Token", token_},
                       {"User-Agent", std::string("Albireo-Training/") + ALBIREO_TRAINING_VERSION},
                       {"Accept-Encoding", "identity"}};
        if (!if_none_match.empty())
            req.headers.emplace("If-None-Match", if_none_match);
        const std::string m = method;
        if (m == "POST" || m == "PUT")
        {
            req.headers.emplace("Content-Type", content_type);
            req.body = body;
            // The rate of the uploads the settings of the activity give; a stop during the wait sends nothing.
            pace_bytes(&transfer_pace::up, body.size(), cancelled_);
            if (http_cancelled() || thread_stopped() || cancelled_)
                throw relay_failure(0, "network", "the request to the relay was stopped");
        }
        // The answer is read within its bound as it arrives, never buffered beyond it.
        std::string answer;
        bool too_large = false;
        req.content_receiver = [&answer, &too_large, max_answer](const char* data, size_t length, uint64_t, uint64_t) {
            if (answer.size() + length > max_answer)
            {
                too_large = true;
                return false;
            }
            answer.append(data, length);
            return true;
        };
        httplib::Result r;
        try
        {
            // The bound of the whole request counts from now: a request built here carries no start of its own.
            req.start_time_ = std::chrono::steady_clock::now();
            ++requests_;
            r = c->send(req);
        }
        catch (...)
        {
            throw relay_failure(0, "network", "the request to the relay was interrupted");
        }
        if (too_large)
            throw relay_failure(r ? r->status : 0, "answer", "the answer of the relay exceeds its bound");
        if (!r)
            throw relay_failure(0, "network", "the relay does not answer: " + httplib::to_string(r.error()));
        // The rate of the downloads the settings of the activity give, kept before the next request.
        pace_bytes(&transfer_pace::down, answer.size(), cancelled_);
        if (status_out) *status_out = r->status;
        if (etag)
        {
            // A revision of the relay is a short text between quotes, of printable characters alone.
            *etag = r->get_header_value("ETag");
            if (etag->size() > 66 || etag->find_first_not_of("\"0123456789abcdef") != std::string::npos)
                etag->clear();
        }
        // The pause the relay gives with a refusal, in seconds within an hour.
        long long wait = 0;
        const std::string after = r->get_header_value("Retry-After");
        if (!after.empty() && after.size() < 6 && after.find_first_not_of("0123456789") == std::string::npos)
            wait = std::max(1LL, std::min(3600LL, std::atoll(after.c_str())));
        const json refusal = r->status == 200 ? json() : json::parse_or_null(answer);
        // The code of a refusal is a short word of the relay (refusal_code()), which reaches the events and the log.
        const std::string code = refusal_code(refusal["error"]);
        {
            std::lock_guard<std::mutex> lock(blocked_m_);
            // The routes the relay names; an answer of the relay without them comes from a relay of an earlier
            // version (0.10.0).
            if (r->has_header("X-Training-Relay"))
            {
                features_.clear();
                const std::string named = r->get_header_value("X-Training-Relay");
                size_t at = 0;
                while (at < named.size() && features_.size() < 16)
                {
                    const size_t next = std::min(named.find(',', at), named.size());
                    std::string name = named.substr(at, next - at);
                    name.erase(0, name.find_first_not_of(' '));
                    name.erase(name.find_last_not_of(' ') + 1);
                    if (!name.empty() && name.size() <= 32)
                        features_.insert(name);
                    at = next + 1;
                }
            }
            else if (r->status == 200)
                features_.clear();
            // A route the relay does not know, or refuses as out of its form, is not asked for an hour.
            if ((r->status == 404 && code == "route") || (r->status == 429 && code == "refused"))
                for (const std::string& scope : scopes)
                    if (scope.compare(0, 8, "feature:") == 0)
                        features_off_[scope.substr(8)] = std::chrono::steady_clock::now() + std::chrono::hours(1);
            // After a refusal for the rate or for a busy database, nothing of its scope leaves before the pause.
            if (r->status == 429 || r->status == 503)
            {
                if (wait == 0) wait = 60;
                std::string limit = r->get_header_value("X-Training-Limit");
                if (limit.empty())
                    limit = refusal["limit"].as_string();
                block& b = blocks_[scope_of(r->status, code, limit, method, route)];
                b.until = std::chrono::steady_clock::now() + std::chrono::seconds(wait);
                b.status = r->status;
                b.code = code.empty() ? std::string(r->status == 429 ? "rate" : "busy") : code;
            }
        }
        // A 304 answers a request that named the revision it holds alone.
        if (r->status != 200 && !(status_out && (r->status == 404 || (r->status == 304 && !if_none_match.empty()))))
            throw relay_failure(r->status, code, "the relay refused " + route + ": " + refusal_message(refusal), wait);
        return answer;
    }

    json http_relay::call_json(const char* method, const std::string& route, const json& body)
    {
        const std::string text = call(method, route, body.is_null() ? std::string() : body.dump(),
            "application/json", 16u << 20);
        const json j = json::parse_or_null(text);
        if (!j.is_object())
            throw relay_failure(200, "answer", "the relay answered something else than an object");
        return j;
    }

    std::string http_relay::register_installation()
    {
        const json j = call_json("POST", "installations", json());
        const std::string id = j["installation"].as_string();
        if (!hex_text(id, 32))
            throw relay_failure(200, "answer", "the relay answered an installation outside its form");
        return id;
    }

    std::string http_relay::create_session(const std::string& lookup,
        const std::string& description, const std::string& id, const std::string& join_key, const std::string& grant)
    {
        if (!id.empty() && !hex_text(id, 32))
            throw std::invalid_argument("http_relay: a session is named by 32 hexadecimal digits");
        json body = json::object();
        body["lookup"] = lookup;
        if (!id.empty()) body["id"] = id;
        // The relay keeps the hash of the key of admission only, which the members show to join.
        if (!join_key.empty()) body["join"] = sha256_hex(join_key);
        body["description"] = base64_encode(description);
        if (!grant.empty()) body["grant"] = grant;
        const std::string created = call_json("POST", "sessions", body)["session"].as_string();
        if (!hex_text(created, 32) || (!id.empty() && created != id))
            throw relay_failure(200, "answer", "the relay answered a session outside its form");
        return created;
    }

    std::vector<session_entry> http_relay::directory(const std::string& lookup)
    {
        if (!lookup.empty() && !hex_text(lookup, 32))
            throw std::invalid_argument("http_relay: a lookup identifier holds 32 hexadecimal digits");
        if (lookup.empty())
        {
            const json j = call_json("GET", "sessions", json());
            std::vector<session_entry> out;
            for (const json& s : j["sessions"].elements())
                out.push_back(entry_of(s));
            return out;
        }
        // The directory of the revision held comes back as 304, without its descriptions (0.10.0).
        std::string held;
        {
            std::lock_guard<std::mutex> lock(directory_m_);
            const auto it = directories_.find(lookup);
            if (it != directories_.end())
                held = it->second.first;
        }
        int status = 0;
        std::string tag;
        std::string text = call("GET", "sessions?lookup=" + lookup, std::string(), "application/json", 16u << 20,
            &status, held, &tag);
        if (status == 304)
        {
            {
                // An entry another request replaced meanwhile serves as well: the next reading checks its revision.
                std::lock_guard<std::mutex> lock(directory_m_);
                const auto it = directories_.find(lookup);
                if (it != directories_.end())
                    return it->second.second;
            }
            // The entry went meanwhile: the directory is asked whole.
            text = call("GET", "sessions?lookup=" + lookup, std::string(), "application/json", 16u << 20, &status,
                std::string(), &tag);
        }
        if (status != 200)
        {
            const json e = json::parse_or_null(text);
            throw relay_failure(status, refusal_code(e["error"]), "the relay refused the directory: " +
                refusal_message(e));
        }
        const json j = json::parse_or_null(text);
        if (!j.is_object())
            throw relay_failure(200, "answer", "the relay answered something else than an object");
        std::vector<session_entry> out;
        for (const json& s : j["sessions"].elements())
            out.push_back(entry_of(s));
        std::lock_guard<std::mutex> lock(directory_m_);
        if (tag.empty())
            directories_.erase(lookup);
        else if (directories_.size() < 16 || directories_.count(lookup))
            directories_[lookup] = std::make_pair(tag, out);
        return out;
    }

    session_entry http_relay::describe(const std::string& session)
    {
        check_name(session, "session");
        return entry_of(call_json("GET", "sessions/" + session, json()));
    }

    void http_relay::set_join_key(const std::string& session, const std::string& join_key)
    {
        check_name(session, "session");
        std::lock_guard<std::mutex> lock(join_keys_m_);
        join_keys_[session] = join_key;
    }

    void http_relay::join(const std::string& session, const std::string& key_id)
    {
        check_name(session, "session");
        check_name(key_id, "key");
        json body = json::object();
        body["key_id"] = key_id;
        {
            std::lock_guard<std::mutex> lock(join_keys_m_);
            const auto k = join_keys_.find(session);
            if (k != join_keys_.end())
                body["join_key"] = to_hex(k->second);
        }
        call_json("POST", "sessions/" + session + "/members", body);
    }

    void http_relay::leave(const std::string& session, const std::string& key_id)
    {
        check_name(session, "session");
        check_name(key_id, "key");
        call_json("DELETE", "sessions/" + session + "/members/" + key_id, json());
    }

    void http_relay::close(const std::string& session)
    {
        check_name(session, "session");
        call_json("DELETE", "sessions/" + session, json());
    }

    long long http_relay::deposit(const std::string& session, const std::string& box, const std::string& blob)
    {
        check_name(session, "session");
        check_box(box);
        const json j = json::parse_or_null(call("POST", "sessions/" + session + "/boxes/" + box, blob,
            "application/octet-stream", 4096));
        const long long position = j["position"].as_int(-1);
        if (position <= 0)
            throw relay_failure(200, "answer", "the relay answered no position");
        return position;
    }

    std::vector<std::pair<long long, std::string>> http_relay::collect(const std::string& session,
        const std::string& box, long long after)
    {
        check_name(session, "session");
        check_box(box);
        const json j = call_json("GET", "sessions/" + session + "/boxes/" + box + "?after=" + std::to_string(after),
            json());
        return messages_of(j["messages"], after);
    }

    void http_relay::put_chunk(const std::string& session, const std::string& object_id, size_t index,
        const std::string& bytes)
    {
        check_name(session, "session");
        check_name(object_id, "object");
        call("PUT", "sessions/" + session + "/objects/" + object_id + "/chunks/" + std::to_string(index), bytes,
            "application/octet-stream", 4096);
    }

    bool http_relay::get_chunk(const std::string& session, const std::string& object_id, size_t index,
        std::string& bytes)
    {
        check_name(session, "session");
        check_name(object_id, "object");
        int status = 0;
        bytes = call("GET", "sessions/" + session + "/objects/" + object_id + "/chunks/" + std::to_string(index),
            std::string(), "application/octet-stream", (8u << 20) + 4096, &status);
        if (status == 404)
        {
            bytes.clear();
            return false;
        }
        return true;
    }

    void http_relay::drop_object(const std::string& session, const std::string& object_id)
    {
        check_name(session, "session");
        check_name(object_id, "object");
        call_json("DELETE", "sessions/" + session + "/objects/" + object_id, json());
    }

    relay_space http_relay::space(const std::string& session)
    {
        check_name(session, "session");
        // A relay of an earlier version knows no such route: the room stays unknown, and the engines size
        // their rounds by what they hold.
        json j;
        try
        {
            j = call_json("GET", "sessions/" + session + "/space", json());
        }
        catch (const relay_failure& f)
        {
            if (f.status() == 404 && f.code() == "route")
                return relay_space();
            throw;
        }
        return space_of(j);
    }

    void http_relay::acknowledge(const std::string& session, const std::string& box, long long through)
    {
        check_name(session, "session");
        check_box(box);
        if (through <= 0)
            return;
        // A thousand messages go at each request: a few requests take what a master read.
        for (int k = 0; k < 64; ++k)
        {
            const json j = call_json("DELETE", "sessions/" + session + "/boxes/" + box + "?through=" +
                std::to_string(through), json());
            if (!j["more"].as_bool(false))
                return;
        }
    }

    void http_relay::deposit_many(const std::string& session,
        const std::vector<std::pair<std::string, std::string>>& records)
    {
        check_name(session, "session");
        if (records.empty())
            return;
        if (records.size() > 4096)
            throw std::invalid_argument("http_relay: a batch holds 4096 messages at most");
        std::string body;
        for (const auto& r : records)
        {
            if (r.first != "all")
                check_box(r.first);
            if (r.first == "master" || r.second.empty() || r.second.size() > (1u << 20))
                throw std::invalid_argument("http_relay: a batch holds messages for all and for the students");
            body += static_cast<char>(r.first.size());
            body += r.first;
            const uint32_t n = static_cast<uint32_t>(r.second.size());
            body += static_cast<char>((n >> 24) & 0xff);
            body += static_cast<char>((n >> 16) & 0xff);
            body += static_cast<char>((n >> 8) & 0xff);
            body += static_cast<char>(n & 0xff);
            body += r.second;
        }
        if (body.size() > (4u << 20))
            throw std::invalid_argument("http_relay: a batch holds 4 MiB at most");
        const json j = json::parse_or_null(call("POST", "sessions/" + session + "/boxes", body,
            "application/octet-stream", 4096));
        if (j["last"].as_int(-1) - j["first"].as_int(0) + 1 != static_cast<long long>(records.size()))
            throw relay_failure(200, "answer", "the relay answered positions that do not match the batch");
    }

    void http_relay::drop_objects(const std::string& session, const std::vector<std::string>& object_ids)
    {
        check_name(session, "session");
        for (size_t at = 0; at < object_ids.size(); at += 256)
        {
            json list = json::array();
            for (size_t k = at; k < std::min(object_ids.size(), at + 256); ++k)
            {
                check_name(object_ids[k], "object");
                list.push_back(object_ids[k]);
            }
            json body = json::object();
            body["drop"] = list;
            call_json("POST", "sessions/" + session + "/objects", body);
        }
    }

    relay_poll_answer http_relay::poll(const std::string& session, const relay_poll_request& q)
    {
        check_name(session, "session");
        // The route reads a key, the box of all and the box of the master, each once and in that order, as the relay
        // answers them; any other request reads its boxes one by one.
        bool canonical = !q.boxes.empty() && q.boxes.size() <= 3;
        int last = -1;
        for (const auto& b : q.boxes)
        {
            const int rank = b.first == "all" ? 1 : b.first == "master" ? 2 : 0;
            canonical = canonical && rank > last;
            last = rank;
        }
        if (!canonical || !feature("poll"))
            return relay::poll(session, q);
        std::string route = "sessions/" + session + "/poll?";
        for (const auto& b : q.boxes)
        {
            check_box(b.first);
            if (b.second < 0)
                throw std::invalid_argument("http_relay: a poll reads after a position");
            if (route.back() != '?')
                route += '&';
            if (b.first == "all" || b.first == "master")
                route += b.first + "=" + std::to_string(b.second);
            else
                route += "key=" + b.first.substr(2) + "&own=" + std::to_string(b.second);
        }
        if (q.space)
            route += "&space=1";
        json j;
        try
        {
            j = call_json("GET", route, json());
        }
        catch (const relay_failure& f)
        {
            // A relay that does not know the route any more: the boxes one by one, for an hour.
            if (f.status() == 404 && f.code() == "route")
                return relay::poll(session, q);
            throw;
        }
        const std::string state = j["state"].as_string();
        if (state != "open" && state != "closed")
            throw relay_failure(200, "answer", "the relay answered a poll outside its form");
        const json& boxes = j["boxes"];
        if (boxes.size() != q.boxes.size())
            throw relay_failure(200, "answer", "the relay answered a poll outside its form");
        relay_poll_answer a;
        bool any = false;
        for (size_t i = 0; i < q.boxes.size(); ++i)
        {
            const json& b = boxes[i];
            if (b["box"].as_string() != q.boxes[i].first)
                throw relay_failure(200, "answer", "the relay answered a poll outside its form");
            const bool refused = b.contains("refused");
            // The first box refused is the refusal of the poll, as collect() would throw it.
            if (refused && i == 0)
                throw relay_failure(403, refusal_code(b["refused"]), "the relay refused the box " + q.boxes[i].first);
            a.messages.push_back(refused ? std::vector<std::pair<long long, std::string>>() :
                messages_of(b["messages"], q.boxes[i].second));
            a.refused.push_back(refused);
            a.more.push_back(b["more"].as_bool(false));
            any = any || !a.messages.back().empty();
        }
        a.closed = state == "closed";
        // A closed session whose boxes hold nothing more takes nothing more, as a write to it would tell (410).
        if (a.closed && !any)
            throw relay_failure(410, "closed", "the session is closed");
        if (q.space && !j["space"].contains("refused"))
            a.space = space_of(j["space"]);
        return a;
    }

    void http_relay::leave_many(const std::string& session, const std::vector<std::string>& key_ids)
    {
        check_name(session, "session");
        for (const std::string& id : key_ids)
            check_name(id, "key");
        for (size_t at = 0; at < key_ids.size(); at += 256)
        {
            const size_t end = std::min(key_ids.size(), at + 256);
            if (!feature("bans"))
            {
                for (size_t k = at; k < end; ++k)
                    leave(session, key_ids[k]);
                continue;
            }
            json list = json::array();
            for (size_t k = at; k < end; ++k)
                list.push_back(key_ids[k]);
            json body = json::object();
            body["keys"] = list;
            try
            {
                call_json("POST", "sessions/" + session + "/bans", body);
            }
            catch (const relay_failure& f)
            {
                // A relay that does not know the route any more: one request a key, for an hour.
                if (!(f.status() == 404 && f.code() == "route"))
                    throw;
                for (size_t k = at; k < end; ++k)
                    leave(session, key_ids[k]);
            }
        }
    }

    void http_relay::check_name(const std::string& value, const char* what)
    {
        if (!hex_text(value, 32))
            throw std::invalid_argument(std::string("http_relay: a ") + what + " is named by 32 hexadecimal digits");
    }

    void http_relay::check_box(const std::string& box)
    {
        if (box != "all" && box != "master" && !(box.size() == 34 && box.compare(0, 2, "s.") == 0 &&
                hex_text(box.substr(2), 32)))
            throw std::invalid_argument("http_relay: a box is all, master or s.<key>");
    }
}
}
