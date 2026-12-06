// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "http_relay.h"

#include <dlib/external/httplib/httplib.h>

#include <algorithm>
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
        // that http_cancel_all() ends.
        void pace_bytes(rate_limiter transfer_pace::*bucket, uint64_t bytes)
        {
            transfer_pace& p = pace();
            if (bytes < (64u << 10) || http_cancelled())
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
            while (!http_cancelled() && std::chrono::steady_clock::now() < until)
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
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

    std::string http_relay::call(const char* method, const std::string& route, const std::string& body,
        const char* content_type, size_t max_answer, int* status_out)
    {
        // After a refusal for the rate, nothing is asked before the time the relay gave.
        {
            const auto now = std::chrono::steady_clock::now();
            std::lock_guard<std::mutex> lock(blocked_m_);
            if (now < blocked_until_)
                throw relay_failure(429, "rate", "the relay asked to wait before the next request",
                    std::max<long long>(1, std::chrono::duration_cast<std::chrono::seconds>(blocked_until_ -
                    now).count()));
        }
        std::string error;
        std::shared_ptr<httplib::Client> c = http_client(origin_, timeout_, error);
        if (!c)
            throw relay_failure(0, "network", "the relay cannot be reached: " + error);
        http_registration registered(c);
        // The whole exchange, and not only each wait, is bounded in time.
        c->set_max_timeout(std::chrono::seconds(4 * timeout_ + 30));
        httplib::Request req;
        req.method = method;
        req.path = prefix_ + route;
        req.headers = {{"X-Training-Token", token_},
                       {"User-Agent", std::string("Albireo-Training/") + ALBIREO_TRAINING_VERSION},
                       {"Accept-Encoding", "identity"}};
        const std::string m = method;
        if (m == "POST" || m == "PUT")
        {
            req.headers.emplace("Content-Type", content_type);
            req.body = body;
            // The rate of the uploads the settings of the activity give.
            pace_bytes(&transfer_pace::up, body.size());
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
        pace_bytes(&transfer_pace::down, answer.size());
        if (status_out) *status_out = r->status;
        // The pause the relay gives with a refusal, in seconds within an hour.
        long long wait = 0;
        const std::string after = r->get_header_value("Retry-After");
        if (!after.empty() && after.size() < 6 && after.find_first_not_of("0123456789") == std::string::npos)
            wait = std::max(1LL, std::min(3600LL, std::atoll(after.c_str())));
        // After a refusal for the rate or for a busy database, nothing leaves before the pause.
        if (r->status == 429 || r->status == 503)
        {
            if (wait == 0) wait = 60;
            std::lock_guard<std::mutex> lock(blocked_m_);
            blocked_until_ = std::chrono::steady_clock::now() + std::chrono::seconds(wait);
        }
        if (r->status != 200 && !(status_out && r->status == 404))
        {
            const json e = json::parse_or_null(answer);
            throw relay_failure(r->status, e["error"].as_string(), "the relay refused " + route + ": " +
                e["message"].as_string(), wait);
        }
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
        const json j = call_json("GET", lookup.empty() ? "sessions" : "sessions?lookup=" + lookup, json());
        std::vector<session_entry> out;
        for (const json& s : j["sessions"].elements())
            out.push_back(entry_of(s));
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
        join_keys_[session] = join_key;
    }

    void http_relay::join(const std::string& session, const std::string& key_id)
    {
        check_name(session, "session");
        check_name(key_id, "key");
        json body = json::object();
        body["key_id"] = key_id;
        const auto k = join_keys_.find(session);
        if (k != join_keys_.end())
            body["join_key"] = to_hex(k->second);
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
        std::vector<std::pair<long long, std::string>> out;
        long long last = after;
        for (const json& m : j["messages"].elements())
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
