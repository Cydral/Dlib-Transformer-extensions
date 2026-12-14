// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_HTTP_RELAY_H_
#define ALBIREO_TRAINING_CORE_HTTP_RELAY_H_

#include <atomic>
#include <chrono>
#include <mutex>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include "../../albireo/common/json.h"
#include "round.h"

namespace httplib { class Client; }

/*
    The relay of the website as the engines see it (relay/api/training/v1): every request carries
    the token of the installation, goes through the proxy and the bounds of the downloads of Albireo
    (host/http_fetch.h), and every answer is read within its bounds. A refusal of the relay throws a
    relay_failure with its status and its code; the service retries at its next poll. The answers are
    read within their bounds as they arrive, an exchange is bounded in time as a whole, and after a
    refusal for the rate or for a busy database no request of the scope that the refusal concerns leaves
    before the time the relay gave (scope_of()): a busy relay or the rate of an address hold every request,
    the transfers of a day the chunks, the joins of a session the joins of that session, the rate of an
    installation, or a pause given for another reason, the requests of the session refused or those that name
    none (0.10.0). A refusal carries the pause the relay gave (Retry-After), which the engines and their runners
    wait.

    The relay names the routes it adds in the header X-Training-Relay (0.10.0): the poll of several boxes
    in one request (poll) and the removal of several keys (bans), which this client asks only once the
    relay named them, and forgets for an hour after a relay that does not know them.
*/

namespace albireo
{
namespace training
{
    class relay_failure : public relay_unavailable
    {
    public:
        relay_failure(int status, const std::string& code, const std::string& what, long long retry_after = 0)
            : relay_unavailable(what), status_(status), code_(code), retry_after_(retry_after) {}
        int status() const { return status_; }
        const std::string& code() const { return code_; }
        long long retry_after() const override { return retry_after_; }
        /*
            No answer, a refusal for the rate or a failure of the relay itself: tried again. A refusal of
            a request stays, and so does a quota of storage (507), full(): the outbox of a student keeps
            what the relay refuses until the pause it gave or the expiry of its operation, and the
            outbox of a master waits for room.
        */
        bool transient() const override { return status_ == 0 || status_ == 429 || (status_ >= 500 && status_ != 507); }
        bool full() const override { return status_ == 507; }
        // A refusal of the relay, the rate and a busy database included; no answer, a failure of the relay
        // and a gateway that lost the request leave it unknown whether the relay took it.
        bool answered() const override { return status_ != 0 && status_ != 500 && status_ != 502 && status_ != 504; }
        // 410: the session is closed on the relay.
        bool closed() const override { return status_ == 410; }
        // 429 for the transfers of a day (0.10.0): a student takes it as the quota of its own day (D31).
        bool quota() const override { return status_ == 429 && code_ == "daily_transfer"; }
        // 403 with the code box: the key that asked is no member of the session, nor a member removed (0.10.0).
        bool forgotten() const override { return status_ == 403 && code_ == "box"; }
    private:
        int status_;
        std::string code_;
        long long retry_after_;
    };

    struct session_entry
    {
        std::string session;
        std::string state;
        long long created = 0;
        std::string description;   // the bytes the master published
    };

    class http_relay : public relay
    {
    public:
        // base: "https://cydral-technology.eu/api/training/v1/"; token: 64 hexadecimal digits.
        http_relay(const std::string& base, const std::string& token, int timeout_seconds = 60);

        /*
            The average rates of the transfers of this process with the relay, in bytes per second, as the settings
            of the activity give them (resource_settings), 0 for no bound: a request whose body or answer holds 64 KiB
            or more waits, before its body leaves or after its answer arrived, what a bucket of one second of rate
            asks, a minute at most, the bucket keeping a minute of rate as debt at most; smaller requests never wait.
            http_cancel_all() (host/http_fetch.h), the stop of the scope of the thread (stop_scope of round.h) and the
            cancel of the installation (cancel()), with which the requests end, end the waits as well.
        */
        static void set_transfer_rates(double upload_bytes_per_second, double download_bytes_per_second);

        std::string register_installation();
        /*
            id: 32 hexadecimal digits the master chooses, or empty for one the relay draws; join_key:
            the key that writes a subscription to the sessions of the infrastructure
            (infrastructure_keys::join_key), whose hash the relay keeps and which every member then
            shows to join; grant: the grant of the operator of the relay for this installation
            (core/grant.h), which a relay that requires grants checks.
        */
        std::string create_session(const std::string& lookup, const std::string& description,
            const std::string& id = std::string(), const std::string& join_key = std::string(),
            const std::string& grant = std::string());
        // The key that join() shows for a session of the infrastructure.
        void set_join_key(const std::string& session, const std::string& join_key);
        std::vector<session_entry> directory(const std::string& lookup = std::string());
        session_entry describe(const std::string& session);
        void join(const std::string& session, const std::string& key_id) override;
        void leave(const std::string& session, const std::string& key_id) override;
        void close(const std::string& session);

        /*
            The scopes of a request (0.10.0): "*" always, "s:<session>" for a route that names a session or "x",
            "chunks" for a chunk put or got, "join:<session>" for a join, "register" for a registration and
            "feature:<name>" for a route the relay named. A request leaves while none of them is held.
        */
        static std::vector<std::string> scopes_of(const std::string& method, const std::string& route);
        /*
            The scope a refusal holds (0.10.0): status and code as the relay answered them, limit as its header
            X-Training-Limit names it (empty from a relay that names none).
        */
        static std::string scope_of(int status, const std::string& code, const std::string& limit,
            const std::string& method, const std::string& route);
        /*
            Ends the requests of this installation for good (0.10.0): those in flight, whatever their thread, and every
            later one, at once, as a failure of the network; the waits of their pacing end too. A host that stops
            cancels its installations, which it never uses again; the other installations of the process, and its
            other requests (the updates), go on.
        */
        void cancel();
        bool cancelled() const { return cancelled_.load(); }
        // Whether the relay named that route (poll, bans) and no refusal turned it off since.
        bool feature(const std::string& name);
        // The exchanges this client made with the relay, for the tests.
        unsigned long long requests() const { return requests_.load(); }

        long long deposit(const std::string& session, const std::string& box, const std::string& blob) override;
        std::vector<std::pair<long long, std::string>> collect(const std::string& session, const std::string& box,
            long long after) override;
        void put_chunk(const std::string& session, const std::string& object_id, size_t index,
            const std::string& bytes) override;
        bool get_chunk(const std::string& session, const std::string& object_id, size_t index,
            std::string& bytes) override;
        void drop_object(const std::string& session, const std::string& object_id) override;
        relay_space space(const std::string& session) override;
        void acknowledge(const std::string& session, const std::string& box, long long through) override;
        // One request: at most 4096 records and 4 MiB, which the caller splits beyond.
        void deposit_many(const std::string& session,
            const std::vector<std::pair<std::string, std::string>>& records) override;
        void drop_objects(const std::string& session, const std::vector<std::string>& object_ids) override;
        // One request where the relay named the route poll, the boxes one by one otherwise (0.10.0).
        relay_poll_answer poll(const std::string& session, const relay_poll_request& q) override;
        // 256 keys a request where the relay named the route bans, one request a key otherwise (0.10.0).
        void leave_many(const std::string& session, const std::vector<std::string>& key_ids) override;

    private:
        /*
            One exchange; with status, an answer 404 or 304 returns instead of throwing. if_none_match, when not
            empty, names the revision of an answer held, and etag receives the revision of the answer (0.10.0).
        */
        std::string call(const char* method, const std::string& route, const std::string& body,
            const char* content_type, size_t max_answer, int* status = nullptr,
            const std::string& if_none_match = std::string(), std::string* etag = nullptr);
        json call_json(const char* method, const std::string& route, const json& body);
        static void check_name(const std::string& value, const char* what);
        static void check_box(const std::string& box);

        std::string origin_, prefix_, token_;
        int timeout_;
        // The keys of joining by session, which the host sets and the thread of a runner reads (0.10.0).
        std::mutex join_keys_m_;
        std::map<std::string, std::string> join_keys_;
        // The pauses refusals of the relay asked for, by scope, which every thread of the client reads (0.10.0).
        struct block
        {
            std::chrono::steady_clock::time_point until;
            int status = 0;
            std::string code;
        };
        std::mutex blocked_m_;
        std::map<std::string, block> blocks_;
        // The directory of each infrastructure as the relay last gave it, with its revision (0.10.0).
        std::mutex directory_m_;
        std::map<std::string, std::pair<std::string, std::vector<session_entry>>> directories_;
        // The routes the relay named, and until when a refusal turned one off.
        std::set<std::string> features_;
        std::map<std::string, std::chrono::steady_clock::time_point> features_off_;
        std::atomic<unsigned long long> requests_{0};
        // The cancel of the installation, and the clients of its requests in flight that it stops (0.10.0).
        std::atomic<bool> cancelled_{false};
        std::mutex active_m_;
        std::set<std::shared_ptr<httplib::Client>> active_;
    };
}
}

#endif // ALBIREO_TRAINING_CORE_HTTP_RELAY_H_
