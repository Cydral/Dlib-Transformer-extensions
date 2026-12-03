// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_TRAINING_HOST_H_
#define ALBIREO_TRAINING_CORE_TRAINING_HOST_H_

#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "../../albireo/common/json.h"
#include "adapters.h"
#include "checkpoint_store.h"
#include "compute.h"
#include "http_relay.h"
#include "journal.h"
#include "identity.h"
#include "round.h"
#include "session_runner.h"
#include "student_corpus.h"
#include "workspace.h"

/*
    The roles of a computer as the service holds them: the session of its master and the subscription
    of its student, each under an installation of its own on the relay, kept across the restarts of the
    service.

    A master creates its session in this order, each step written before the next: the engine and its
    keys, checkpointed; the record of the host, which names the session; the session on the relay, under
    a name the master chose, so that a creation cut short is made again under the same name, by tick()
    while the relay does not answer; then its runner. A student finds the session of the master it
    pinned under the lookup identifier the fingerprint of that master derives, opens its description
    against that identity, takes from it the keys of the master and the settings of the session, and
    subscribes through its runner, the keys of its engine checkpointed before its
    subscription leaves. The privacy of a student is the intersection of the local policy of the
    computer and of the rules of its master (intersect()): the larger noise, the smaller budget.

    A subscription that ends is purged by tick(), outside the lock of the host, in this order: the end
    is written in the record of the host first ("ended"), so that the next start finishes a purge cut
    short and takes no new subscription; then the inventory under way is cancelled, the runner stops,
    the checkpoint goes, then what the session produced in the workspace and the corpus of Pseudalis
    (purge()), and the record of the subscription last. A request to leave is written in the record
    too ("leaving"): the runner of the next start sends the unsubscription when the subscription
    left, and a subscription that never left this computer ends at once. A checkpoint out of its form
    ends its subscription here; one that the disk or DPAPI does not give is read again a while later
    (restart_seconds), three times at most. The master keeps its final state until its administrator
    exports it or purges it. Each installation registers its token on the relay at its first request,
    and again when the relay forgot it (401 unknown), which the relay does only for an installation
    that holds no session. The master keeps its checkpoint in an area of the workspace of its own
    (master_area()), so that this computer may also be a student of its own session.

    The secrets kept on disk (tokens, the identity of the master, records of the engines) go sealed by
    seal(), DPAPI for LocalSystem on Windows, in the folder of the state. No network request is made
    under the lock of the host: the window and the status never wait for the relay.
*/

namespace albireo
{
namespace training
{
    // A relay that registers its installation when the relay says it does not know it, and asks again.
    class registering_relay : public relay
    {
    public:
        explicit registering_relay(std::unique_ptr<http_relay> inner) : inner_(std::move(inner)) {}
        http_relay& http() { return *inner_; }
        // Registers once now, and later whenever the relay forgot the installation.
        std::string ensure_registered();

        long long deposit(const std::string& session, const std::string& box, const std::string& blob) override;
        std::vector<std::pair<long long, std::string>> collect(const std::string& session, const std::string& box,
            long long after) override;
        void put_chunk(const std::string& session, const std::string& object_id, size_t index,
            const std::string& bytes) override;
        bool get_chunk(const std::string& session, const std::string& object_id, size_t index,
            std::string& bytes) override;
        void drop_object(const std::string& session, const std::string& object_id) override;
        void join(const std::string& session, const std::string& key_id) override;
        void leave(const std::string& session, const std::string& key_id) override;
        relay_space space(const std::string& session) override;
        void acknowledge(const std::string& session, const std::string& box, long long through) override;
        void deposit_many(const std::string& session,
            const std::vector<std::pair<std::string, std::string>>& records) override;
        void drop_objects(const std::string& session, const std::vector<std::string>& object_ids) override;

        // Runs f, registering and running it once more when the relay forgot the installation.
        template <typename F>
        auto with_registration(F f) -> decltype(f())
        {
            try
            {
                return f();
            }
            catch (const relay_failure& e)
            {
                if (e.status() != 401 || e.code() != "unknown")
                    throw;
            }
            {
                std::lock_guard<std::mutex> lock(m_);
                registered_ = false;
            }
            ensure_registered();
            return f();
        }

    private:
        std::unique_ptr<http_relay> inner_;
        std::mutex m_;
        bool registered_ = false;
        std::string installation_;
    };

    // A request that waits for the relay to be told something first: with force, it is done on this computer alone.
    class waiting_for_relay : public std::runtime_error
    {
    public:
        explicit waiting_for_relay(const std::string& what) : std::runtime_error(what) {}
    };

    struct host_services
    {
        // Seal and open the secrets the host keeps on disk; open() throws for what seal() did not write.
        std::function<std::string(const std::string&)> seal, open;
        // A client of the relay for the token of an installation.
        std::function<std::unique_ptr<http_relay>(const std::string& token)> connect;
        // Seconds since 1970.
        std::function<long long()> clock;
        // The layout and the initial parameters of an architecture, drawn from a seed, for a master.
        std::function<void(const std::string& architecture, unsigned long seed, dlib::parameter_layout& layout,
            std::vector<float>& parameters)> initial_model;
        /*
            The models of the Albireo of this computer that a session of adapters fine-tunes: the path of
            the container of the model of an identifier among those Albireo installed, for a master
            (base_model_path, which throws std::runtime_error with the reason otherwise), and the path of
            the container of these bytes, found by their SHA-256 in hexadecimal and their size, or "", for
            a student (find_base_model, which throws std::runtime_error when Albireo does not answer).
            Absent where Albireo is not.
        */
        std::function<std::string(const std::string& id)> base_model_path;
        std::function<std::string(const std::string& digest, long long bytes)> find_base_model;
        // The worker that computes the model of the student, and the generation of the worker of the moment.
        worker_client* worker = nullptr;
        const std::atomic<unsigned long>* generation = nullptr;
        // Gives the worker the tokenizer and the corpus of the session of the student (worker_trainable); when
        // empty, the host gives the corpus that update_corpus() builds.
        std::function<void(worker_client&, const std::string& session)> feed;
        // The local policy of the computer, which the rules of each master can only restrict.
        local_policy policy;
        // Removes what an area of the workspace holds besides a checkpoint, and for the session of a student
        // the corpus of Pseudalis: its files of the workspace and its documents.
        std::function<void(const std::string& area)> purge;
        // The documents of a folder of the master computer, as texts read and pseudonymized as the local policy
        // asks, for a session that brings the data of its master; empty when
        // this computer offers none.
        std::function<std::vector<std::string>(const std::string& folder)> master_documents;
        // The dialogues the generation of this computer wrote for the session of its master (dialogue.h), split
        // between the shares, and the dialogues written beforehand (identity and policy of the models), which every
        // share carries; common_documents may stay empty.
        std::function<std::vector<std::string>()> generated_documents, common_documents;
        // The workspace and its journal, which keep the parts of the checkpoints.
        workspace* ws = nullptr;
        journal* j = nullptr;
        // Between two steps with nothing to do: the master, and the student before its master tells.
        double master_poll_seconds = 60;
        double student_poll_seconds = 600;
        double retry_seconds = 60;             // first bound of the backoff of the runners after a failure
        // Before a subscription whose start failed, or whose checkpoint could not be read, starts again.
        long long restart_seconds = 300;
        // The name of this computer, which its master sees until its administrator names it otherwise.
        std::function<std::string()> computer_name;
        // Between two looks of a computer that takes part on its own for the open session of its master.
        long long availability_seconds = 300;
    };

    struct master_request
    {
        std::string title = "Albireo-Training";
        std::string architecture = "cygnus-test";
        std::string grant;                         // of the operator of the relay for this installation
        std::string terms;
        long long rounds = 10;
        long long inner_steps = 20;
        long long round_seconds = 3600;
        long long min_students = 1;
        /*
            Whether the requests of subscription are taken at once. The master of an infrastructure sees
            its students come and assigns each one to its session: nothing takes part in a session that
            its master did not admit.
        */
        bool automatic = false;
        unsigned long seed = 1;
        // A folder of documents of this computer: the session brings them, split into shares that its students
        // train on, and the students read none of their own. Empty for a session on the documents of its
        // students.
        std::string data_folder;
        long long data_shares = 0;                 // 0: as many as min_students, within the documents
        // "foundation", or "distillation": the session then brings the dialogues that the generation of this
        // computer wrote with the generative models of Albireo (generated_documents of the services), beside
        // the documents of data_folder if one is given.
        /*
            "foundation" trains a form of the series from nothing, "distillation" on the dialogues that the
            generation of this computer wrote, and "fine_tuning" takes up a model a session exported
            (start_from, the parameters.bin of an export of the same architecture) and goes on training it,
            which adapts it to the documents of the session.
        */
        std::string objective = "foundation";
        std::string start_from;
        /*
            A session of adapters, of the objective "fine_tuning": the identifier of a model the Albireo of
            this computer installed, whose container the session leaves as it is while its students train
            the adapters of its projections under the plan given, from the model as the container holds
            it. The architecture is then that of the container, and the session takes up no export. Empty
            for a session of an architecture of the component.
        */
        std::string base_model;
        adapter_settings adapters;
        /*
            The clipping norm of the session follows the updates of its students: each says whether its
            update stayed under the norm, and the master moves the norm towards the median of what they
            send.  A fixed norm clips too much at the start of a session and too little later.  A round
            moves the norm only once it has heard three answers or more, so a session that waits for fewer
            students than that keeps the norm it opened with whatever this asks.  On the documents of its
            computer a student noises that answer and counts it in its privacy budget, which such a session
            then spends about twice as fast per round.
        */
        bool adaptive_clipping = true;
        /*
            The secure aggregation of the updates (core/secagg.h): this master reads sums of the updates of each
            round, never one by itself, as long as its students follow the protocol. It applies to a session on
            the documents of its students, which waits for three of them a round at least, keeps the clipping
            norm it opens with (adaptive_clipping does not apply), and costs each round three exchanges more and
            four bytes for each value a student sends. secure_noise_limit bounds the noise multiplier a student
            declares, from 0 to 100: a computer whose protection asks more does not join the session, and the
            lower the limit, the less room a student has to hide an update out of its bounds in the noise. 13,
            the strong protection of a computer, by default.
        */
        bool secure_aggregation = false;
        double secure_noise_limit = 13;
        // Throws schema_error on a value out of its bounds.
        static master_request from_json(const json& value);
    };

    struct student_request
    {
        // The session to join, or empty for the last one the master of this infrastructure opened.
        std::string session;
        subscription_offer offer;
        training_options training;
        // A look of the computer on its own, which leaves aside the sessions that turned it away lately and
        // those its administrator left; never read from a request.
        bool automatic = false;
        static student_request from_json(const json& value);
    };

    class training_host
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The master and the student of this computer (see above). Its methods are safe to
                call from several threads; each one throws std::runtime_error, with a message for the
                window, when the request cannot be taken, and once stop() was called, so that a host
                being replaced writes nothing more.
        !*/
    public:
        training_host(const host_services& services, const std::string& state_folder);
        ~training_host();

        // Restores the session and the subscription of the last run, and starts their runners.
        void start();
        // Stops the runners; their checkpoints stay for the next start().
        void stop();

        /*!
            ensures
                - Creates the session of the master and returns its name. A relay that does not answer
                  fails the request, and tick() creates the session once it answers; a relay that
                  refuses it leaves it to be purged.
            throws
                - std::runtime_error when this computer holds no identity of a master (is_master()).
        !*/
        json create_session(const master_request& r);

        /*!
            ensures
                - is_master() tells whether this computer holds the identity of the master of its
                  infrastructure, which alone leads sessions; master_fingerprint() names that identity,
                  or the one this computer pinned when it was installed, in 64 hexadecimal digits.
                - become_master() draws the identity of a master on this computer, once: the private
                  half never leaves it, and the fingerprint returned is what the students of this
                  infrastructure pin. It throws when this computer already holds an identity or pinned
                  another one.
                - pin_master() records the identity a student takes its sessions from, and the acts of
                  succession and revocation published for it; it throws when this computer leads
                  sessions of its own, and replaces what was pinned otherwise.
        !*/
        bool is_master() const;
        // The identity in force for this computer, followed from what it pinned through the acts it holds.
        identity_state identity_in_force() const;
        std::string master_fingerprint() const;
        std::string become_master();
        void pin_master(const std::string& fingerprint, const std::vector<std::string>& acts);
        void accept(const std::string& key_id);
        void decline(const std::string& key_id);
        /*!
            ensures
                - exclude() turns the computer of that key away: a request goes, a member leaves with
                  its update of the round under way, and the computer's next requests, in this session
                  and the next ones, go without reaching the window, until readmit() names its identity.
                - set_computer() names this computer for its master and says whether it takes part on
                  its own: a computer that follows a master and takes part looks for the open session of
                  that master every availability_seconds and asks to join it, its master assigning it.
                - pause_master() and resume_master() hold and release the rounds of the session of this
                  master; its members keep their place and their data.
        !*/
        void exclude(const std::string& key_id);
        void readmit(const std::string& identity);
        void set_computer(const std::string& name, bool available);
        void pause_master();
        void resume_master();
        // Ends the session before its last round: every member stops and purges.
        void dissolve();
        // The final state of an ended session and its report: parameters.bin, report.json.
        void export_bytes(std::string& parameters, std::string& report);
        /*
            ensures
                - For an ended session of adapters, writes at path a copy of the container of its model whose
                  weights carry the adapters of its final state, which Albireo imports as any model, and
                  returns true; returns false for a session of another kind.
                - source_check, when given, is called with the path of the container and a bound of the bytes
                  of the merged copy (merged_model_bound), before the container is read whole: the service
                  checks there that the client of the export may read it itself and has the room of the copy.
            throws
                - std::runtime_error when the container of the model is no longer the one the session took up,
                  and what source_check throws.
        */
        bool export_merged_model(const std::string& path,
            const std::function<void(const std::string&, unsigned long long)>& source_check = nullptr);
        // Writes them in folder.
        void export_model(const std::string& folder);
        // Purges the session of the master once it ended and its end reached the relay (waiting_for_relay
        // before); with force, at once, the relay told nothing (a relay gone for good).
        void purge_master(bool force = false);

        // Subscribes the student; returns the session and its title.
        json join_session(const student_request& r);
        // Leaves the session: the master is told, and the subscription purges; asked again while the request waits
        // for the relay, throws waiting_for_relay. With force, the subscription purges at once, the master told
        // nothing (a relay gone for good).
        void leave(bool force = false);
        // The local policy the next subscription applies: a subscription keeps the one it joined with.
        void set_policy(const local_policy& policy);
        // Whether a subscription runs or ends here, whose policy is frozen.
        bool has_subscription();

        /*!
            ensures
                - Takes one inventory of the documents of the computer for the subscription, through walk
                  and read (the collector in production), pseudonymized by pseudo as the policy of the
                  session asks; returns false when no subscription needs it.
                - The worker receives the corpus at its next start or at its first request.
        !*/
        bool update_corpus(const corpus_builder::walker& walk, const corpus_builder::reader& read,
            const corpus_builder::pseudonymizer& pseudo, const std::string& writer = std::string(),
            const corpus_builder::readiness& ready = corpus_builder::readiness(),
            corpus_builder::counts* counts = nullptr);
        // The policy the inventory of the subscription applies; false when there is no subscription, or one that
        // reads no document of this computer (a session on the data of its master).
        bool corpus_policy(effective_policy& policy, std::string& session);
        // Seconds since the last inventory of the subscription, -1 when it has none or none was taken, 0 for a
        // subscription that reads no document of this computer.
        long long corpus_age();

        // Done by the service every few seconds: purges the subscriptions that ended, creates on the relay a
        // session whose creation it did not answer, closes on the relay the sessions that ended.
        void tick();
        // The window shows the installations of both roles ("installations"), the one of the master to give to
        // the operator of the relay, which issues its grant for it: the identifier the relay derives from the
        // token, which the host draws here when it has none yet, without contacting the relay.
        json status();

        /*!
            ensures
                - Ends both roles for the uninstallation: the session of the master is dissolved and the
                  subscription left, their messages given wait_seconds at most to reach the relay, the
                  session dissolved then closed on the relay; then before_stop() is called (the service
                  ends there the requests to the relay still in progress), the runners stop and both
                  roles purge whatever reached the relay: checkpoints, areas of the workspace, corpus of
                  Pseudalis, the record of the host, the tokens of the installations and the secret of
                  the corpora. Returns what was told to the relay ("master_told", "student_told": true
                  as well for a role the relay never held, a session whose creation got no answer
                  being closed on the relay as well).
                - The host is stopped afterwards.
        !*/
        json uninstall(int wait_seconds, const std::function<void()>& before_stop = nullptr);

    private:
        struct installation;
        installation& role(const std::string& name);
        void save_record();
        void load_record();
        void check_running() const;
        std::unique_ptr<workspace_checkpoint_store> store_for(const std::string& role, const std::string& session);
        // Starts the runner of a session the relay holds; the caller holds m_.
        void start_master_runner(bool resume);
        // Creates on the relay the session the record names, outside the lock, then starts its runner.
        void publish_master();
        void start_student(bool resume);
        dlib::parameter_layout layout_of(const std::string& architecture);
        // The layout of the adapters of a subscription of adapters (its record), as the description of its session
        // gives it.
        dlib::parameter_layout adapter_layout_of(const json& subscription);
        // Purges the subscription whose end the record holds, outside the lock; false when there is none to purge.
        bool finish_student();
        void close_master();

        host_services services_;
        std::string folder_;
        mutable std::recursive_mutex m_;
        std::unique_ptr<installation> master_role_, student_role_;
        json record_ = json::object();   // identity; master: session, title...; student: session, keys...
        std::unique_ptr<workspace_checkpoint_store> master_store_, student_store_;
        std::unique_ptr<master_engine> pending_master_;   // restored, its session not yet on the relay
        std::unique_ptr<master_runner> master_runner_;
        std::unique_ptr<student_runner> student_runner_;
        std::map<std::string, dlib::parameter_layout> layouts_;   // by architecture, under m_
        // The containers of models of Albireo checked whole at a join, by path: digest, bytes and time of writing,
        // under m_.
        std::map<std::string, json> checked_models_;
        // The corpus of the subscription, whose inventories and feeds take turns under a lock of its own: the
        // host never waits for it under m_.
        std::shared_ptr<student_corpus> corpus_;
        long long corpus_at_ = 0;
        bool stopped_ = false;
        // The durable identity of this computer, drawn once, with the name and the availability its master sees.
        void ensure_computer();
        // The computers the session of this master heard of, kept across its sessions.
        void track_students(const master_runner::status& s);
        // A computer that takes part on its own asks to join the open session of its master.
        void look_for_session();
        // Why a subscription of this computer ended, for its next looks.
        void note_end(const std::string& session, const std::string& reason, bool left);
        long long next_look_at_ = 0;
        std::string last_look_;                    // what the last look found, for the window
        bool finishing_ = false, publishing_ = false, closing_ = false;   // under way outside the lock
        long long finish_retry_at_ = 0, publish_retry_at_ = 0, close_retry_at_ = 0, restart_student_at_ = 0;
        std::string secret();
        std::vector<std::string> events_;   // the last actions, for the window
        void event(const std::string& what);
    };
}
}

#endif // ALBIREO_TRAINING_CORE_TRAINING_HOST_H_
