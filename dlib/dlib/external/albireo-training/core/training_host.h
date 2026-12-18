// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_TRAINING_HOST_H_
#define ALBIREO_TRAINING_CORE_TRAINING_HOST_H_

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include "../../albireo/common/json.h"
#include "adapters.h"
#include "checkpoint_store.h"
#include "compute.h"
#include "datasets.h"
#include "http_relay.h"
#include "journal.h"
#include "identity.h"
#include "round.h"
#include "session_runner.h"
#include "student_corpus.h"
#include "student_generation.h"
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
    (purge()), and the record of the subscription last; files that a program holds keep the end to take
    again, thirty times a minute apart, then wait among the leftovers (leftover_areas) that tick()
    purges every hour, and that a subscription to the same session purges first. A request to leave is
    written in the record too ("leaving"): the runner of the next start sends the unsubscription when
    the subscription left, and a subscription that never left this computer ends at once. A checkpoint
    out of its form ends its subscription here; one that the disk or DPAPI does not give is read again a
    while later (restart_seconds), three times at most. The master keeps its final state until its
    administrator exports it or purges it; a purge that stops before its end ("purging") is taken again
    by tick() every ten minutes, never restored, six times at most before its area joins the leftovers.
    Each installation registers its token on the relay at its first request, and again when the relay
    forgot it (401 unknown), which the relay does only for an installation that holds no session. The
    master keeps its checkpoint in an area of the workspace of its own (master_area()), so that this
    computer may also be a student of its own session.

    The secrets kept on disk (tokens, the identity of the master, records of the engines) go sealed by
    seal(), DPAPI for LocalSystem on Windows, in the folder of the state. No request to the relay is
    made under the lock of the host: the window and the status never wait for the relay. The purges run
    outside it too, with the corpora of Pseudalis that they remove through the local service of
    Pseudalis, but those of the uninstallation, which runs once the roles stopped (0.10.0).
*/

namespace albireo
{
namespace training
{
    /*
        What the window of a student tells of its teacher (D25): the model its engine gives, with the rule and the
        count of the teachers of its session, and where the generation stands. A teacher the generation has not taken
        yet has no state, nor any name, those of the former one left aside (0.11.0).
    */
    json student_teacher_view(const student_runner::status& engine, const student_generation::state& generation);

    // A relay that registers its installation when the relay says it does not know it, and asks again.
    class registering_relay : public relay
    {
    public:
        explicit registering_relay(std::unique_ptr<http_relay> inner) : inner_(std::move(inner)) {}
        http_relay& http() { return *inner_; }
        // Registers once now, and later whenever the relay forgot the installation.
        std::string ensure_registered();
        // The registrations that ended, failed or not, which a request reads before it leaves (0.10.0); one that the
        // stop of the scope of its own thread ended does not count.
        unsigned long long registrations() const;
        /*
            Registers the installation unless a registration ended since seen, as registrations() gave it (0.10.0):
            one at a time, no lock held across its request. A caller that finds one under way waits for it, by
            slices that the stop of the scope of its thread (stop_scope) and the cancel of the installation end,
            and takes its outcome, its failure included, rather than ask the relay again; a registration that the
            stop of the scope of its own thread ended leaves a waiter whose scope runs to register itself.
        */
        void register_since(unsigned long long seen);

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
        relay_poll_answer poll(const std::string& session, const relay_poll_request& q) override;
        void leave_many(const std::string& session, const std::vector<std::string>& key_ids) override;

        // Runs f, registering and running it once more when the relay forgot the installation.
        template <typename F>
        auto with_registration(F f) -> decltype(f())
        {
            // The registrations ended before the request left: one ended since answers its refusal (0.10.0).
            const unsigned long long seen = registrations();
            try
            {
                return f();
            }
            catch (const relay_failure& e)
            {
                if (e.status() != 401 || e.code() != "unknown")
                    throw;
            }
            register_since(seen);
            return f();
        }

    private:
        std::unique_ptr<http_relay> inner_;
        mutable std::mutex m_;
        std::condition_variable registered_cv_;
        bool registering_ = false;
        bool registered_ = false;
        unsigned long long ended_ = 0;
        std::exception_ptr failure_;   // the failure of the last registration, null after a success
        std::string installation_;
    };

    class metered_relay : public relay
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The relay of the student of this computer, bounded to the bytes its administrator lets it
                exchange in a day of UTC (local_policy::daily_transfer_mb): the messages it deposits and
                collects and the chunks of the objects it puts and gets count. An object is admitted whole
                before its first chunk (admit_object()): one that the rest of the day cannot take is refused
                (quota_refusal) before any of its bytes is spent, a sending of the outbox then withdrawn at once
                and a download waiting for the next day, and one that the quota of a whole day cannot take is
                refused for good. The messages pass, counted, so that a departure, a report or an answer never
                waits for the next day; the day may thus end a few messages or one object beyond its quota. 0
                sets no bound and counts all the same. The count of the day goes into the record of the host,
                whole at its stop, so that a restart keeps it.
        !*/
    public:
        metered_relay(relay& inner, std::function<long long()> clock, long long quota_bytes)
            : inner_(inner), clock_(std::move(clock)), quota_(quota_bytes) {}
        // The count of a day, from the record of the host, and the quota of a day in bytes, 0 for no bound.
        void set_used(long long day, long long bytes);
        void set_quota(long long bytes);
        // The day of UTC of the clock, and what it spent so far.
        long long day() const;
        long long used() const;
        long long quota() const;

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
        void admit_object(const std::string& session, long long bytes) override;
        // The messages of every box a poll read count, as those collect() reads (0.10.0).
        relay_poll_answer poll(const std::string& session, const relay_poll_request& q) override;
        void leave_many(const std::string& session, const std::vector<std::string>& key_ids) override;

    private:
        void count(long long bytes);
        relay& inner_;
        std::function<long long()> clock_;
        long long quota_;
        mutable std::mutex m_;
        long long day_ = -1, used_ = 0;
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
            The fingerprint this computer gives an architecture in place of architecture_fingerprint(), or "" for
            that one: a test makes a computer of another release so. Unset in the service.
        */
        std::function<std::string(const std::string& architecture)> architecture_fingerprint;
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
        /*
            Ends at once the reading of a document an inventory has under way (the collector of the service), once
            the corpus was cancelled at the end of a subscription or at its start again (0.10.0); empty when the
            reading ends on its own.
        */
        std::function<void()> end_inventory;
        // The documents of a folder of the master computer, as texts read and pseudonymized as the local policy
        // asks, for a session that brings the data of its master or trains its tokenizer on a folder (0.11.0);
        // empty when this computer offers none.
        std::function<std::vector<std::string>(const std::string& folder)> master_documents;
        /*
            Reads the export a new session takes up (master_request::start_from) through no link of its way, from
            the root of its path, bound bytes at most, as read_file_link_free() does; the service reads it as the
            account that chose it (D21). This process reads it when empty.
        */
        std::function<bool(const std::string& path, const std::string& root, std::string& bytes, uint64_t bound)>
            taken_model;
        // The dialogues the generation of this computer wrote for the session of its master (dialogue.h), split
        // between the shares, and the dialogues written beforehand (identity and policy of the models), which every
        // share carries; common_documents may stay empty.
        std::function<std::vector<std::string>()> generated_documents, common_documents;
        // The bytes of the sealed batches of the generation, which tell its size before it is read (0.2.0).
        std::function<long long()> generated_bytes;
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
        // The version of Pseudalis this computer runs, empty when it has none: a dataset kept between sessions holds
        // its fictive values, and goes when it changes (D15, corpus_processing()).
        std::function<std::string()> pseudalis_version;
        // Between two looks of a computer that takes part on its own for the open session of its master.
        long long availability_seconds = 300;
        // The seconds a document of this computer stays unread after its last change (corpus_builder::set_settle(),
        // 0.14.0): settle_seconds in the service, 0 in the tests that write their documents at once.
        long long settle_seconds = 0;
        // The similarity from which a document is a near duplicate (corpus_builder::set_near_duplicates(), 0.15.0):
        // near_duplicate_similarity in the service, 0 in the tests that write variants of one text.
        double near_duplicates = 0;
        /*
            The tokens the worker keeps at most for a subscription to the documents of this computer (0.15.0), 0 for
            no bound: a corpus beyond it reaches the worker a slice at a time (student_corpus::set_token_budget()).
        */
        long long worker_tokens = 0;
        // The generative models of the Albireo of this computer, with which a student writes the dialogues of a
        // distillation whose teachers its master lists (D25); empty where Albireo is not, and such a session is
        // then refused.
        teacher_services teachers;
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
        /*
            A folder of documents of this computer that the tokenizer of the session learns on (0.11.0), for an
            architecture of more than 256 tokens whose session trains its tokenizer: read as the data of a master
            is read, under the local policy of this computer and pseudonymized as it asks, its texts stay on this
            computer, the tokenizer alone reaching the students with the description of the session, so that a
            foundation on the documents of its students opens without data of its master and without dialogues of
            the teachers of Albireo. Empty: the tokenizer learns on the data or the dialogues of the session.
        */
        std::string tokenizer_folder;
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
        /*
            A distillation whose students write their dialogues (D25), of the objective "distillation": the
            teachers, models of the Albireo of the students with their weights, one to eight, the rule that gives
            each student its teacher ("draw" by the weights, or "assigned" by this master, each student drawing
            until its master assigns it one), and what each student writes with each teacher it receives
            (dialogues from 10 to 100000, languages, bound and temperature of an answer). The session then brings
            no data: a data_folder, when given, trains the tokenizer of the session alone, with the dialogues the
            generation of this computer wrote, and the models of the teachers reach no description, record or
            log. Empty: the session brings the dialogues of the generation of this computer.
        */
        std::vector<teacher_entry> teachers;
        std::string teacher_rule = "draw";
        distillation_settings generation;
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
        /*
            The synchronization by fragments (0.16.0, session_settings::fragments): each round synchronizes one of
            that many fragments of the parameters, from 1, every parameter at every round, to 64; the members keep
            the share fragment_mixing of their own values as they merge a fragment. Not with the exact aggregation of
            adapters.
        */
        long long fragments = 1;
        double fragment_mixing = 0;
        /*
            The scoring of the contributions of the students (D31): a student whose score stays under this bound,
            from 0 to 0.9, once three rounds asked it for an update leaves the session, as inactive when its
            absences alone put it there, its computer free to join again, and for harmful updates otherwise, its
            computer kept out of the pool until its administrator readmits it; 0 excludes no one, the pool
            showing the scores all the same.
        */
        double min_contribution = 0;
        /*
            The schema of the pool of this master the session runs (D23): its first session opens the default
            schema, which every computer of the pool joins unless its master assigns it elsewhere; a name opens
            another schema beside it, up to the sessions the grant of the operator allows. Empty for the default
            schema, or for the name of the title.
        */
        std::string schema;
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
        // The session its master moved it to (D23), which leaves aside the sessions its administrator left or
        // whose budget it spent, and asks the computer to take part on its own; never read from a request.
        bool moved = false;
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
                - The pool of this master (D23): every computer it heard of, assigned to a schema, each schema a
                  line of sessions, the default schema opened by the first session, the others by a name.
                - new_version() opens the next version of the schema of session under the rules of r (D24): a
                  session that starts from the state the schema reached, the former version paused, and keeps its
                  tokenizer; every member of the schema is moved to it once it runs, its computer subscribing
                  again without its administrator, its local policy deciding again and its privacy budget going
                  on from what it spent on the schema; a computer whose policy refuses the version stays in the
                  pool, which the window shows. The architecture, or the model of a session of adapters, stays
                  that of the schema, the same bytes. With reset_data, the version asks its students to purge the
                  datasets they keep for the schema (data_epoch of its description, D15). Returns the new session.
                - assign() sends the computer of that identity to the schema of session: a member or a request
                  of another schema is moved there at once, its computer joining without its administrator.
                - destroy_schema() ends a schema other than the default one: its members stop and purge, and
                  their computers join the default schema a day later.
                - An empty session names the current session of the default schema.
        !*/
        json new_version(const std::string& session, const master_request& r, bool reset_data = false);
        void assign(const std::string& identity, const std::string& session);
        void destroy_schema(const std::string& session);

        /*!
            ensures
                - is_master() tells whether this computer holds the identity of the master of its
                  infrastructure, which alone leads sessions; master_fingerprint() names that identity,
                  or the one this computer pinned when it was installed, in 64 hexadecimal digits.
                - become_master() draws the identity of a master on this computer, once: the private
                  half never leaves it, and the fingerprint returned is what the students of this
                  infrastructure pin. A computer that stopped leading takes back the identity it set aside,
                  under the same fingerprint (0.9.0). It throws when this computer already holds an identity
                  or pinned another one.
                - relinquish_master() makes this computer stop leading its infrastructure once its pool holds
                  no session (0.9.0): its identity is set aside, sealed with the record of the roles, for
                  become_master() to take back, and the computer then leads nothing and may follow a master.
                  It throws while this computer leads no infrastructure or its pool holds a session.
                - pin_master() records the identity a student takes its sessions from, and the acts of
                  succession and revocation published for it; it throws when this computer leads
                  sessions of its own, and replaces what was pinned otherwise.
        !*/
        bool is_master() const;
        // The identity in force for this computer, followed from what it pinned through the acts it holds.
        identity_state identity_in_force() const;
        std::string master_fingerprint() const;
        // The identifier the relay knows the installation of a role by, "master" or "student": 32 hexadecimal digits,
        // drawn with the token of the role at its first use and kept with it (0.9.0).
        std::string installation_id(const std::string& role_name);
        std::string become_master();
        void relinquish_master();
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
        // Gives the member of that key the teacher of that rank of the list of its session, -1 for the draw again,
        // in a distillation whose teachers this master assigns (master_engine::assign_teacher()).
        void assign_teacher(const std::string& key_id, long long rank);
        /*
            Names this computer for its master and sets whether it takes part on its own in the sessions of its
            master. may_widen false (a change made without the consent of an administrator, 0.10.0) leaves a computer
            kept out as it is: false then, nothing changed, when available would let it take part again.
        */
        bool set_computer(const std::string& name, bool available, bool may_widen = true);
        // The same, the name of the computer kept as it is, the one Windows gives it for a computer never named.
        bool set_available(bool available, bool may_widen = true);
        void pause_master(const std::string& session = std::string());
        void resume_master(const std::string& session = std::string());
        // Ends the session before its last round: every member stops and purges.
        void dissolve(const std::string& session = std::string());
        // The final state of an ended session and its report: parameters.bin, report.json.
        void export_bytes(std::string& parameters, std::string& report, const std::string& session = std::string());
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
            const std::function<void(const std::string&, unsigned long long)>& source_check = nullptr,
            const std::string& session = std::string());
        // Writes them in folder.
        void export_model(const std::string& folder, const std::string& session = std::string());
        // Purges the session of the master once it ended and its end reached the relay (waiting_for_relay
        // before); with force, at once, the relay told nothing (a relay gone for good).
        void purge_master(bool force = false, const std::string& session = std::string());

        // Subscribes the student; returns the session and its title.
        json join_session(const student_request& r);
        // Leaves the session: the master is told, and the subscription purges; asked again while the request waits
        // for the relay, throws waiting_for_relay. With force, the subscription purges at once, the master told
        // nothing (a relay gone for good).
        void leave(bool force = false);
        // The local policy the next subscription applies. A policy that changes has the datasets kept between
        // sessions purged (D15), the one of a subscription at its end.
        void set_policy(const local_policy& policy);
        /*
            As set_policy(), and for the subscription under way as well (0.10.0): a subscription whose session the
            policy no longer fits (policy_fit()) leaves it, its master told (policy_changed), and the reason comes
            back; one whose documents or protection change starts again under the new policy at the next tick
            (restart_student()), the budget it spent kept; a quota holds at once. Returns "" when the subscription
            stays or none runs. Holds the lock that the end of a join holds too.
        */
        std::string apply_policy(const local_policy& policy);
        // Why the subscription under way would leave its session under policy (policy_fit()), empty when it would
        // stay or none runs: the window says it before the policy is saved (0.10.0).
        std::string subscription_unfit(const local_policy& policy);
        /*
            The configuration of the students of this master (0.14.0, managed_configuration). set_managed() keeps it in
            the record of the roles under a revision above the former one and not below the time of now in seconds, so
            that a revision grows across a new installation of the master too, c whole, a part it leaves out given no
            more, and gives it to every session of the pool, whose members receive it sealed, each computer at its
            admission as well; it returns the revision, and throws while this computer leads no infrastructure, or
            schema_error when the configuration passes managed_configuration::max_bytes. managed() gives
            {"revision", "configuration"}, null before any.
        */
        long long set_managed(const managed_configuration& c);
        json managed();
        /*
            The configuration that the master this computer follows gives its students (0.14.0): the latest revision a
            subscription received, from the master it joined under, kept in the record of the roles under the identity
            this computer pinned, which the service applies to the settings of the computer while its administrator
            lets it follow its master (managed_received(): {"identity", "revision", "configuration", "received_at"},
            null when none came from the identity pinned, and on a computer that leads its infrastructure).
            set_managed_state() tells the master where that configuration stands on this computer, through the reports
            of the subscription under way and of each one that starts; it throws schema_error on a state out of the
            schema of a report. A state told belongs to the master pinned: pinning another one forgets it.
        */
        json managed_received();
        void set_managed_state(const json& state);
        /*
            The file a master gives the installation of its students (student_setup of identity.h, 0.14.0).
            student_setup_file() writes it on the master, signed by its identity, with the configuration of its students
            and relay when it is not the default address; it throws while this computer leads no infrastructure.
            take_student_setup() takes it on a student: the computer follows that master, its identity pinned when the
            computer follows none or another one (a successor of the master pinned is that master), takes part on its
            own, and keeps its configuration as one a subscription received. It throws std::invalid_argument, nothing
            changed, while the computer leads an infrastructure, or follows another master and holds a subscription,
            and std::runtime_error when the record cannot be written, which a later start may take again.
        */
        std::string student_setup_file(const std::string& relay);
        void take_student_setup(const student_setup& s);
        // Whether this computer takes part on its own in the sessions of its master (set_computer()).
        bool computer_available();
        // The identity of the master whose configuration of the students applies to this computer: the one it pinned,
        // none while it leads its infrastructure or follows no master (0.14.0).
        std::string followed_master();
        // A worker computes anew (0.10.0), a share of documents came or the corpus opened to a first inventory under
        // way, cut short or failed (0.11.0): the student runner steps at once instead of waiting for its backoff, at
        // the next tick when the lock of the host is held now.
        void worker_ready();
        /*
            How the storage of this computer stands (storage_state() of protection.h: ok, low or full), which the
            service reads every ten seconds and gives here on a change (0.10.0): the subscription under way, and
            each one that starts, tell it to their master, a worse state at once.
        */
        void set_storage(const std::string& state);
        /*
            The datasets a student keeps between the sessions of one schema of its master (D15): the documents of
            this computer, read under one policy, stay once a subscription ends, for the next subscription of that
            schema under that policy, until its master asks for a reset (the data_epoch of the schema of its
            description), its local policy changes, it goes unused for dataset_retention_days, more than
            max_datasets are kept, or its administrator purges them (this call). Purges every dataset no
            subscription uses, at the next ticks; returns their number.
        */
        size_t purge_datasets();

        /*!
            ensures
                - Takes one inventory of the documents of the computer for the subscription, through walk
                  and read (the collector in production), pseudonymized by pseudo as the policy of the
                  session asks; returns false when no subscription needs it.
                - folders, when given, are those of the account whose documents walk reads (D20): its
                  import folder decides the provenance of each document.
                - The worker receives the corpus at its next start or at its first request, and, while the
                  inventory runs, each share of documents it adds before its next round, a document that leaves
                  at its next call, once a minute at most (student_corpus, 0.11.0); a share, or a first inventory
                  cut short or failed, wakes a runner that waits.
                - serial, when not 0, names the corpus that corpus_policy() gave the policy of (0.10.0): a corpus
                  the subscription replaced since, its policy or its dataset changed, takes no inventory walked under
                  the former policy, and false is returned.
                - progress, when given, is told the counts of the inventory as it runs (0.11.0), on the thread of
                  the inventory, under no lock of the host.
        !*/
        bool update_corpus(const corpus_builder::walker& walk, const corpus_builder::reader& read,
            const corpus_builder::pseudonymizer& pseudo, const std::string& writer = std::string(),
            const corpus_builder::readiness& ready = corpus_builder::readiness(),
            corpus_builder::counts* counts = nullptr, const document_folders* folders = nullptr,
            unsigned long long serial = 0, const corpus_builder::progress& progress = corpus_builder::progress());
        /*
            The same with a resumable walk (0.15.0, corpus_builder::update()): an inventory stopped under digest is
            taken again by the next one under the same digest, after the last file it sealed; "" seals nothing.
        */
        bool update_corpus(const corpus_builder::resumable_walker& walk, const std::string& digest,
            const corpus_builder::reader& read, const corpus_builder::pseudonymizer& pseudo,
            const std::string& writer = std::string(), const corpus_builder::readiness& ready =
            corpus_builder::readiness(), corpus_builder::counts* counts = nullptr,
            const document_folders* folders = nullptr, unsigned long long serial = 0,
            const corpus_builder::progress& progress = corpus_builder::progress());
        // The policy the inventory of the subscription applies, and the area of its corpus (its dataset, or the
        // session for a subscription of an earlier release); false when there is no subscription, or one that
        // reads no document of this computer (a session on the data of its master). serial, when given, receives
        // the number of the corpus of the moment, for update_corpus().
        bool corpus_policy(effective_policy& policy, std::string& area, unsigned long long* serial = nullptr);
        // Seconds since the last inventory of the subscription, -1 when none was taken, -2 when no corpus is open
        // (no subscription, or one that starts again: an inventory waits for it, 0.10.0), 0 for a subscription that
        // reads no document of this computer.
        long long corpus_age();
        // The dataset of the corpus of the subscription, its area, which the counts of the collection belong to;
        // empty without a corpus open (0.11.0).
        std::string corpus_area();

        // Done by the service every few seconds: purges the subscriptions that ended, creates on the relay a
        // session whose creation it did not answer, closes on the relay the sessions that ended.
        void tick();
        /*
            The two halves of tick() (0.10.0), each made by one thread at a time, both at once on two threads of the
            service: tick_student() purges the subscription that ended, the datasets and the leftovers, follows the
            generation, counts the transfer, looks for the session of the master and starts a subscription again;
            tick_master() follows the sessions of the pool and creates, closes and purges them on the relay. tick()
            writes the events, then makes both.
        */
        void tick_student();
        void tick_master();
        // Keeps the configuration a subscription received from the master in force, a revision above the one kept
        // (0.14.0); part of tick_student().
        void follow_managed();
        /*
            The events of the roles, kept in the journal (0.10.0), its last events_kept: flush_events() writes there
            those told since its last call, in one transaction, which tick() and stop() do; clear_events() empties
            the list, here and in the journal, and the event that tells who emptied it opens the new one. The status
            carries the last fifty, and the count of the events told since the start ("events_told").
        */
        void flush_events();
        void clear_events(const std::string& who);
        // The window shows the installations of both roles ("installations"), the one of the master to give to
        // the operator of the relay, which issues its grant for it: the identifier the relay derives from the
        // token, which the host draws here when it has none yet, without contacting the relay; and what the
        // student exchanged with the relay in the day of UTC against the quota of its policy ("transfer": day,
        // used, quota, in bytes, 0 for no bound).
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
        /*
            A session of the master, one by schema and version of the pool (record_["masters"], by session): its
            checkpoint store, the engine restored before its session reaches the relay, its runner, and what is
            under way outside the lock. The caller holds m_.
        */
        struct master_slot
        {
            std::unique_ptr<workspace_checkpoint_store> store;
            std::unique_ptr<master_engine> pending;
            std::unique_ptr<master_runner> runner;
            bool publishing = false, closing = false;
            long long publish_retry_at = 0, close_retry_at = 0;
            // A restore that failed at the start of the roles, taken again from then on (0.2.0); 0 for none.
            long long restore_retry_at = 0;
            // A purge stopped before its end, taken again from then on, and the purges that left files (0.2.0).
            long long purge_retry_at = 0;
            int purge_tries = 0;
            bool ended = false;                 // as the last tick read it
            bool dissolving = false;            // a superseded version asked to end
            long long departures_seen = 0;      // the last departure of the engine whose assignment was released
        };
        std::map<std::string, std::unique_ptr<master_slot>> slots_;
        master_slot& slot(const std::string& session);
        json& masters();
        // The session a request names, the current session of the default schema for an empty one; throws when
        // this master holds no such session.
        std::string session_named(const std::string& named);
        // The session of a schema that runs, by its lineage: created on the relay, not ended, neither replaced nor
        // destroyed; empty for none. lineage_alive() tells whether a version of the schema remains, ended or not.
        std::string current_of(const std::string& lineage);
        bool lineage_alive(const std::string& lineage);
        /*
            Opens a session of the pool: a new schema, or the next version of the session supersedes from its
            state and tokenizer, on the container of digest base_digest for a schema of adapters. The checks of
            the pool are made again where the session is recorded, under the lock, and a version replaces its
            former one there.
        */
        json open_session(const master_request& r, const json& schema, const std::vector<float>* from_state,
            const std::string* from_tokenizer, const std::string& supersedes = std::string(),
            const std::string& base_digest = std::string());
        // Throws when the pool no longer takes the schema given (a name taken, a default schema already there, a
        // version replaced meanwhile); the caller holds m_.
        void check_schema(const json& schema, const std::string& supersedes);
        /*
            Applies the assignments of the pool to the requests and members of every session, from their
            snapshots when given; the caller holds m_. Kept in memory: a restart of the service starts again
            the day of waiting and the throttle of the moves, which only delays them.
        */
        void reconcile_pool(const std::map<std::string, master_runner::status>* snapshots = nullptr);
        std::map<std::string, long long> waiting_since_;   // requests by key, when first seen, under m_
        std::map<std::string, long long> moved_at_;        // moves asked, by key or identity and session
        std::set<std::string> tick_errors_;                // failures of the last tick, told once while they repeat
        // Gives the schema of a version that never ran back to the version it was to replace; the caller holds m_.
        void release_former(const std::string& version);
        // Refuses a store of the generation beyond what a session carries, before it is read (0.2.0).
        void check_generated_bytes();
        /*
            The areas whose purge left files a program held (0.2.0): purged again every hour by tick() until the
            workspace holds none of their files, kept in the record (leftover_areas); a subscription to the session
            of such an area purges it first, and is refused while files of it stay. The purges run outside m_, the
            areas under way in leftovers_busy_, a join of their session refused meanwhile. The callers of
            leave_for_later() and forget_leftover() hold m_; purge_area_now() runs without it and tells whether the
            area holds no file any more.
        */
        void leave_for_later(const std::string& area);
        bool forget_leftover(const std::string& area);
        bool purge_area_now(const std::string& area);
        void take_back_leftover(const std::string& area);
        void purge_leftovers();
        long long leftovers_retry_at_ = 0;
        std::set<std::string> leftovers_busy_;
        int finish_purge_tries_ = 0;
        // Removes the mark of a pause a version asked of session, from the record on disk first; the caller holds m_.
        void clear_version_mark(const std::string& session);
        // Starts the runner of a session the relay holds; the caller holds m_.
        void start_master_runner(const std::string& session, bool resume);
        /*
            A session of a master whose checkpoint is gone (a stop in the middle of a removal, a disk that lost it)
            cannot be restored: it is marked to purge, closed on the relay first, in place of a restore tried again
            every minute (0.9.0). True when it was so marked.
        */
        bool orphan_master(const std::string& session);
        /*
            What uninstall() removes once the roles stopped, which start() finishes when a stop cut it (0.9.0): false
            when a removal failed, the mark and the record kept for the next start.
        */
        bool remove_everything();
        // Creates on the relay the session the record names, outside the lock, then starts its runner.
        void publish_master(const std::string& session);
        /*
            Removes a session that the relay refused before writing anything of it, for its grant or for the line
            masters of its settings: its checkpoint, its orders, its record and its slot, a version giving its
            schema back; the files a program holds go with the purge of the leftovers (0.9.0). The caller holds no
            lock and marked the slot publishing: the files go outside the lock (0.10.0).
        */
        void withdraw_master(const std::string& session);
        void start_student(bool resume);
        dlib::parameter_layout layout_of(const std::string& architecture);
        /*
            The layout of an architecture as layout_of() gives it, its network built outside the lock when the
            caller holds none, the layout kept under it; and the fingerprint this release computes for the
            architecture on that layout (architecture_fingerprint()).
        */
        dlib::parameter_layout local_layout(const std::string& architecture);
        std::string local_architecture_fingerprint(const std::string& architecture);
        // The layout of the adapters of a subscription of adapters (its record), as the description of its session
        // gives it.
        dlib::parameter_layout adapter_layout_of(const json& subscription);
        // Purges the subscription whose end the record holds, outside the lock; false when there is none to purge.
        bool finish_student();
        // Records what a subscription spent of its budget for the schema of lineage, joined under the identity
        // pinned; the caller holds m_.
        void keep_spending(const std::string& lineage, const std::string& spending, const std::string& pinned);
        /*
            Why this computer does not join the session of a description, empty when it may: a schema whose budget
            it spent, and on its own accord (a look, a move) a schema its administrator left or a master whose
            schemas spent four budgets. Takes m_.
        */
        std::string schema_refusal(const json& description, const std::string& session, const local_policy& local,
            bool own_accord);
        /*
            Why the local policy keeps this computer out of the session of a description, empty when it fits (0.10.0):
            the rules of its master it cannot meet, a schema whose budget it spent, dialogues it does not write, the
            data of a master it does not take, documents it does not give, a noise beyond the secure aggregation.
            Takes m_.
        */
        std::string policy_fit(const json& description, const std::string& session, const local_policy& local);
        /*
            The part of apply_policy() that reaches the subscription under way (0.10.0): it leaves a session the
            policy no longer fits, or starts again under the policy when its documents or its protection change. start()
            calls it too for a policy the service saved that the record of the subscription does not hold yet, a stop
            or a power loss between the two. Takes m_.
        */
        std::string fit_subscription(const local_policy& policy);
        /*
            The subscription starts again under the local policy its administrator changed (apply_policy(), 0.10.0):
            its runner, its generation and its corpus stop outside m_, its checkpoint kept, and tick() starts it again;
            documents that change take a dataset of the new policy, read anew by the next inventory.
        */
        void restart_student();
        void close_master(const std::string& session);

        host_services services_;
        std::string folder_;
        mutable std::recursive_mutex m_;
        std::unique_ptr<installation> master_role_, student_role_;
        /*
            The relay of the student role, bounded to what the policy lets it exchange in a day (D31), made once
            with that role and kept as long as it: the runners of the subscriptions it outlives go through it.
            meter_transfer() gives it the quota of the policy and keeps its count in the record, under m_, whole
            at the stop of the service (whole).
        */
        std::unique_ptr<metered_relay> student_meter_;
        /*
            The installations a stop cancelled (0.10.0), kept as long as the host: a start that follows makes new ones
            (start()), and a thread that still names an old one fails its request rather than read what is gone.
        */
        std::vector<std::unique_ptr<installation>> cancelled_roles_;
        std::vector<std::unique_ptr<metered_relay>> cancelled_meters_;
        long long metered_saved_ = 0;
        metered_relay& student_meter();
        void meter_transfer(bool whole = false);
        json record_ = json::object();   // identity; masters: by session; student: session, keys...
        std::unique_ptr<workspace_checkpoint_store> student_store_;
        std::unique_ptr<student_runner> student_runner_;
        std::string storage_ = "ok";   // set_storage(), under m_
        std::map<std::string, dlib::parameter_layout> layouts_;   // by architecture, under m_
        // The containers of models of Albireo checked whole at a join, by path: digest, bytes and time of writing,
        // under m_.
        std::map<std::string, json> checked_models_;
        // The corpus of the subscription, whose inventories and feeds take turns under a lock of its own: the
        // host never waits for it under m_.
        std::shared_ptr<student_corpus> corpus_;
        long long corpus_at_ = 0;
        /*
            The generation of the dialogues of a subscription to a distillation whose students write them (D25),
            stopped with its runner and outside m_, its thread writing its events under m_. follow_generation()
            gives it the teacher of the engine and gives the engine its state once it tells of that teacher, at each
            tick.
        */
        std::unique_ptr<student_generation> generation_;
        void follow_generation();
        bool stopped_ = false;
        // The durable identity of this computer, drawn once, with the name and the availability its master sees.
        void ensure_computer();
        // The computers the session of this master heard of, kept across its sessions.
        void track_students(const std::string& session, const master_runner::status& s);
        // Writes in the record, and turns away from every session of the pool, the computers the engine of the
        // session turned away for harmful updates (D31) since their last readmission; true when the record changed.
        bool keep_contribution_bars(const std::string& session, const std::map<std::string, long long>& bars);
        // A computer that takes part on its own asks to join the open session of its master.
        void look_for_session();
        /*
            The caller holds m_. Whether this computer takes part on its own in the sessions of its master: its
            administrator keeps it available, and a computer that leads its infrastructure does so once its
            administrator joined one of its sessions from it, until that administrator leaves (0.10.0).
        */
        bool joins_on_its_own() const;
        /*
            Closes on the relay a session purged here alone ("to_close" of the record), one an hour for thirty days
            (0.10.0): its members stop instead of polling it until their lease ends. Outside m_ for its request.
        */
        void close_forgotten();
        long long forgotten_at_ = 0;   // under m_
        std::atomic<bool> worker_ready_{false};   // a wake of the student left to the next tick (worker_ready())
        // Why a subscription of this computer ended, for its next looks.
        void note_end(const std::string& session, const std::string& reason, bool left);
        long long next_look_at_ = 0;
        std::string last_look_;                    // what the last look found, for the window
        bool finishing_ = false;   // under way outside the lock
        long long finish_retry_at_ = 0, restart_student_at_ = 0;
        /*
            The count of the updates the runner of the student had sealed at the last event of tell_upload(), under m_,
            reset when a runner starts (0.12.0): tell_upload() writes an event for the last update a runner sealed
            since that event, at each tick and once a runner that leaves the host stopped.
        */
        unsigned long long upload_told_count_ = 0;
        void tell_upload(const student_runner& runner);
        /*
            The datasets kept between sessions (D15), in the record ("datasets", core/datasets.h).
            assign_dataset() gives a subscription about to be written its dataset, under m_, for a session that
            reads documents of this computer; release_dataset() keeps it once the subscription ended, or sets it to
            purge when the local policy changed meanwhile. purge_datasets_due() purges one dataset waiting for it
            at each tick, outside m_, and sets to purge those unused for dataset_retention_days.
        */
        void assign_dataset(json& subscription, const local_policy& local);
        // What a dataset is read with now (corpus_processing()).
        std::string processing() const;
        void release_dataset(const json& subscription);
        void purge_datasets_due();
        std::string secret();
        // The number of the corpus of the subscription, one more each time a corpus opens (corpus_policy()).
        unsigned long long corpus_serial_ = 0;
        // The turn of the sessions left to close on the relay (close_forgotten()).
        size_t forgotten_turn_ = 0;
        std::vector<std::string> events_;   // the last actions, for the window
        // The events told and not written to the journal yet (flush_events()), with their time, and the count of the
        // events told since the start of the host.
        std::vector<std::pair<long long, std::string>> unsaved_events_;
        long long events_told_ = 0;
        // The last event this host told, which the next one is compared with, and whether its first stop wrote its
        // last events to the journal, after which none goes there.
        std::string last_told_;
        bool events_closed_ = false;
        // One writing of the events at a time, so that they reach the journal in their order; taken before m_.
        std::mutex events_flush_m_;
        // Tells an event, kept as one line of text (albireo::log_text(), 0.19.0).
        void event(const std::string& told);
    };
}
}

#endif // ALBIREO_TRAINING_CORE_TRAINING_HOST_H_
