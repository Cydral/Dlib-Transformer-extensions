// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_SESSION_RUNNER_H_
#define ALBIREO_TRAINING_CORE_SESSION_RUNNER_H_

#include <atomic>
#include <condition_variable>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "compute.h"
#include "round.h"

/*
    The student side of a session as the service runs it: a thread that steps the student engine
    against the relay, its trainable computed by the worker, and what the window shows of it.

    The worker may end and be started again by the service at any time: the service then resets the
    client and moves the generation it shares with the runner, and the trainable gives the worker of
    the new generation the tokenizer, the corpus and the model again, while the engine reads again
    what it was reading (unavailable::transient()). A step that meets a relay or a worker that fails
    waits with an exponential backoff and full jitter, never less than the pause the relay gave; a step
    with nothing to do waits for the pause the master published, the end of a round its cohort leaves
    this member out of, or the pause the relay gave to an update waiting for room, drawn within a fifth
    of it so that thousands of members do not poll together.
*/

namespace albireo
{
namespace training
{
    class worker_trainable : public trainable
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The trainable of a session on the worker of the moment. Before each call it makes sure
                that the worker of the current generation holds the model, built on the corpus of the
                current revision (revision(), when given): if not, feed() gives it the tokenizer and
                the corpus (send_tokenizer(), send_text()), which replace what it held, and the model
                is built anew. The texts added to the corpus (additions(), when given, 0.11.0) reach
                the worker in the same way, but at the start of a computation alone
                (begin_computation()), so that a round under way keeps the texts it started with; a
                revision that grows, a text leaving the corpus, feeds it at the next call. The texts
                added reach a model that reads its corpus without building it anew (append(), 0.15.0),
                and a corpus larger than the bound of the worker comes a slice at a time: the steps
                tell the tokens they train (trained()), which the corpus counts for its slice, and the
                next slice comes (next_slice()) at the start of a computation once the count reached
                the tokens of the slice (slice_done()). Every call throws worker_failure while no
                worker answers, and a call that needs the parameters throws it, transient, until they
                are set on a model built anew.
        !*/
    public:
        // adapters: the plan of a session of adapters, whose container the feed names; null for an architecture.
        worker_trainable(worker_client& client, const std::atomic<unsigned long>& generation,
            std::function<void(worker_client&)> feed, const std::string& architecture_id,
            const training_options& options, std::function<unsigned long()> revision = nullptr,
            std::shared_ptr<const adapter_settings> adapters = nullptr,
            std::function<unsigned long()> additions = nullptr,
            std::function<bool(worker_client&)> append = nullptr, std::function<bool()> slice_done = nullptr,
            std::function<void()> next_slice = nullptr, std::function<void(double)> trained = nullptr);

        // Loads the model on the worker of the current generation if it does not hold it yet.
        void ensure();

        dlib::parameter_layout layout() override;
        void get_parameters(std::vector<float>& out) override;
        void set_parameters(const std::vector<float>& in) override;
        double train_step(std::vector<float>* squares) override;
        double train_steps(long long count, long long curvature_every, std::vector<float>* squares) override;
        double evaluation_loss() override;
        double tokens_per_step() override;
        // The texts added since the last feed reach the worker at the next call (0.11.0).
        void begin_computation() override;
        // Kept here and given to the model of every worker, so that a worker started again trains the same blocks.
        void select_blocks(const std::vector<bool>& trained) override;

    private:
        void ensure_primed();

        worker_client& client_;
        const std::atomic<unsigned long>& generation_;
        std::function<void(worker_client&)> feed_;
        std::string architecture_;
        training_options options_;
        std::function<unsigned long()> revision_;
        std::shared_ptr<const adapter_settings> adapters_;
        std::function<unsigned long()> additions_;
        std::function<bool(worker_client&)> append_;
        std::function<bool()> slice_done_;
        std::function<void()> next_slice_;
        std::function<void(double)> trained_tokens_;
        std::unique_ptr<remote_trainable> remote_;
        std::vector<bool> trained_;     // the blocks the steps train, empty for all of them
        unsigned long loaded_ = 0, fed_ = 0, fed_additions_ = 0;
        bool renew_ = false;    // the texts added since the last feed are due at the next call
        dlib::parameter_layout layout_;
        bool built_ = false;
        bool primed_ = false;   // the parameters were set on the worker of this generation
    };

    struct student_session
    {
        std::string session;
        std::string master_sign_der, master_agree_der;
        session_settings settings;
        student_privacy privacy;
        std::string architecture;
        // The plan of a session of adapters (architecture "adapters"), null otherwise.
        std::shared_ptr<const adapter_settings> adapters;
        training_options training;
        subscription_offer offer;
        unsigned long seed = 1;
        double poll_seconds = 600;             // between two steps with nothing to do, before the master tells
        double retry_seconds = 60;             // first bound of the backoff after a failure
        double retry_ceiling_seconds = 1800;   // largest bound of the backoff
        // Where the engine keeps its checkpoint, before anything it decides leaves (restore()).
        checkpoint_store* store = nullptr;
        // The revision of the corpus, which grows when a text leaves it: the worker then receives it again
        // (worker_trainable). Empty for a corpus that never changes.
        std::function<unsigned long()> corpus_revision;
        // The texts added to the corpus, a count that grows with them (0.11.0): the worker receives the corpus
        // again before the next round computes. Empty for a corpus that never grows.
        std::function<unsigned long()> corpus_additions;
        /*
            The texts added, given to the worker after its load without building its model anew, true when they
            went (0.15.0); the tokens the steps trained, which the corpus counts for the slice the worker holds;
            whether the count reached the tokens of that slice, false when the worker holds the whole corpus; and
            the move to the next slice, which the next feed gives. Empty for a corpus that does neither.
        */
        std::function<bool(worker_client&)> corpus_append;
        std::function<void(double)> corpus_trained;
        std::function<bool()> corpus_slice_done;
        std::function<void()> corpus_next_slice;
        // The session brings the data of its master; the bytes of the share the student takes, 0 to refuse it;
        // and what receives the share when it comes, and again when the engine is restored with it.
        bool master_data = false;
        long long data_limit = 0;
        std::function<void(student_engine::documents_ptr)> data_receiver;
        // The SHA-256 of the tokenizer the description of the session gives, empty for byte tokens, and who
        // receives the tokenizer once it comes with the state.
        std::string tokenizer_digest;
        std::function<void(student_engine::tokenizer_ptr)> tokenizer_receiver;
        // The layout of the architecture, given for a student that subscribes before its corpus exists (the share
        // of the data of its master); empty to take the layout of the model the worker builds on the corpus.
        dlib::parameter_layout layout;
        // The privacy this computer spent on earlier sessions of the same schema, serialized, which a new engine
        // goes on from (student_engine::set_prior_spending()); an engine restored holds it in its checkpoint.
        std::string prior_spending;
    };

    class student_runner
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                A subscription run by a thread of its own: start() subscribes once the worker holds
                the model, then steps the engine until the membership ends and what it decided to
                send has left; a relay that refuses the membership for good ends it too
                ("join_refused"), and so does a worker that refuses the session for good before the
                subscription left ("worker_refused"). stop() ends the thread at its next wait,
                cancelling the requests the worker computes until it has; the engine is gone with
                it. A request to the relay in progress runs to its end (minutes for a chunk on a
                slow link): a service that stops first calls albireo::http_cancel_all(), which stops
                it at once. clock() gives the time in seconds since 1970. With a store, the engine
                checkpoints there first, its keys before its subscription; restore(), before start(),
                takes the engine of the last checkpoint, its subscription asked again when it had not
                left.
        !*/
    public:
        student_runner(relay& r, worker_client& client, const std::atomic<unsigned long>& generation,
            std::function<void(worker_client&)> feed, const student_session& session,
            std::function<long long()> clock);
        ~student_runner();

        // Throws when the checkpoint of the store cannot be read; the privacy of the engine restored is made at
        // least as strict as the one of the session (student_engine::restrict_privacy()).
        void restore();
        void start();
        void stop();
        // Wakes the thread before the end of its wait, when the service knows there is something to do.
        void wake();
        // How the storage of the computer stands (storage_state()), which the daily report tells the master (0.10.0):
        // a state worse than the one the last report carried wakes the thread and leaves at once, once the member is
        // accepted; any other change waits for the next step.
        void set_storage(const std::string& state);
        // Where the generation of the dialogues of a distillation stands on this computer, which a report tells the
        // master at the next step (student_engine::set_teacher_state()); a change wakes the thread.
        void set_teacher_state(const std::string& state, const std::string& reason, long long dialogues);
        // Where the configuration of the students its master gives stands on this computer, which a report tells the
        // master (student_engine::set_managed_state(), 0.14.0); a change wakes the thread. A state out of its schema
        // throws schema_error and changes nothing.
        void set_managed_state(const json& state);
        // Leaves the session at the next step of the thread: the master receives the reason, the relay
        // forgets the membership, and the runner ends once that has left. A subscription that never left
        // this computer ends at once.
        void leave(const std::string& reason);

        struct status
        {
            bool running = false;
            bool accepted = false;
            bool stopped = false;              // the membership ended
            bool finished = false;             // ended, and nothing left to send
            std::string end_reason;
            std::string moved_to;              // the session of the pool a move sends this computer to
            long long round = 0;
            std::string digest;                // of the state the student holds
            double epsilon = 0;
            // The budget of this subscription, from the policy it started under, and the clipping norm of the
            // session as the student knows it: what the window shows of the privacy of the computer.
            double epsilon_max = 0;
            double clip_norm = 0;
            size_t queued = 0;
            std::string last_error;
            double local_loss = std::numeric_limits<double>::quiet_NaN();   // see student_engine::local_loss()
            long long local_round = -1;
            bool subscribed = false;           // the request of subscription is decided, and leaves or left
            /*
                In a distillation whose students write their dialogues (D25): the model of the teacher this
                computer writes with (student_engine::teacher()), empty before its master tells, the revision
                of the message that gave it, the rule of the session and the number of teachers the message
                lists. For the host and the window of this computer alone.
            */
            std::string teacher;
            long long teacher_revision = 0;
            std::string teacher_rule;
            long long teacher_count = 0;
            // The body of the last "managed" message of the master (student_engine::managed_body(), 0.14.0), null
            // before one: the host applies its configuration.
            json managed;
            // The last update sealed for the master: its round (-1 before the first), its bytes and those of its
            // summary of curvature, and the count of the updates sealed (student_engine::upload_count()), for the
            // journal of the host (0.12.0).
            unsigned long long upload_count = 0;
            long long upload_round = -1;
            long long upload_bytes = 0;
            long long upload_curvature_bytes = 0;
        };
        status snapshot() const;
        /*
            What the engine spent of its privacy, read from the engine itself, which the host calls once
            stop() returned so that the last step counts; empty without an engine. bounded() tells whether
            the budget of the subscription bounds the documents of the computer.
        */
        std::string spending() const;
        bool bounded() const { return session_.privacy.local_data && session_.privacy.max_epsilon > 0; }

    private:
        void run();
        // Waits seconds at most; true when wake() ended the wait.
        bool wait_for(double seconds);
        // What the window shows of the engine; the caller holds m_.
        void read_engine();
        std::string leave_reason_;

        relay& relay_;
        worker_client& client_;
        student_session session_;
        std::function<long long()> clock_;
        worker_trainable model_;
        std::unique_ptr<student_engine> engine_;
        std::thread thread_;
        mutable std::mutex m_;
        std::condition_variable cv_;
        bool stop_ = false, woken_ = false;
        stop_scope stopping_;   // the scope of the requests of the thread (stop())
        std::string storage_ = "ok";
        std::string storage_told_ = "ok";   // the state the last report of the engine carried (read_engine())
        // The state of the generation for the engine, and whether it changed since the engine took it.
        std::string teacher_state_, teacher_reason_;
        long long teacher_dialogues_ = 0;
        bool teacher_changed_ = false;
        // The state of the configuration of the students for the engine, and whether it changed since it took it.
        json managed_state_;
        bool managed_changed_ = false;
        status status_;
    };

    struct master_session
    {
        double poll_seconds = 60;              // between two steps with nothing to do
        double retry_seconds = 60;             // first bound of the backoff after a failure
        double retry_ceiling_seconds = 1800;   // largest bound of the backoff
        unsigned long seed = 1;
        // Where the decisions of the administrator wait until a checkpoint holds them, read back by the
        // runner of the next start; empty to keep them in memory alone (the tests).
        std::string orders_path;
    };

    class master_runner
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The session of a master run by a thread of its own: start() steps the engine, which
                checkpoints in its store before anything it decides leaves, until the session ends and
                what it decided has left. The decisions of the administrator (accept, decline,
                exclude, the computers it turns away or readmits, pause, resume, dissolve, the
                teacher it assigns a member) wait in a
                queue that the thread takes between two steps, the
                engine being touched by that thread alone; the queue is written in orders_path at
                each decision, and a decision leaves it once a checkpoint of the engine holds what it
                did, so that a decision taken before a stop of the service is applied after it. The
                decisions waiting are taken together, under one checkpoint, what they send leaving with
                the step that follows in as few requests as the relay allows (0.10.0). Each
                decision applies once whatever the number of times it is read: a key accepted, declined
                or excluded already, or a session ended, is left as it stands. stop() ends the thread
                at its next wait; the engine restored from the store goes on where the checkpoint left
                it.
        !*/
    public:
        master_runner(std::unique_ptr<master_engine> engine, checkpoint_store& store, const master_session& session,
            std::function<long long()> clock);
        ~master_runner();

        void start();
        void stop();
        /*
            Tells the thread to stop and returns at once (0.10.0): its requests to the relay end, the one in flight
            with them (stop_scope of round.h), so that several runners stop together before stop() joins each.
        */
        void request_stop();
        void wake();
        void accept(const std::string& key_id);
        void decline(const std::string& key_id);
        void exclude(const std::string& key_id, const std::string& reason = "excluded");
        // Moves a member, or a computer that asked to join, to another session of the pool (master_engine::move).
        void move(const std::string& key_id, const std::string& session);
        // The computer of that identity is turned away from the session, or no more.
        void bar(const std::string& identity);
        void unbar(const std::string& identity);
        void pause();
        void resume();
        void dissolve(const std::string& reason = "master_stopped");
        // Gives a member the teacher of that rank of the list of the session, -1 for the draw again
        // (master_engine::assign_teacher()).
        void assign_teacher(const std::string& key_id, long long rank);
        // Gives the members the configuration of the students of the master (master_engine::set_managed(), 0.14.0):
        // {"revision": r, "configuration": c}, which waits in the decisions until a checkpoint holds it.
        void set_managed(const json& managed);

        struct status
        {
            bool running = false;
            bool paused = false;               // no round opens until the administrator resumes
            bool ended = false;                // the session ended
            bool finished = false;             // ended, and nothing left to send
            std::string end_reason;
            long long rounds = 0;              // rounds decided
            size_t members = 0;
            long long min_students = 0;        // the members a round waits for (0.11.0)
            // The pool of the session, for the window that lists it and revokes one of its members.
            std::vector<master_engine::member_state> pool;
            std::vector<subscription_request> pending;
            // The members that left of their own will (master_engine::departures()), and the computers turned away
            // for harmful updates (master_engine::contribution_bars()).
            std::deque<master_engine::departure> departures;
            std::map<std::string, long long> contribution_bars;
            std::vector<round_record> last_rounds;   // the last twenty
            std::string digest;
            size_t queued = 0;
            size_t orders = 0;                 // decisions of the administrator not yet applied
            std::string last_error;
            // The teachers of a distillation whose students write their dialogues, and their rule; empty otherwise.
            std::vector<teacher_entry> teachers;
            std::string teacher_rule;
        };
        status snapshot() const;
        // Whether the session is paused or its last order of pause or resumption not yet applied asks a pause.
        bool pause_asked() const;
        // The state the session reached, for the export of the model.
        std::vector<float> state() const;
        // The tokenizer of the session, which its export carries beside the parameters.
        std::string tokenizer() const;

    private:
        struct order
        {
            std::string type;   // accept, decline, exclude, move, bar, unbar, pause, resume or dissolve
            std::string key, reason;   // the reason of an exclusion or a dissolution, the session of a move
        };
        void run();
        bool wait_for(double seconds);
        void add(const order& o);
        // Writes the queue in orders_path; the caller holds m_.
        void save_orders();
        void apply(const order& o);
        // What the snapshot shows of the engine; the caller holds m_, or the thread is not started yet.
        void read_engine();

        std::unique_ptr<master_engine> engine_;
        checkpoint_store& store_;
        master_session session_;
        std::function<long long()> clock_;
        std::thread thread_;
        mutable std::mutex m_;
        std::condition_variable cv_;
        bool stop_ = false, woken_ = false;
        stop_scope stopping_;   // the scope of the requests of the thread (request_stop())
        std::vector<order> orders_;
        status status_;
        std::vector<float> state_;
        std::string tokenizer_;      // of the session, kept beside its state for the export
    };
}
}

#endif // ALBIREO_TRAINING_CORE_SESSION_RUNNER_H_
