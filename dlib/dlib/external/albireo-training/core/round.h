// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_ROUND_H_
#define ALBIREO_TRAINING_CORE_ROUND_H_

#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <iosfwd>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <dlib/dnn.h>

#include "keys.h"
#include "policy.h"
#include "secagg.h"
#include "wire.h"

/*
    The federated round between a master and its students, as two machines of states that a
    driver advances: step() does what the messages already received allow and returns. The
    service calls it between two polls of the relay, the simulations of the tests in a loop.

    A student enters a session by a "subscribe" to the box of the master: its public keys, its
    hardware and its volumes. The master checks the signature with the key the request gives and the
    requirements of its description, then accepts the request at once or
    when accept() is called. Every member accepted between two rounds receives, in its own box and
    before the next round, the content key of the epoch, the position of the box of all from which
    to read, and the state of the model at that round: a member joins at a round boundary, or at the
    extension of a round no update reached, from the state the others hold. When a member leaves or
    is excluded, the others receive the content key of a new epoch in their own boxes, and what the
    master sends to all afterwards stays closed to the one that left.

    The master renews the lease of its members once a day (lease_seconds), rounds stopped included;
    a member that hears nothing signed by its master for lease_days stops with the reason
    lease_expired, as it stops when the master closes the session at its last round (close) or
    dissolves it before (dissolve). The service then purges what the session produced.

    A round, from the master:
        1. "round": the digest of the state, the number of local steps;
        2. each student checks the digest against its own state, trains, and sends an "update":
           its update compressed with error feedback and its summary of curvature, two objects
           sealed for the master alone;
        3. the master consolidates the updates (delta_consolidator), compresses the direction
           and publishes it in a second "round" with the step lengths to evaluate, or decides at
           once when the method evaluates nothing;
        4. each student measures its loss at the state of the round and at each step length,
           and sends an "evaluation": its losses when it trains on the data of the master, a vote
           for one candidate when it trains on the documents of its computer;
        5. the master chooses the step (choose_multiplier()) or rejects the round, applies it,
           and publishes the "decision" with the digest of the state reached, which every
           student reaches too by applying the same step to the same direction.
    The master weighs every student alike, whatever the student declares, and reads every value
    it receives within bounds derived from the layout of the model: a contribution outside them
    is left out of the round.
    A student answers no query of its master on its data: it takes one state, at the start of
    the session; it trains once per round, with the number of local steps of the session, and
    evaluates once per round it trained, the step lengths of the session only. On the documents
    of its computer it sends neither loss nor curvature: its update, clipped and noised as its
    policy asks, and its vote, randomized when a budget bounds the session, are all the master
    receives, and every release is counted against that budget (student_privacy). A student keeps
    the residual of its compression whatever the decision, as error feedback does, while the
    master restores the residual of its direction when a round is rejected, the direction it
    published being then discarded by every member.
*/

namespace albireo
{
namespace training
{

    class stop_scope
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The stop of the requests of a thread (0.10.0): a runner, or a thread of the ticks of the service,
                binds one to itself (set_thread_scope()). stop() makes every later request of that thread to the
                relay fail at once, as a failure of the network that an engine reads again later, ends its pacing
                of a transfer, a wait for the registration of its installation and its hash of a container, and
                ends the request in flight, whose end the client of the relay holds here (hold()) and runs from a
                thread of its own; reset() lets the thread ask again.
        !*/
    public:
        stop_scope() = default;
        stop_scope(const stop_scope&) = delete;
        stop_scope& operator=(const stop_scope&) = delete;

        void stop();
        void reset() { stopped_ = false; }
        bool stopped() const { return stopped_.load(); }
        const std::atomic<bool>& flag() const { return stopped_; }
        // What ends the request in flight, run at once when the scope is stopped already; release() forgets it.
        void hold(const std::function<void()>& end_request);
        void release();

    private:
        std::atomic<bool> stopped_{false};
        std::mutex m_;
        std::function<void()> held_;
    };

    /*
        The scope of the calling thread (0.10.0): once it is stopped, the client of the relay (http_relay) asks nothing
        more on that thread. Each runner binds its own for its thread (session_runner.cpp), and the service one for
        each thread of its ticks; null, as on every other thread, leaves the requests to the cancel of their
        installation (http_relay::cancel()) and to http_cancel_all() alone.
    */
    void set_thread_scope(stop_scope* scope);
    stop_scope* thread_scope();
    bool thread_stopped();
    // The flag of the scope of the calling thread, null when none: a long reading of that thread (the hash of a
    // container of gigabytes) ends once it is set.
    const std::atomic<bool>* thread_stop_flag();

    class unavailable : public std::runtime_error
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                A failure of what an engine depends on outside it, the relay or the worker that
                computes the trainable of a student: an engine that meets one whose transient() is
                true while it reads a message reads that message again at its next step, instead
                of losing it.
        !*/
    public:
        explicit unavailable(const std::string& what) : std::runtime_error(what) {}
        // Whether a later attempt may succeed: the network, the relay or the worker failed.
        virtual bool transient() const { return true; }
        // Whether the relay refused for lack of room: a later attempt succeeds once bytes are erased.
        virtual bool full() const { return false; }
        // Seconds the relay asked to wait before a new attempt, 0 when it gave none.
        virtual long long retry_after() const { return 0; }
        // Whether the relay answered with a refusal, which tells that it did not take the request; false
        // when no answer came, the request perhaps taken.
        virtual bool answered() const { return false; }
        // Whether the quota of a day of this computer refused the bytes (quota_refusal): the outbox of a student
        // withdraws the operation whose sending it refused, and the engine reads on; that of a master, which waits
        // for room, keeps it as a transient failure (0.10.0).
        virtual bool quota() const { return false; }
        // Whether the relay closed the session the request names (0.10.0): nothing more leaves for it, and the
        // runner of the engine ends ("session_closed").
        virtual bool closed() const { return false; }
        /*
            Whether the relay knows the key of the request no more (0.10.0): no member of the session, its own box
            refused for good. A request of subscription that never wrote to the box of its master within the grace
            of the relay is forgotten so, and its subscription ends here.
        */
        virtual bool forgotten() const { return false; }
    };

    // A failure of the relay.
    class relay_unavailable : public unavailable
    {
    public:
        explicit relay_unavailable(const std::string& what) : unavailable(what) {}
    };

    class quota_refusal : public relay_unavailable
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The refusal of the relay of a computer that bounds what it exchanges with the relay in a
                day (D31, metered_relay of training_host.h): the day cannot take the bytes of an object.
                The outbox withdraws at once the operation of a sending it refuses, its values going back
                to what the engine keeps, so that the messages behind it leave and the engine reads on; a
                download waits for the next day (transient()), unless the object passes the quota of a
                whole day (whole()), which no day can take.
        !*/
    public:
        quota_refusal(const std::string& what, long long retry_after, bool whole)
            : relay_unavailable(what), retry_after_(retry_after), whole_(whole) {}
        bool transient() const override { return !whole_; }
        long long retry_after() const override { return retry_after_; }
        bool answered() const override { return true; }
        bool quota() const override { return true; }
        bool whole() const { return whole_; }

    private:
        long long retry_after_;
        bool whole_;
    };

    struct relay_space
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The room a participant has left in a session, as the relay tells it: below 0, the
                relay says nothing and sets no bound.
        !*/
        long long objects = -1;        // bytes of objects the caller may still store
        long long messages = -1;       // bytes of messages the caller may still deposit
        long long members = -1;        // bytes of objects the members together may still store
        long long member_limit = -1;   // the share of one member
        long long retry_after = 0;     // seconds the relay suggests before writing again once full
    };

    struct relay_poll_request
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                What one poll of a participant reads (0.10.0): its boxes, each after its position, and,
                when asked, its room.
        !*/
        std::vector<std::pair<std::string, long long>> boxes;   // "s.<key id>", "all" or "master", three at most
        bool space = false;                                     // the room of the caller as well
    };

    struct relay_poll_answer
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                What a poll read: the messages of each box in the order asked, whether the relay refused a
                box after the first or held more messages than it gave, whether it closed the session, and
                the room when it was asked (below 0 otherwise, as relay_space says).
        !*/
        std::vector<std::vector<std::pair<long long, std::string>>> messages;
        std::vector<bool> refused;
        std::vector<bool> more;
        bool closed = false;
        relay_space space;
    };

    class relay
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The relay of the exchanges, as the engines see it: boxes of blobs per session
                ("all" for the members, "master" for the master, "s.<key id>" for one student),
                each blob with its position, and the chunks of the objects.
        !*/
    public:
        virtual ~relay() {}
        virtual long long deposit(const std::string& session, const std::string& box, const std::string& blob) = 0;
        virtual std::vector<std::pair<long long, std::string>> collect(const std::string& session,
            const std::string& box, long long after) = 0;
        virtual void put_chunk(const std::string& session, const std::string& object_id, size_t index,
            const std::string& bytes) = 0;
        virtual bool get_chunk(const std::string& session, const std::string& object_id, size_t index,
            std::string& bytes) = 0;
        virtual void drop_object(const std::string& session, const std::string& object_id) = 0;
        // The membership of a key of subscription, which the relay of the website requires to read
        // the box of all and to write in the box of the master; the master removes a member with
        // leave(). A relay without rights of its own ignores them.
        virtual void join(const std::string& session, const std::string& key_id) { (void)session; (void)key_id; }
        virtual void leave(const std::string& session, const std::string& key_id) { (void)session; (void)key_id; }
        // The room the caller has left in the session; a relay without quotas tells nothing.
        virtual relay_space space(const std::string& session) { (void)session; return relay_space(); }
        /*
            Before the first chunk of an object this computer puts or fetches, the bytes of all its chunks: a
            relay that bounds what a computer exchanges in a day throws a quota_refusal when the day cannot take
            them all, so that no part of the object is spent for nothing. A relay without such a bound takes
            everything.
        */
        virtual void admit_object(const std::string& session, long long bytes) { (void)session; (void)bytes; }
        // Removes the messages of a box up to a position, once read: the owner of the session those
        // of the boxes of the master, of all and of a student, a member those of its own box.
        virtual void acknowledge(const std::string& session, const std::string& box, long long through)
        {
            (void)session; (void)box; (void)through;
        }
        // Deposits several messages of the owner in one request, at consecutive positions; records
        // holds (box, blob) pairs for the box of all and the boxes of the students.
        virtual void deposit_many(const std::string& session,
            const std::vector<std::pair<std::string, std::string>>& records)
        {
            for (const auto& r : records)
                deposit(session, r.first, r.second);
        }
        // Drops several objects; one that is gone already, or that the caller may not drop, is passed over.
        virtual void drop_objects(const std::string& session, const std::vector<std::string>& object_ids)
        {
            for (const std::string& id : object_ids)
                drop_object(session, id);
        }
        /*
            Reads the boxes of a poll, then the room when it is asked, as one request where the relay has the route
            (0.10.0): this one reads each box in turn. A refusal of the first box is thrown, as collect() throws it;
            a later box that the relay refuses for good is told refused, its messages empty, and the poll goes on.
        */
        virtual relay_poll_answer poll(const std::string& session, const relay_poll_request& q);
        // The owner removes several keys from the session (0.10.0): this one removes them one by one.
        virtual void leave_many(const std::string& session, const std::vector<std::string>& key_ids)
        {
            for (const std::string& id : key_ids)
                leave(session, id);
        }
    };

    // A relay in memory, safe to share between threads, with a quota of storage per session when it is set.
    class memory_relay : public relay
    {
    public:
        // Bounds what each session stores, messages and chunks together (0: no bound); a write beyond
        // it is refused for lack of room, with the pause given.
        void set_quota(long long bytes, long long retry_after = 60);
        relay_space space(const std::string& session) override;
        void acknowledge(const std::string& session, const std::string& box, long long through) override;
        // The bytes a session stores.
        long long stored(const std::string& session);
        // The messages a box holds.
        size_t held(const std::string& session, const std::string& box);
        long long deposit(const std::string& session, const std::string& box, const std::string& blob) override;
        std::vector<std::pair<long long, std::string>> collect(const std::string& session, const std::string& box,
            long long after) override;
        void put_chunk(const std::string& session, const std::string& object_id, size_t index,
            const std::string& bytes) override;
        bool get_chunk(const std::string& session, const std::string& object_id, size_t index,
            std::string& bytes) override;
        void drop_object(const std::string& session, const std::string& object_id) override;
        // The objects of a session that hold chunks.
        size_t objects(const std::string& session);

    private:
        long long stored_locked(const std::string& session) const;
        void check_room(const std::string& session, long long bytes) const;

        std::mutex m_;
        std::map<std::string, std::vector<std::pair<long long, std::string>>> boxes_;
        std::map<std::string, std::string> chunks_;
        long long next_ = 1;
        long long quota_ = 0, retry_after_ = 60;
    };

    class checkpoint_store
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                Where an engine keeps its checkpoint: a record, which holds its keys and the state of
                its machine, and parts that hold its large values (vectors, objects waiting to leave),
                each written once under a name that changes with its content. commit() replaces the
                record in one write and forgets the parts it no longer names, so that a failure at any
                point leaves the previous checkpoint whole; load() gives the record committed last, the
                parts it names kept and every other one removed.
        !*/
    public:
        virtual ~checkpoint_store() {}
        virtual bool has_part(const std::string& name) = 0;
        virtual void put_part(const std::string& name, const std::string& bytes) = 0;
        // Throws when the part is missing or cannot be read.
        virtual std::string get_part(const std::string& name) = 0;
        virtual void commit(const std::string& record, const std::vector<std::string>& parts) = 0;
        // False when no checkpoint was committed.
        virtual bool load(std::string& record) = 0;
    };

    // A store in memory, safe to share between threads, for the tests: it outlives the engines that write in it.
    class memory_checkpoint_store : public checkpoint_store
    {
    public:
        bool has_part(const std::string& name) override;
        void put_part(const std::string& name, const std::string& bytes) override;
        std::string get_part(const std::string& name) override;
        void commit(const std::string& record, const std::vector<std::string>& parts) override;
        bool load(std::string& record) override;
        // The parts held and the commits made, for the tests.
        size_t parts() const;
        unsigned long commits() const;
        // The bytes of the parts written since the last call.
        long long take_written();

    private:
        mutable std::mutex m_;
        std::map<std::string, std::string> parts_;
        std::string record_;
        bool committed_ = false;
        unsigned long commits_ = 0;
        long long written_ = 0;
    };

    class relay_outbox
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                What an engine sends to the relay, in the order it decided it: deposits, chunks of
                objects, removals of objects, acknowledgments of the messages read, memberships taken
                or given up. flush() hands them to the relay one after the other and stops at the
                first transient failure, keeping the rest for a later call, so that an operation made
                of several sendings is never cut in two: each one leaves the relay in the order of the
                decisions and exactly once. Consecutive removals leave in one request; a run of deposits
                to the boxes of members with the removals of keys among them leaves in two, its deposits
                in one and its removals in the other (member_run(), 0.10.0). A sending the relay refuses
                for good is dropped with its reason.
                A sending refused for lack of room waits: the outbox of a master, whose sendings keep
                its members in step, sends first the removals and acknowledgments held behind it,
                which give room back, and throws; the outbox of a student keeps it, sends only the
                removals and acknowledgments held behind it before the pause the relay gave (drawn
                between half and one and a half of it from a seed of its own, so that thousands of
                students do not come back together), and lets its engine go on reading. An operation
                given an expiry goes whole once it passes, wherever it stands in the order, its
                stored chunks removed, and take_finished() reports it, so that its engine reinstates
                what it held; one whose deposit may have reached the relay, its answer lost, is
                reported apart, since its recipient may have read it. Before the first chunk of an
                object, the relay admits its bytes whole (relay::admit_object()); in the outbox of a
                student, a sending that the quota of a day of the computer refuses (unavailable::quota())
                withdraws its operation at once, and the sendings behind it go on; the outbox of a master
                keeps it as a transient failure (0.10.0).
        !*/
    public:
        explicit relay_outbox(bool wait_for_room = false, unsigned long long seed = 1)
            : wait_for_room_(wait_for_room), random_(seed ? seed : 1) {}

        // tag: a deposit replaces the deposits of the same tag still held (the latest report wins).
        void deposit(const std::string& box, const std::string& blob, const std::string& tag = std::string());
        // Several deposits in one request, for the box of all and the boxes of the students.
        void deposit_many(std::vector<std::pair<std::string, std::string>> records);
        void put_chunk(const std::string& object_id, size_t index, const std::string& bytes);
        void drop_object(const std::string& object_id);
        // The messages of box up to through go once read; replaces an acknowledgment of box still held.
        void acknowledge(const std::string& box, long long through);
        void join(const std::string& key_id);
        void leave(const std::string& key_id);

        /*!
            ensures
                - The sendings given between begin_group() and end_group() form one operation, whose
                  number begin_group() returns: when the relay refuses one of them for good, or when
                  expires (a time in seconds, 0 for none) passes before the operation is sent, the
                  others are dropped, the objects of which the operation already stored chunks are
                  removed, and groups_refused() counts one more.
        !*/
        long long begin_group(long long expires = 0);
        void end_group();
        unsigned long groups_refused() const { return groups_refused_; }
        // The operations sent whole and those withdrawn since the last call; uncertain, when given, receives
        // the operations withdrawn after a deposit of theirs failed without an answer.
        void take_finished(std::vector<long long>& sent, std::vector<long long>& withdrawn,
            std::vector<long long>* uncertain = nullptr);

        /*!
            ensures
                - Hands the sendings held to r for session, in order, and returns the reasons of
                  those the relay refused for good; the position of the last deposit in the box
                  of all goes to *position_of_all when it is given. now, in seconds, paces the
                  sendings that wait for room and expires the operations; 0 leaves both aside.
                - Throws the transient failure that stops it, and, for an outbox that waits for
                  room, the refusal for lack of room; what remains is held for the next call.
        !*/
        std::vector<std::string> flush(relay& r, const std::string& session, long long* position_of_all = nullptr,
            long long now = 0);

        // Grows with every sending decided: an engine whose checkpoint holds this revision holds them all.
        unsigned long long revision() const { return revision_; }
        // The sendings held and the operations under way, the bytes of the chunks in parts of the store, whose
        // names are added to parts.
        void save(std::ostream& out, checkpoint_store& store, std::vector<std::string>& parts) const;
        void load(std::istream& in, checkpoint_store& store);

        size_t size() const { return items_.size(); }
        bool empty() const { return items_.empty(); }
        // Until when the first sending waits for room, 0 when it does not.
        long long waiting_until() const { return waiting_until_; }
        // Until when the quota of a day of the computer refuses what this outbox sends, after a refusal of it
        // during a flush given the time, 0 before any.
        long long quota_until() const { return quota_until_; }
        // Drops every sending and every operation under way (0.10.0): the session they go to is closed on the relay.
        void clear();

    private:
        enum class kind { deposit, batch, chunk, drop, ack, join, leave };
        struct item
        {
            kind k;
            std::string name;      // the box, the object or the key
            std::string bytes;
            std::string tag;
            std::vector<std::pair<std::string, std::string>> records;
            size_t index = 0;      // of a chunk
            long long through = 0; // the position up to which an acknowledgment goes
            long long group = 0;   // the operation it belongs to, 0 for none
        };

        // Sends the removals and acknowledgments held from the position from on, the chunks of the
        // objects removed taken out; true when one was sent. A transient failure stops it; one refused
        // for good goes, its reason added to refused.
        bool free_held(relay& r, const std::string& session, size_t from, std::vector<std::string>& refused);
        // Drops the operation of the first sending, its stored objects removed next.
        void withdraw(long long group);
        // The count of the sendings at the head of the queue that leave together: deposits to the boxes of members
        // and removals of keys, outside any operation (0.10.0).
        size_t member_run() const;
        long long pause(long long retry_after);

        std::deque<item> items_;
        bool wait_for_room_ = false;
        long long group_ = 0, next_group_ = 1;
        std::map<long long, std::set<std::string>> stored_;   // objects of the operations under way
        std::map<long long, long long> expires_;               // of the operations under way
        std::vector<long long> sent_, withdrawn_, uncertain_;
        std::set<long long> unanswered_;                       // operations a deposit of which got no answer
        std::set<std::string> admitted_;                       // objects admitted whole, while their chunks go
        unsigned long groups_refused_ = 0;
        long long waiting_until_ = 0;
        long long quota_until_ = 0;
        unsigned long long random_;
        unsigned long long revision_ = 0;
    };

    class trainable
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                What a student trains, whatever its architecture: its parameters as one vector
                described by a layout, a step of its own optimizer, and its loss on the data it
                compares states with.
        !*/
    public:
        virtual ~trainable() {}
        virtual dlib::parameter_layout layout() = 0;
        virtual void get_parameters(std::vector<float>& out) = 0;
        virtual void set_parameters(const std::vector<float>& in) = 0;
        // One step; adds the squares of the gradients to squares when it is given.
        virtual double train_step(std::vector<float>* squares) = 0;
        // count steps, the squares of the gradients added to squares, when it is given, at the steps
        // whose index is a multiple of curvature_every; returns the loss of the last step. A
        // trainable computed elsewhere answers it in one exchange.
        virtual double train_steps(long long count, long long curvature_every, std::vector<float>* squares)
        {
            double loss = 0;
            for (long long s = 0; s < count; ++s)
                loss = train_step(squares && s % curvature_every == 0 ? squares : nullptr);
            return loss;
        }
        virtual double evaluation_loss() = 0;
        virtual double tokens_per_step() = 0;
        /*
            Called before the training of a round starts from its state (0.11.0): a trainable whose data grew since
            it last took them takes them here, never within the computation of a round, so that a round trains and
            is evaluated on the data it started with. Does nothing by default.
        */
        virtual void begin_computation() {}
        /*
            Whether the trainable reads the token corpus of its worker as it builds its batches (0.15.0), so that
            a text given after its construction grows it (corpus_grew()) instead of building it anew; false by
            default.
        */
        virtual bool reads_corpus() const { return false; }
        // The corpus it reads grew: it takes the windows of the tokens added, for the training alone.
        virtual void corpus_grew() {}
        /*
            The blocks of the layout that the next steps train, one entry per block, every other block left
            as it is by the optimizer, its decay included; an empty selection trains them all. A trainable
            that trains its parameters together refuses a selection that leaves a block out.
        */
        virtual void select_blocks(const std::vector<bool>& trained)
        {
            for (bool b : trained)
                if (!b)
                    throw std::invalid_argument("this model trains all its parameters together");
        }
    };

    // What a round message carries of the clipping norm (wire.cpp), so that a norm at a bound is one a
    // master can publish, and the fewest students of a round whose answers move it.
    const double min_clip_norm = 1e-9;
    const double max_clip_norm = 1e9;
    const long long least_under_reports = 3;

    struct stop_conditions
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                When a master closes its session, besides the number of rounds of session_settings,
                which is its first budget. The master evaluates them after each decision; each one
                holds by default as below, and 0 turns off one that has a bound. The description of the
                session publishes them, so that a student knows how long it commits, and a student
                stops by itself past the rounds or the days announced, one day of grace given.
                The validated loss of a round is the median of the losses the students measured on
                their reserved data at the state the round reached, recorded from three evaluations at
                least (min_students below three), its upper median for the target, so that a
                minority of false losses cannot end the session. The plateau reads the gain each
                student measured between the state of a round and the state it took, and the
                divergence the loss each student measured at the state of a round against the lowest
                it measured before, which the changing cohorts leave comparable. Students on the documents of their
                computers send a vote alone, and their sessions converge by the rounds rejected.
                A round that takes no update by its deadline waits on, its cohort drawn again: the
                rounds count those that took updates, and a busy day spends none of them.
        !*/
        // Budgets: days since the first step of the master, local steps of the updates taken, tokens of
        // those steps (tokens_per_step tokens each, which max_tokens needs).
        double max_days = 0;
        long long max_local_steps = 0;
        long long max_tokens = 0;
        double tokens_per_step = 0;
        // Objective: a validated loss at or below the target ends the session (target_reached).
        double target_loss = 0;
        // Convergence: the steps of the last plateau_rounds rounds that the students evaluated gain less
        // than plateau_fraction of the loss together, in the median of the gains each student measured
        // (a session that evaluates no step: the best validated loss gains less than that fraction of
        // itself over those rounds), or rejected_rounds rounds in a row reject every step the students
        // evaluated (converged).
        double plateau_fraction = 0.002;
        long long plateau_rounds = 8;
        long long rejected_rounds = 5;
        // Health: most losses at the state of a round not finite, or the losses the students measured at
        // the state of the rounds above the lowest each of them measured before by divergence_fraction,
        // in their lower median, for divergence_rounds rounds in a row (diverged); no update taken for
        // empty_days days once a round started (no_contributions); fewer members than the quorum for
        // quorum_days days once a round ran (quorum_lost).
        double divergence_fraction = 0.25;
        long long divergence_rounds = 3;
        double empty_days = 7;
        double quorum_days = 7;

        json to_json(long long max_rounds) const;
        static stop_conditions from_json(const json& value);
    };

    struct session_settings
    {
        /*
            The consolidation trims a tenth of the updates at each end of every coordinate, and the
            codecs give the volumes of the specification: a student sends a sixty-fourth of the values
            of its update on 4 bits, the master a sixteenth of those of its direction.
        */
        session_settings()
        {
            consolidation.trim_fraction = 0.1;
            uplink.keep_fraction = 1.0 / 64;
            uplink.bits = 4;
            downlink.keep_fraction = 1.0 / 16;
            downlink.bits = 4;
        }

        dlib::consolidation_options consolidation;
        dlib::delta_codec_options uplink;      // what the students send
        dlib::delta_codec_options downlink;    // what the master publishes
        long long inner_steps = 20;
        long long curvature_every = 1;
        long long round_seconds = 3600;
        long long rounds = 10;
        long long min_students = 1;            // members a round waits for before it starts
        double clip_norm = 10;                 // bound of the Euclidean norm of an update
        /*
            The clipping norm that follows the updates of a session: each student says whether its update
            stayed under the norm, noised by clip_noise when it trains on the documents of its computer,
            and the master moves the norm after every round, by the median of the answers of the round,
            so that the fraction of updates under it reaches clip_quantile.  A quantile of 0 keeps the
            norm where the master set it.  The norm stays between a hundredth and a hundred times the one
            the session opened with, and one round moves it by a factor of exp(clip_step) at most.

            A student that trains on the documents of its computer counts that answer in its privacy
            budget as it counts its update, so a session on local documents spends about twice as much per
            round as one that leaves the norm fixed: clip_noise is a multiplier of the same shape as the
            noise of the policy, and a noise below it costs far more than the update itself.  A noise of 0
            leaves the budget of such a student unbounded, which stops it before its first round rather
            than release an exact answer about its documents.  On the data of a master nothing is noised
            and nothing is counted, since the answer tells that master about its own documents.  The
            clamp of an answer, [-4, 5], is centred on a quantile of 0.5, the only one the component sets.
        */
        double clip_quantile = 0;
        double clip_step = 0.2;
        double clip_noise = 1;
        // The master alone reads the three that follow: the members a round draws at most (0: no
        // bound), the memory the updates of a round may take, and the requests per second the polls
        // of the cohort may cost the relay, from which it publishes the pause between two polls.
        long long max_cohort = 0;
        long long round_memory_bytes = 2LL << 30;
        double relay_requests_per_second = 4;
        stop_conditions stop;
        /*
            The exact aggregation of a session of adapters: the group of each block of the layout, the rounds
            training the groups in turn, each accepted round passing to the next group and a rejected one
            training its group again, which the command of a round names. A round then trains one factor of
            every adapter while the other stays the same for all the students, so that the combination of
            their updates that the master takes is the same combination of the products BA of the students,
            without the cross terms that a round training both factors adds; for DoRA this holds of the product
            within the norm of the columns. A clipping norm that follows the updates follows each group on its
            own. Empty for a session that trains all its blocks every round. See alternating_groups().
        */
        std::vector<unsigned char> block_groups;
        /*
            The secure aggregation of the updates (core/secagg.h): the master reads sums of the updates of a
            round, never one by itself, as long as the members follow the protocol. A round then takes three
            exchanges more after the training, each given secure_stage_seconds (120 at least, four polls of the
            members): the boxes of the shares, the masked inputs and the answers of the survivors. Every member
            sends the same coordinates of its update, a share uplink.keep_fraction of them drawn with the round,
            as whole numbers of 32 bits; what a round leaves out waits in the residual of each member. The noise
            of the policy of a student is spread over the members: each one adds the noise that the threshold of
            survivors needs to give the sum the noise of the policy, on the condition that the survivors follow
            the protocol. Each member declares its noise multiplier, which secure_noise_limit bounds (from 0 to
            100, 13 by default, the strong protection of a computer): a computer whose protection asks more
            does not join the session, and the bound of the values and the check of the sum follow that limit,
            so that no member widens them by declaring more noise than the session allows. The master weighs
            every member alike and consolidates the mean, which a session of at least three members per round
            and at most 255 gives, after checking that its norm and each of its values stay within what the
            clipping and the noise the survivors declare allow; the trimmed mean and the norm bound, which read
            each update, have nothing to read there, and the clipping norm stays where the session opens it (no
            clip_quantile).
        */
        bool secure_aggregation = false;
        long long secure_stage_seconds = 600;
        double secure_noise_limit = 13;
        /*
            A distillation whose students write their dialogues with the teachers their master lists (D25): its
            members receive "teacher" messages, which a member of another session refuses. A student reads it
            from the description; master_engine::set_teachers() sets it on the master.
        */
        bool teachers = false;
        /*
            The scoring of the contributions of the members (D31), which the master alone reads: a member whose
            score (master_engine::contribution_score()) stays under min_contribution once contribution_rounds
            rounds have asked it for an update is excluded: as inactive when its absences alone put it there, as
            at the end of its lease, its computer free to join again; for harmful updates otherwise, its computer
            turned away by the session and kept out of the pool as an exclusion of the administrator keeps it.
            0, from 0 to 0.9, excludes no one. contribution_rounds goes from 1 to 1000.
        */
        double min_contribution = 0;
        long long contribution_rounds = 5;
        /*
            The synchronization by fragments (0.16.0, Streaming DiLoCo, dlib::parameter_fragments): fragments above
            1 splits the blocks of the layout into that many fragments of layers spread over the depth of the
            network, and each round synchronizes one of them, round r the fragment r modulo their number. A member
            trains a state of its own from round to round, sends the outer gradient of the fragment of the round
            (dlib::outer_delta()), and merges the fragment the decision synchronized into its own state, keeping the
            share fragment_mixing of its own values (dlib::mix_parameters(), 0 by default: the member takes the
            values of the session, nothing training during the exchange). The master consolidates the fragment with
            its own momentum and publishes its direction alone, so that what a round sends and receives shrinks with
            the number of fragments; the steps the members evaluate are taken on the state of the session, which
            the master keeps and every member checks. From 1 to 64 fragments, never more than the blocks of the
            layout (dlib::parameter_fragments clamps the count), and not with the exact aggregation of adapters.
        */
        long long fragments = 1;
        double fragment_mixing = 0;
        long long group_count() const;
        // The blocks of group trains, one entry per block: all of them when block_groups is empty.
        std::vector<bool> trained_blocks(long long group, size_t blocks) const;
        // The fragments of layout (0.16.0), and the fragment and the blocks round synchronizes: all the blocks, and
        // fragment 0, without fragments.
        dlib::parameter_fragments fragments_of(const dlib::parameter_layout& layout) const;
        long long round_fragment(const dlib::parameter_layout& layout, long long round) const;
        std::vector<bool> fragment_blocks(const dlib::parameter_layout& layout, long long round) const;

        // Throws std::invalid_argument when a value would put a message out of its schema.
        void check() const;

        // The settings a student takes from the body of a description its schema checked: what the master
        // publishes of its settings, the others left at their defaults.
        static session_settings from_description(const json& body);
    };

    /*!
        ensures
            - Returns the groups of the blocks of the plan of adapters of a description, when the plan asks
              for the exact aggregation ("alternate"), and nothing otherwise: B and the norms of DoRA in group
              0, which the first round trains since B starts at zero, A in group 1. The blocks of a plan run
              adapter by adapter, A then B, then the norms of the columns for DoRA.
            - Throws std::invalid_argument when the blocks do not make whole adapters of the method.
    !*/
    std::vector<unsigned char> alternating_groups(const json& adapters);

    struct subscription_rules
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                How a master takes the requests of subscription: whether it accepts at once every
                request that meets the rules or keeps them for accept() and decline(), the bounds of
                its cohort and of the requests it keeps, and the requirements of its description.
                A request carries no secret: what admits a student is the decision of the master,
                which takes every request that meets the rules at once when automatic is set, and keeps
                them for accept() and decline() otherwise.
        !*/
        bool automatic = true;
        size_t max_students = 1000;
        size_t max_pending = 1000;
        long long min_memory_mb = 0;
        bool gpu = false;
        double min_tokens_per_second = 0;
    };

    struct subscription_request
    {
        std::string key_id;                    // of the signing key of the subscription
        std::string sign_der, agree_der;
        std::string identity;                  // the fingerprint of the durable identity of the computer
        std::string name;                      // the name its administrator gives the computer
        long long memory_mb = 0, gpu_mb = 0;
        double tokens_per_second = 0;
        long long documents = 0, tokens = 0;   // what the student expects to use
    };

    struct subscription_offer
    {
        long long memory_mb = 0, gpu_mb = 0;
        double tokens_per_second = 0;          // measured on the computer
        long long documents = 0, tokens = 0;   // sent rounded down to a power of two
        // The durable identity of the computer, which signs the keys of the subscription, and the name its
        // administrator gives the computer: its master knows which computer asks, whatever the key.
        std::string identity_pem;
        std::string name;
    };

    struct session_description
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                What a master publishes of its session, besides its keys: the students read it
                before they subscribe.
        !*/
        std::string title = "Albireo-Training";
        std::string objective = "foundation";  // foundation, fine_tuning, distillation_set, distillation
        std::string architecture = "cygnus-m";
        std::string fingerprint;               // of the architecture, 32 bytes in hexadecimal
        long long memory_mb = 0;
        bool gpu = false;
        double tokens_per_second = 0;
        master_rules rules;
        std::string terms;
        // A session of adapters (architecture "adapters"): the container it fine-tunes, by the digest of its bytes,
        // and the plan of its adapters (core/adapters.h); null otherwise.
        json base_model;
        json adapters;
        // The schema of the pool the session runs (D23): its name, whether it is the default schema of the pool,
        // the version of its rules and its lineage, the session of its first version; null outside a pool.
        json schema;
        /*
            A distillation whose students write their dialogues (D25): the dialogues each student writes with each
            teacher it receives, their languages, and the bound and the temperature of an answer, to which the
            engine adds the rule and the number of its teachers (master_engine::set_teachers()); null otherwise.
        */
        json distillation;
    };

    struct student_privacy
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                What a student releases of its data, from its effective policy. On the
                documents of its computer (local_data), every update is clipped to the clipping
                norm of the session and receives a Gaussian noise of noise_multiplier times that
                norm, the vote of an evaluation is randomized with vote_epsilon when max_epsilon
                bounds the session, and the student stops contributing before its spending, in
                (epsilon, delta), would exceed max_epsilon (0: no bound). A vote spends at most
                what an update spends: vote_epsilon is 1 / noise_multiplier at most, which it is
                when left at 0, randomized response of that epsilon spending alpha/(2 z^2) at the
                order alpha as the Gaussian of the update does. A student whose budget is bounded
                gives no answer on the clipping norm of a session that moves it: the master moves
                the norm with the answers of the others. On the data of its master, updates are
                clipped and the losses and the curvature are sent as well: they tell nothing of
                the computer.
        !*/
        bool local_data = true;
        double noise_multiplier = 0;
        double vote_epsilon = 0;
        double max_epsilon = 0;
        double delta = 1e-6;
    };

    // A teacher of a distillation whose students write their dialogues (D25): a model of Albireo and its weight.
    struct teacher_entry
    {
        std::string model;          // its identifier in the catalog of Albireo
        double weight = 1;          // 0.01 to 100
    };

    struct round_record
    {
        long long round = 0;
        bool accepted = false;
        double step = 0;
        double loss = 0;            // median loss the students measured at the state of the round
        size_t updates = 0;
        size_t evaluations = 0;
        size_t refused = 0;         // contributions left out
        size_t extensions = 0;      // times the deadline moved for want of an update
        // The validated loss, when measured: the upper and the lower median of the losses at the state
        // the round reached.
        double validated = std::numeric_limits<double>::quiet_NaN();
        double validated_low = std::numeric_limits<double>::quiet_NaN();
        // The median of the relative gains the students measured at the step taken, 0 for a round
        // rejected, when the students evaluated losses.
        double gain = std::numeric_limits<double>::quiet_NaN();
        // The lower median of the ratios of the loss each student measured at the state of the round to
        // the lowest it measured before, when enough students sent losses.
        double rise = std::numeric_limits<double>::quiet_NaN();
        bool diverging = false;     // most losses at the state of the round were not finite
        // The clipping norm the round clipped its updates to, in a session that moves it; 0 in one that
        // does not.
        double clip_norm = 0;
    };

    class master_engine
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The master of a session. Each round draws its cohort: every member, or as many as
                the room the relay leaves to the members, the pace at which this master folds
                updates, its memory for a round and max_cohort allow, drawn by a public hash of a
                seed of the round and of each key, so that a student knows alone whether it takes
                part and the cohort of a round fits the relay whole. A round waits for the members of
                its cohort, then for the evaluations of those whose update it took, and publishes
                the pause between two polls that keeps the polls of the members within the rate
                given for the relay. The messages it read leave the relay (acknowledge()), and so do
                the messages to all older than the oldest round a member can still follow. The
                members that leave between two contents sent to all lead to one new epoch, whose
                key goes to each member that stays in its own box, by batches. A round that takes no
                update by its deadline waits on, its deadline moved and its cohort drawn again, the
                members waiting to join taken first, within the room of the relay or else within its
                other bounds and the size of the cohort it published (min_students at least), which
                it keeps when fewer members than min_students remain.
                A member that asks for the state of the session again receives it at the next round
                boundary or extension, as a member that joins. A relay that refuses for lack of room
                stops no reading, and no round starts until room comes back.
        !*/
    public:
        // Sends nothing before its first step: the session may be created on the relay in between.
        master_engine(relay& r, const std::string& session, const dlib::parameter_layout& layout,
            const std::vector<float>& initial, const session_settings& settings);

        std::string sign_public() const { return sign_.public_der(); }
        std::string agree_public() const { return agree_.public_der(); }
        std::string key_id() const { return sign_.key_id(); }

        /*!
            requires
                - set_identity() was called with the identity of the master of this infrastructure.
            ensures
                - Returns the description of the session, signed by the key of the session and carrying
                  the identity of the master with its signature over the keys of the session, which is
                  what a student checks against the fingerprint it pinned.
            throws
                - std::runtime_error when no identity was given.
        !*/
        std::string description(const session_description& d) const;

        /*!
            ensures
                - Gives the engine the identity of the master, a PEM private key whose public half the
                  students of this infrastructure know by its fingerprint. The identity signs the
                  descriptions of the sessions, and nothing else: the rounds and the states carry the
                  keys of the session alone, so that the identity is used as little as a root is.
            throws
                - std::runtime_error when the key cannot be read.
        !*/
        void set_identity(const std::string& identity_private_pem);

        // How the requests of subscription are taken; by default kept for the decision of the master.
        void set_subscription_rules(const subscription_rules& rules) { rules_ = rules; }

        // Accepts a student without a request: it joins at the next round boundary or extension.
        void admit(const std::string& student_sign_der, const std::string& student_agree_der);

        // The requests kept for a decision, and the decision on one of them.
        const std::vector<subscription_request>& pending() const { return pending_; }
        bool accept(const std::string& key_id);
        bool decline(const std::string& key_id);

        /*!
            ensures
                - Removes a member: it receives an exclusion with the reason, the others a new epoch.
                - A member drawn for the round under way whose update has not arrived yet is asked to
                  leave with what it computed: its update of the round is taken when it comes, and the
                  member goes once heard, once it leaves, or when the next round opens.
                - A key that only asked to join, or that waits for the next boundary, is turned away.
        !*/
        bool exclude(const std::string& key_id, const std::string& reason = "excluded");
        /*!
            requires
                - session names another session of the pool of this master, 32 hexadecimal digits.
            ensures
                - Moves a member, or a computer that asked to join, to that session: it is excluded with the
                  reason "moved" and the session named, which its computer joins at once, its master having
                  assigned it there. A member drawn for the round under way leaves with its update.
                - The session named is kept until the exclusion leaves, and by no checkpoint: the host of the
                  master moves again a computer that its pool assigns elsewhere.
        !*/
        bool move(const std::string& key_id, const std::string& session);
        size_t members() const { return members_.size(); }
        // The members a round waits for before it starts (session_settings::min_students), which the window shows.
        long long min_students() const { return settings_.min_students; }

        /*!
            ensures
                - The computers whose requests this master turns away at once, by the fingerprint of their
                  durable identity: the decision of its administrator holds across the keys and the
                  sessions of such a computer, until it is lifted.
        !*/
        void bar(const std::string& identity) { barred_.insert(identity); }
        void unbar(const std::string& identity)
        {
            barred_.erase(identity);
            if (contribution_bars_.erase(identity))
                saved_ = false;
        }
        const std::set<std::string>& barred() const { return barred_; }
        /*
            The computers this engine turned away itself for the harmful updates of their member (D31), by the
            fingerprint of their identity, with when: the checkpoint keeps each one until unbar() lifts it, so
            that the host of the master writes it in its record, after a stop of the service too, and keeps the
            computer out of every session of its pool until its administrator readmits it.
        */
        const std::map<std::string, long long>& contribution_bars() const { return contribution_bars_; }
        // The shapes of the parameters of the session, as its checkpoint holds them.
        const dlib::parameter_layout& layout() const { return layout_; }

        /*!
            ensures
                - pause() lets the round under way end and opens no other one until resume(); the
                  members keep their place and their data, and the days of a pause count in no stop
                  condition but the days of the session. paused() tells it, and the checkpoint keeps it.
        !*/
        void pause();
        void resume();
        bool paused() const { return paused_; }
        /*
            While deferred, what the decisions of the administrator send (an exclusion, a refusal, a move, a
            dissolution) waits for the step that follows instead of leaving at once (0.10.0): a batch of orders is
            then held by one checkpoint and leaves in a few requests.
        */
        void defer_sendings(bool deferred) { deferred_ = deferred; }

        /*!
            requires
                - Before the first step, and before description(): rule is "draw" or "assigned", and teachers
                  holds 1 to 8 models of Albireo, each once, with weights from 0.01 to 100.
            ensures
                - Makes the session a distillation whose students write their dialogues with these teachers
                  (D25). Each member receives them in a "teacher" message sealed for it, at its admission
                  and whenever it asks for the state again: the whole list under the draw, and under the
                  assignment the teacher its master assigned it, or the whole list until it does. The
                  description carries the rule and the number of the teachers, never their models.
            throws
                - std::invalid_argument on a rule or a list out of its bounds, or once the session runs.
        !*/
        void set_teachers(const std::string& rule, const std::vector<teacher_entry>& teachers);
        const std::vector<teacher_entry>& teachers() const { return teachers_; }
        const std::string& teacher_rule() const { return teacher_rule_; }

        /*!
            ensures
                - Under the rule "assigned", gives a member, or a computer accepted and about to enter, the
                  teacher of that rank of the list, or the draw again with rank -1: a member receives its
                  teacher at once in a new revision, a computer about to enter at its admission. Assigning
                  the teacher a member holds already changes nothing.
            throws
                - std::invalid_argument for a key that is neither, a rank out of the list, or another rule.
        !*/
        void assign_teacher(const std::string& key_id, long long rank);

        /*!
            requires
                - managed is {"revision": r, "configuration": c}, c as managed_configuration::to_json() writes it.
            ensures
                - Gives the members the configuration of the students of the master of this session (0.14.0), sealed
                  for each in a "managed" message: at once to each member when r is above the revision this engine
                  holds, and to each computer at its admission and whenever it receives the state again. A revision
                  at or below the one held changes nothing, so that the same configuration given again at each start
                  sends nothing.
                - Throws schema_error when managed is out of its schema.
        !*/
        void set_managed(const json& managed);
        // The configuration the members receive, null before set_managed().
        const json& managed() const { return managed_; }

        // What a master knows of one of its members, for the window that lists its pool.
        struct member_state
        {
            std::string key_id;
            std::string identity, name;  // of the computer, as its request gave them
            bool leaving = false;        // asked to leave, its update of the round under way still awaited
            long long heard_at = 0;      // when it joined or last sent a message
            long long share = -1;        // its share of the data of the master, -1 for none
            int resyncs = 0;             // states sent again since its last update taken
            bool joining = false;        // accepted, waiting for the next round or extension to enter
            bool in_cohort = false;      // drawn for the round under way
            bool contributed = false;    // its update of the round under way has arrived
            // In a distillation whose students write their dialogues: the rank of the teacher its master assigned
            // it, -1 for the draw, and where its generation stands as its last report tells (state, reason of an
            // unavailable teacher, dialogues rounded down to a power of two), empty before one comes.
            long long teacher = -1;
            std::string teacher_state, teacher_reason;
            long long teacher_dialogues = 0;
            // How the storage of its computer stands as its last report tells it, ok, low or full (0.10.0); empty
            // before a report reached this master since its start.
            std::string storage;
            /*
                Where the configuration of the students stands on its computer as its last report tells it (0.14.0):
                the "managed" member of that report (whether it follows the configuration, the revision it applied,
                what it holds otherwise and the folders that read nothing there), null before one.
            */
            json managed;
            /*
                Its contribution (D31): the rounds that asked it for an update (the cohort a round waited for, or
                the roster of a secure round, which a round rejected for the fault of a member counts too), its
                updates taken and refused, and the moving averages, a fifth for each new value, of the updates it
                sent when asked, taken or not, or of its boxes in a secure round (reliability), of those taken
                among those it sent, a fault of the protocol imputed to it counting as a refusal (validity) and,
                outside a secure aggregation, of the cosine of each update taken with the direction of its round
                (alignment, over aligned updates), with the score they give (contribution_score()). A noised update
                has a cosine near zero, which lowers no score: only a negative alignment does.
            */
            long long drawn = 0, taken = 0, refused = 0, aligned = 0;
            double reliability = 1, validity = 1, alignment = 0, score = 1;
        };

        // Its members and those joining, by their key, oldest first.
        std::vector<member_state> pool() const;

        /*
            The score of a contribution (D31), from 0 to 1: reliability times validity, times a factor of the
            alignment that is 1 while the alignment is not negative (or no update was aligned) and falls to 0 at
            an alignment of -0.5.
        */
        static double contribution_score(double reliability, double validity, double alignment, long long aligned);

        /*
            The members that left of their own will, an unsubscription and its reason, by the identity of
            their computer: the last 64, oldest first, each numbered from 1 since the engine was made or
            restored, so that the host of the master releases the assignment of each computer once. A move or
            an exclusion of the master is no departure; one for harmful updates (D31) is told by
            contribution_bars().
        */
        struct departure
        {
            long long number = 0;
            std::string identity, reason;
            long long at = 0;
        };
        const std::deque<departure>& departures() const { return departures_; }

        // Ends the session before its last round: every member stops and purges what it produced.
        void dissolve(const std::string& reason = "master_stopped");
        // The relay closed the session (0.10.0): the engine ends here with reason, sending nothing, and drops what
        // its outbox held for it.
        void end_closed(const std::string& reason);

        /*!
            requires
                - Called before the first step; each share holds documents, as UTF-8 texts.
            ensures
                - Gives the data of the master to its members: each member admitted receives the
                  share the fewest members hold, after its acceptance and its state, as an object
                  sealed under a key of that share, which the member alone receives, wrapped with
                  its key of agreement; it receives it again with the state when it asks for the
                  state. The object goes on the relay with the first member that receives it, and
                  again under a new key for a member that needs it a week later, within the
                  retention of the relay. The shares go into the checkpoint.
        !*/
        void set_data(std::vector<std::vector<std::string>> shares);
        size_t data_shares() const { return data_.size(); }

        /*!
            requires
                - Called before the first step; serialized holds the tokenizer of the session, a
                  dlib::bpe_tokenizer as dlib::serialize() writes it, of max_session_tokenizer_bytes at most.
            ensures
                - Each member receives the tokenizer with the state of the session, at its admission and
                  whenever it asks for the state, as an object sealed under the key of the epoch, posted
                  beside the state. tokenizer_digest() gives its SHA-256, which the description of the
                  session publishes. The tokenizer goes into the checkpoint.
        !*/
        void set_tokenizer(std::string serialized);
        const std::string& tokenizer_digest() const { return tokenizer_digest_; }
        // The tokenizer itself, which an export carries so that a session taking the parameters up holds
        // the tokenizer their rows were learned for; empty for a session of byte tokens.
        const std::string& tokenizer() const { return tokenizer_; }

        // Advances the session as far as the messages received allow; false when nothing moved.
        bool step(long long now);
        // Whether the phase in progress waits for the updates or the evaluations of members (0.10.0): its runner
        // reads its box more often meanwhile.
        bool awaiting() const
        {
            return (phase_ == phase::updates || phase_ == phase::evaluations) && !expected_.empty();
        }

        bool finished() const { return phase_ == phase::done; }
        // Whether the round under way waits for the evaluations of its step lengths (0.16.0).
        bool evaluating() const { return phase_ == phase::evaluations; }
        // The outer momentum of the consolidation, which the checkpoints keep, each fragment its own (0.16.0).
        const std::vector<float>& momentum() const { return consolidator_.momentum(); }
        // Why the session ended: a reason of close, or the reason given to dissolve().
        const std::string& end_reason() const { return end_reason_; }
        // The sendings decided and not yet taken by the relay: the service keeps stepping, after the
        // end of the session too, until none remains.
        size_t queued() const { return outbox_.size(); }
        const std::vector<float>& state() const { return state_; }
        // The digest of the state, as the rounds publish it.
        std::string digest() const;
        const std::vector<round_record>& history() const { return history_; }
        // The messages refused so far, with their reasons, for the tests and the journal.
        const std::vector<std::string>& refusals() const { return refusals_; }

        /*!
            ensures
                - Writes the engine to store, its keys in the record, the large values that changed since
                  the last checkpoint in parts, and commits. Throws what the store throws.
                - With set_checkpoint_store(), the engine checkpoints there before anything it decided
                  since its last checkpoint leaves for the relay: a store that fails stops the sendings,
                  and the engine restored from the last checkpoint sends again what that checkpoint held,
                  which its members read once, their sequences ignoring a repetition. What the engine read
                  meanwhile it reads again, the messages leaving the relay only once acknowledged.
                - The service checkpoints a new engine before it creates its session on the relay.
        !*/
        void checkpoint(checkpoint_store& store);
        void set_checkpoint_store(checkpoint_store* store) { store_ = store; }
        // The engine of the last checkpoint of store, on the relay r; throws schema_error for a record or a
        // part that cannot be read.
        static std::unique_ptr<master_engine> restore(relay& r, checkpoint_store& store);

    private:
        enum class phase { train, updates, evaluations, done };
        struct restore_tag {};
        master_engine(relay& r, restore_tag);

        struct member
        {
            std::string sign_der, agree_der;
            std::string identity, name;        // of its computer, as its request gave them
            long long seq = 0;                 // of the last message read from it
            long long heard_at = 0;            // when it joined or last sent a message
            long long resynced_at = 0;         // when it last received the state of the session again
            int resyncs = 0;                   // states sent again since its last update taken
            long long share = -1;              // its share of the data of the master, given at its admission
            long long teacher = -1;            // the rank of the teacher its master assigned it, -1 for the draw
            long long teacher_revision = 1;    // of its "teacher" message, which an assignment alone changes
            json teacher_report;               // the "teacher" member of its last report, null before one
            // How the storage of its computer stands as its last report tells it (0.10.0), empty before one; kept
            // in memory alone, unknown again after a restart of the master until its next report.
            std::string storage;
            json managed_report;               // the "managed" member of its last report (0.14.0), null before one
            long long managed_sent_at = 0;     // when it was last sent the configuration, -1 once restored
            // Its contribution (D31), as member_state tells it.
            long long drawn = 0, taken = 0, refused = 0, aligned = 0;
            double reliability = 1, validity = 1, alignment = 0;
        };

        struct data_share
        {
            std::vector<std::string> documents;
            std::string object_id, key;        // once posted on the relay
            json manifest;
            long long posted_at = 0;
            std::string former_id;             // the object it replaced, kept until the next one
            std::string digest;                // SHA-256 of its packed documents, in hexadecimal
        };

        struct admission
        {
            std::string object_id;             // of the state the members joining with it fetch
            std::string digest;                // of that state
            long long epoch = 0;               // whose content key seals it
            json manifest;
            std::vector<std::string> waiting;  // members that have not contributed since
            std::string tokenizer_object_id;   // of the tokenizer posted beside the state, if the session has one
            json tokenizer_manifest;
        };

        void flush();
        void flush_quietly();
        bool advance(long long now);
        void rekey();
        bool choose_cohort(bool ignore_room = false, size_t at_most = 0);
        void announce_round(long long now);
        void end_session(const std::string& reason);
        void resync(const std::string& id);
        long long poll_seconds() const;
        // The slowest pause between two polls that still gives four polls in a round (and in a stage of a secure
        // aggregation), within 10 seconds and an hour.
        long long poll_bound() const;
        // A train phase that opens no round for reason ("paused", "quorum", "room") (0.10.0).
        void tell_idle(const std::string& reason, long long now);
        void acknowledge_read();
        std::string stop_reason(long long now) const;
        void publish(const std::string& type, const json& body);
        void send_to(const std::string& id, const std::string& agree_der, const std::string& type, const json& body);
        // An exclusion to a key, which goes whether or not its agreement key seals it (0.12.0).
        void send_exclusion(const std::string& id, const std::string& agree_der, const json& body);
        void post_object(const std::string& kind, const std::string& data, json& manifest, std::string* id = nullptr);
        void assign_share(member& m);
        void send_data(const std::string& id, member& m);
        // The teachers of a member, in a new revision, in a distillation whose students write their dialogues.
        void send_teacher(const std::string& id, const member& m);
        // The configuration of the students to a member, when the session holds one (0.14.0).
        void send_managed(const std::string& id, member& m);
        // The configuration given to set_managed() in the form it keeps, checked; throws schema_error otherwise.
        static json checked_managed(const json& managed);
        void read_report(const std::string& id, member& m, const json& body);
        // The contributions of the members (D31): an update refused, the alignment of the updates of the round
        // with its direction, and the exclusion of the members whose score stays under min_contribution.
        void note_refusal(const std::string& id);
        // The members the round asked for an update, each one's reliability moved by whether it sent one.
        void score_round();
        void align_round();
        void exclude_weak();
        static void teacher_of(const member& from, member_state& to);
        void decide(bool accepted, double step, const std::vector<float>& direction, const json& manifest);
        bool read_inbox();
        void on_subscription(const std::string& inner);
        // An unsubscription of a computer that asked to join, or that joins, before it became a member: its
        // request goes (0.10.0). False for any other message, which on_subscription() reads.
        bool withdrawn(const std::string& signer, const std::string& inner);
        void join_members();
        void remove_member(const std::string id, const std::string& reason, bool notify);
        // Removes a member whose unsubscription came, noting a departure of its own will (departures()).
        void member_left(const std::string id, const envelope& e);
        void contributed(const std::string& id);
        bool all_heard() const;
        bool take_updates(long long now);
        // The updates of a round of secure aggregation, stage by stage, until their sum is read.
        bool take_secure(long long now);
        // The end of the gathering of a round, its updates in the consolidator: the extension of a round without
        // update, or the direction and the steps the students evaluate.
        bool close_round(long long now, bool moved);
        // Opens the secure aggregation of the round announced: its roster, its seed and its coordinates.
        void open_secure(json& body);
        // The masked input of a member of the round under way, as the master read it from the relay: its bytes.
        std::string read_masked(const object_manifest& m, const std::string& key);
        // Drops what the round of secure aggregation under way keeps on the relay and here.
        void end_secure();
        // Tells among the refusals what the members of the round under way did against the protocol.
        void report_secure();
        void reject_round(const std::string& why);
        // The group of blocks the round under way trains: the accepted rounds modulo the number of groups.
        long long round_group() const;
        /*
            The part of the parameters the round under way takes (0.16.0): its group of blocks in an exact
            aggregation of adapters, its fragment in a session by fragments, 0 otherwise; the number of such parts,
            each with a clipping norm of its own when the norm follows the updates; and the blocks of that part, all
            of them in a session without parts.
        */
        long long round_part() const;
        long long part_count() const;
        std::vector<bool> round_blocks() const;
        // The blocks the consolidation of the round reads with their momentum: those of its fragment in a session
        // by fragments, every block otherwise (an exact aggregation takes no momentum and its updates hold the
        // factor of the round alone).
        std::vector<bool> fragment_selection() const;
        bool take_evaluations(long long now);
        void refuse(const std::string& why);
        void discard(const std::string& student, const envelope& e);
        // Counts a message of a member, its signature checked, that the master refused (max_member_faults), each
        // signed text once in its hour, by the SHA-256 digest given.
        void count_fault(const std::string& key_id, const std::string& digest);
        bool own_object(const std::string& object_id) const;

        relay& relay_;
        relay_outbox outbox_;
        std::string session_;
        dlib::parameter_layout layout_;
        std::vector<float> state_;
        session_settings settings_;
        key_pair sign_, agree_;
        std::string content_key_;
        long long epoch_ = 1, seq_ = 0;
        std::map<std::string, member> members_;   // by the key_id() of their signing key
        std::map<std::string, member> joining_;   // accepted, joining at the next boundary or extension
        std::set<std::string> resyncing_;         // members receiving the state at the next one
        std::set<std::string> admitted_;          // members admitted at the boundary of this step (0.10.0)
        /*
            Keys excluded, declined or gone, never taken again: 4096 at most (0.2.0), those of the smallest
            identifiers going first, the relay keeping every key the owner removed out of the session itself, so
            that requests anyone may write grow neither the state of the master nor its checkpoints without bound
            (remember_removed()).
        */
        std::set<std::string> removed_;
        void remember_removed(const std::string& key_id);
        std::map<std::string, std::string> leaving_;   // members asked to leave with their update, and why
        std::map<std::string, std::string> moved_to_;  // keys moved to another session of the pool, by session
        std::deque<departure> departures_;        // the last members that left of their own will
        long long departures_count_ = 0;
        // The body of an exclusion of key, which names the session a move sends it to.
        json exclusion_body(const std::string& key, const std::string& reason) const;
        std::set<std::string> barred_;            // identities of the computers turned away
        std::map<std::string, long long> contribution_bars_;   // those turned away for harmful updates, and when
        bool paused_ = false;                     // no round opens until the administrator resumes
        long long paused_since_ = 0;              // when the pause began
        // The members asked to leave whose update did not come go, before a round opens or extends.
        void release_leaving();
        // The requests kept and the keys joining are told the end of the session, with its reason.
        void turn_away_waiting(const std::string& reason);
        subscription_rules rules_;
        std::vector<subscription_request> pending_;
        std::map<std::string, long long> pending_seq_;   // the sequence number of each request kept
        std::vector<std::pair<std::string, envelope>> inbox_;
        std::vector<admission> admissions_;
        long long last_position_ = 0;             // of the last message in the box of all
        long long lease_at_ = 0;                  // when the master last renewed the lease of its members
        long long published_at_ = 0;              // when it last published to all, an idle message aside (0.10.0)
        bool deferred_ = false;                   // defer_sendings()
        dlib::delta_consolidator consolidator_;
        dlib::delta_encoder downlink_, downlink_saved_;
        phase phase_ = phase::train;
        long long round_ = 0, deadline_ = 0, after_ = 0, now_ = 1;
        std::map<std::string, bool> heard_;
        std::vector<std::vector<double>> losses_;
        std::vector<size_t> votes_;
        std::vector<double> before_, rises_;
        std::map<std::string, double> lowest_loss_;   // by member, the lowest loss it measured at a state
        std::vector<float> direction_;
        json direction_manifest_;
        std::deque<std::string> directions_;      // the objects of the last directions published
        std::map<std::string, long long> discarded_;   // the last round whose refused objects a student had
        // By member, the start of its hour of refused messages and the digests of their texts (max_member_faults).
        struct fault_hour
        {
            long long start = 0;
            std::set<std::string> texts;
        };
        std::map<std::string, fault_hour> faults_;
        bool direction_posted_ = false;           // whether the round in progress posted one
        bool rekey_ = false;                      // a member left since the key of the epoch went out
        bool cohort_all_ = true;                  // the round in progress draws every member
        std::string cohort_seed_;
        long long cohort_below_ = 0;
        std::set<std::string> selected_;          // the cohort of the round in progress
        std::set<std::string> expected_;          // the members the phase in progress waits for
        bool waiting_room_ = false;               // a round waits for room on the relay
        relay_space polled_space_;                // the room the poll of this step read, when polled_room_
        bool polled_room_ = false;
        long long room_wait_ = 0;                 // the pause the relay gave with a room too small for a round
        long long room_retry_at_ = 0;             // before which a round that waits for room asks no room again
        // The idle message told (tell_idle()): its reason, since when the session opens no round, and when it was
        // last told; no checkpoint keeps them, so that a master started again tells it once more.
        std::string idle_told_;
        long long idle_since_ = 0, idle_told_at_ = 0;
        double fold_seconds_ = 0;                 // seconds this master takes to fold one update
        long long update_bytes_ = 0, update_bytes_round_ = 0;   // the largest update of the last round
        long long acked_master_ = 0, acked_all_ = 0;
        std::deque<std::pair<long long, long long>> floors_;    // round, last position to all before it
        long long started_ = 0;                   // the first step of this master
        long long contributions_ = 0;             // updates taken over the session
        /*
            What the students of the round said of their updates against the clipping norm, one value per
            student, and the bounds that norm stays between, a hundredth and a hundred times the one the
            session opened with.  The median of the values decides, and a round of fewer than
            least_under_reports of them moves nothing: a mean would let one student of a small cohort
            drive the norm to either bound, which either stops the session learning (the floor) or voids
            the clipping and multiplies the noise of every update (the ceiling).
        */
        // The identity of the master, which signs the descriptions of its sessions.
        std::string identity_pem_, identity_der_;
        std::vector<double> under_;
        // The clipping norm of each group of an exact aggregation, or of each fragment (0.16.0).
        std::vector<double> group_clip_norms_;
        /*
            The round of secure aggregation under way, which no checkpoint keeps: whether it opened since this
            master started, its attempt, its members by rank, the coordinates they send, the bound of their
            values, the stage reached with its deadline, the ranks it still waits for and those whose boxes
            came, the masked inputs it read, kept on the relay until the round ends in case one has to be
            taken out of the sum, and the noise multiplier each survivor declared.
        */
        bool secure_open_ = false;
        std::string secure_attempt_;
        secure_aggregation::master_round secure_;
        std::vector<std::string> secure_roster_;
        std::string secure_roster_object_;
        std::map<std::string, size_t> secure_rank_;
        std::vector<size_t> secure_coordinates_;
        double secure_bound_ = 0;
        int secure_stage_ = 0;                  // 0 boxes, 1 inputs, 2 answers
        long long secure_deadline_ = 0;
        std::set<size_t> secure_waiting_, secure_boxed_;
        struct kept_input
        {
            object_manifest manifest;
            std::string key, digest;     // the key of the object, the SHA-256 of the bytes read
        };
        std::map<size_t, kept_input> secure_inputs_;
        std::map<size_t, double> secure_noise_;
        size_t secure_stride_ = 1, secure_reported_ = 0;
        double opening_clip_norm_ = 0;            // what the session opened with, which its checkpoint keeps
        double clip_norm_floor_ = 0;
        double clip_norm_ceiling_ = 0;
        // The bounds the clipping norm stays between, from the norm the session opened with.
        void set_clip_bounds(double opening);
        long long below_quorum_since_ = 0;        // since when the members are fewer than the quorum
        long long last_taken_at_ = 0;             // when a round last took an update, or the first started
        bool blocked_ = false;                    // the first sending waits for room on the relay
        std::string end_reason_;
        std::vector<double> steps_;
        std::vector<round_record> history_;
        std::vector<std::string> refusals_;
        // The checkpoint: the store, the revision of the outbox it holds, the updates the round took (their
        // round and their serialized delta and curvature), which the consolidator does not save, and the
        // revisions of the large values, which name their parts under the tag of this instance.
        checkpoint_store* store_ = nullptr;
        unsigned long long saved_revision_ = 0;
        bool saved_ = false;
        std::vector<std::pair<long long, std::string>> taken_;
        std::vector<std::string> taken_members_;  // the member of each update of taken_ (D31)
        std::set<std::string> sent_;              // the members that sent an update of the round, taken or not
        std::string tag_;
        unsigned long long state_rev_ = 1, downlink_rev_ = 1, saved_downlink_rev_ = 1, consolidator_rev_ = 1,
            direction_rev_ = 1;
        std::vector<data_share> data_;         // the data of the master, by share
        std::string tokenizer_, tokenizer_digest_;   // the tokenizer of the session and its SHA-256
        // The teachers of a distillation whose students write their dialogues, and the last revision an
        // assignment gave a member: a member keeps the revision of its last assignment, 1 before any, so that its
        // draw changes with its assignment alone, never when its teachers are sent again.
        std::string teacher_rule_;
        std::vector<teacher_entry> teachers_;
        long long teacher_revision_ = 1;
        // The configuration of the students of the master (0.14.0), null before set_managed().
        json managed_;
    };

    class student_engine
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                A member of a session: it trains each round its cohort draws it into, once, before the
                deadline, evaluates the steps of the rounds it trained, applies each decision and
                reports to its master every day it sends it nothing else, a member short of room every
                day, a member restored within a day of its last report, and at once when its storage
                gets worse (0.10.0). A member that no longer holds the state of the others asks its
                master for it and takes part in no round until it comes. It leaves on
                nothing the relay alone can cause: only a signature of its master (close,
                dissolution, exclusion), its lease, its budget, its own failures or the bounds its
                session announced end its membership.
        !*/
    public:
        student_engine(relay& r, const std::string& session, const std::string& master_sign_der,
            const std::string& master_agree_der, trainable& model, const session_settings& settings,
            const student_privacy& privacy, unsigned long seed);
        // The same, the layout of the architecture given: the student subscribes before the model is built, as
        // one that waits for the share of the data of its master does.
        student_engine(relay& r, const std::string& session, const std::string& master_sign_der,
            const std::string& master_agree_der, trainable& model, const dlib::parameter_layout& layout,
            const session_settings& settings, const student_privacy& privacy, unsigned long seed);

        std::string sign_public() const { return sign_.public_der(); }
        std::string agree_public() const { return agree_.public_der(); }
        std::string key_id() const { return sign_.key_id(); }

        // Joins the session on the relay, at once and throwing the failure of the relay, and asks the
        // master for a subscription, which that master attaches or declines. The request then belongs
        // to the sendings of the engine, checkpointed
        // before it leaves; subscribed() tells it, after a restore too, and a relay that failed the
        // membership leaves it false, so that the subscription is asked again.
        void subscribe(const subscription_offer& offer);
        bool subscribed() const { return subscribed_; }
        // Leaves the session: the master receives the reason, the relay forgets the membership.
        void unsubscribe(const std::string& reason);

        bool step(long long now);
        // Seconds before the next step has something to do: the pause of the relay when an update waits
        // for room, the deadline of the training of a round this student does not take part in or the day
        // whose quota takes a download refused, six hours at most, or the pause between two polls that the
        // master published (0 when it published none).
        long long poll_after(long long now) const;
        // How the storage of the computer stands, "ok", "low" or "full", which the reports tell the master: a worse
        // state at once once accepted, a better one ten minutes after the last such report at the soonest, at once for
        // a member restored until its first such report, its checkpoint keeping no time of the last one (0.10.0).
        void set_storage(const std::string& state);
        // The state of the storage the last report carried, "ok" before one; a member restored takes the state it
        // restored for told, "ok" while it waits for its acceptance.
        const std::string& storage_told() const { return storage_told_; }

        /*
            In a distillation whose students write their dialogues (D25): the body of the last "teacher" message
            of the master, null before one comes, and the model this member writes its dialogues with
            (drawn_teacher()), empty before its master tells. A message of a revision the member holds already
            changes nothing.
        */
        const json& teacher_body() const { return teacher_body_; }
        std::string teacher() const;
        /*
            requires
                - state is "generating", "ready" or "unavailable", reason one of teacher_unavailable_reasons()
                  for "unavailable" and empty otherwise, dialogues 0 or more.
            ensures
                - Where the generation of the dialogues stands on this computer, which a report tells the
                  master: a change leaves at the next step, at most one each ten minutes besides, the
                  dialogues rounded down to a power of two; the daily report carries it too.
        */
        void set_teacher_state(const std::string& state, const std::string& reason, long long dialogues);

        /*
            The configuration of the students that the master of this member gives (0.14.0): the body of the last
            "managed" message, null before one comes; a revision the member holds already, sent again with the state,
            or an older one the relay gave late, changes nothing.
        */
        const json& managed_body() const { return managed_body_; }
        /*
            requires
                - state is the "managed" member of a report as the wire checks it (check_body()).
            ensures
                - Where that configuration stands on this computer, which a report tells the master: a new revision
                  applied or a change of whether the computer follows it leaves at the next step once the member is
                  accepted, any other change at most once each ten minutes, and the daily report carries it too.
                - Throws schema_error when state is out of its schema.
        */
        void set_managed_state(const json& state);

        long long round() const { return round_; }
        bool accepted() const { return !keys_.empty(); }
        // The first step of this member, 0 before it.
        long long subscribed_at() const { return subscribed_at_; }
        // The reports this engine sent since it was made or restored, for the tests.
        long long reports_sent() const { return reports_sent_; }
        // The sendings decided and not yet taken by the relay, as for the master.
        size_t queued() const { return outbox_.size(); }
        // Whether the student left, or the master declined or excluded it, and why.
        bool stopped() const { return stopped_; }
        const std::string& end_reason() const { return end_reason_; }
        // The session of the pool its master moved this student to (end reason "moved"), empty otherwise.
        const std::string& moved_to() const { return moved_to_; }
        const std::vector<float>& state() const { return state_; }
        // The state this member trains from round to round in a session by fragments (0.16.0), empty otherwise.
        const std::vector<float>& own_state() const { return own_; }
        std::string digest() const;
        const std::vector<std::string>& refusals() const { return refusals_; }
        // The privacy spent so far, infinite once a release without noise left the computer.
        double epsilon_spent() const;
        /*
            The privacy this computer spent on the documents it gave earlier sessions of the same schema, a
            dlib::privacy_accountant serialized, which the budget of this subscription goes on from: a move or a
            version of the schema starts no new budget on the same documents. Called before the first step;
            throws schema_error for bytes that are no accountant. spending() gives what the subscription spent,
            that prior spending included, serialized.
        */
        void set_prior_spending(const std::string& serialized);
        std::string spending() const;
        // The clipping norm of the session as this student knows it, which the master moves.
        double clip_norm() const;
        // Whether the student stopped contributing at the bound of its budget.
        bool exhausted() const { return exhausted_; }
        // The loss of its held-out data at the state of the last round it trained, and that round (-1 for
        // none): on the documents of the computer it never leaves the computer.
        double local_loss() const { return local_loss_; }
        long long local_round() const { return local_round_; }
        /*
            The bytes of the last update this student sealed for its master, serialized before the sealing of its
            chunks, or of its masked input in a secure aggregation, with those of its summary of curvature (none on
            the documents of the computer, nor in a secure aggregation), its round, -1 before the first, and the
            count of the updates sealed, an update sealed again for its round included (0.12.0); kept in memory
            alone, for the journal of the host.
        */
        unsigned long long upload_count() const { return upload_count_; }
        long long upload_round() const { return upload_round_; }
        long long upload_bytes() const { return upload_bytes_; }
        long long upload_curvature_bytes() const { return upload_curvature_bytes_; }
        // Makes the privacy of the student at least as strict as floor: the larger noise, the smaller
        // budget and the smaller delta, as the local policy of the computer asks after a restore.
        void restrict_privacy(const privacy_rules& floor);
        const student_privacy& privacy() const { return privacy_; }

        // The share of the data of its master, null until it comes, shared with its receiver and never changed;
        // data_revision() grows when one comes.
        typedef std::shared_ptr<const std::vector<std::string>> documents_ptr;
        documents_ptr data() const { return data_; }
        unsigned long long data_revision() const { return data_revision_; }
        // The bytes of documents a share may hold for this student (accept_master_data and master_data_mb of its
        // policy), 0 to refuse the data of its master; the receiver gets a share when it comes, and the share the
        // checkpoint holds when the runner restores the engine.
        void set_data_limit(long long bytes) { data_limit_ = bytes; }
        // The session brings the data of its master (its description says so): a round that finds this
        // student without its share asks the master for the state and the share again.
        void set_expects_data(bool expects) { expects_data_ = expects; }
        void set_data_receiver(std::function<void(documents_ptr)> receiver) { data_receiver_ = std::move(receiver); }

        // The tokenizer of the session, null until it comes with the state, shared with its receiver and never
        // changed in place; the receiver gets it when it comes, and the one the checkpoint holds when the runner
        // restores the engine.
        typedef std::shared_ptr<const std::string> tokenizer_ptr;
        tokenizer_ptr tokenizer() const { return tokenizer_; }
        // The SHA-256 of the tokenizer the description of the session publishes: a state without that tokenizer,
        // or with another one, is refused. Empty for a session of byte tokens.
        void set_expected_tokenizer(const std::string& digest) { expected_tokenizer_ = digest; }
        void set_tokenizer_receiver(std::function<void(tokenizer_ptr)> receiver)
        {
            tokenizer_receiver_ = std::move(receiver);
        }

        // As for the master: the checkpoint of the engine, kept before anything it decided leaves.
        void checkpoint(checkpoint_store& store);
        void set_checkpoint_store(checkpoint_store* store) { store_ = store; }
        // The engine of the last checkpoint of store, on the relay r and training model, whose parameters it
        // sets before it trains or evaluates.
        static std::unique_ptr<student_engine> restore(relay& r, trainable& model, checkpoint_store& store);
        /*
            What the subscription of the last checkpoint of store spent of its privacy (spending()), read
            without a model and without a step, with whether a budget bounded it: the host of a student keeps
            it for the next session of the schema when the subscription ends without its runner. Throws as
            restore() does.
        */
        static std::string spending_of(relay& r, checkpoint_store& store, bool& bounded);

    private:
        struct restore_tag {};
        student_engine(relay& r, trainable& model, restore_tag);
        void flush();
        void flush_quietly();
        void settle();
        bool advance();
        void send(const std::string& type, const json& body, const std::string& tag = std::string());
        std::string fetch_object(const object_manifest& m, const std::string& key);
        const std::string& epoch_key(long long epoch) const;
        json seal_object_for_master(const std::string& kind, const std::string& data);
        // Reads the box of this member; held tells that a message waits there for the quota of a later day.
        // The messages of the own box of this member that a poll read, in their order.
        bool read_own_box(bool& held, const std::vector<std::pair<long long, std::string>>& messages);
        void on_state(const envelope& e);
        void ask_resync(const std::string& why);
        void on_data(const envelope& e);
        void on_teacher(const envelope& e);
        void on_managed(const envelope& e);
        void on_round(const envelope& e);
        // The release of the update of a round of secure aggregation, and the two messages of its master that
        // follow: the boxes of the neighbours, and the survivors and the dropped.
        void release_secure(const envelope& e, std::vector<float>& delta, const std::vector<bool>& trained);
        // The noise multiplier of what this member releases itself in the round: the one of its policy, spread over
        // the threshold of the secure aggregation (0.12.0).
        double released_multiplier() const;
        void on_secure_inbox(const envelope& e);
        void on_secure_unmask(const envelope& e);
        // Takes the roster of a round of secure aggregation before the training: false when this member is not
        // in it, the round then left to the others.
        bool join_secure(const envelope& e);
        void failed_training();
        void on_decision(const envelope& e);
        /*
            Whether the quota of a day of the computer can store the update of the round under way (D31), its
            size taken by expected_update_bytes(): false while a refusal of the day holds, the round then left
            to the others; an update that the quota of a whole day cannot store ends the membership.
        */
        bool admits_update();
        // Notes once a day among the refusals what the quota of a day of the computer holds back.
        void note_quota(const std::string& what);

        relay& relay_;
        relay_outbox outbox_;
        std::string session_;
        std::string master_sign_, master_agree_;
        trainable& model_;
        session_settings settings_;
        // The clipping norm this student first read of the session: the norm a round tells it stays within
        // a hundredth and a hundred times that one, as it does for the master that moves it.
        double opening_clip_norm_ = 0;
        key_pair sign_, agree_;
        std::map<long long, std::string> keys_;   // content keys by epoch
        long long seq_ = 0, master_seq_ = 0, master_seq_own_ = 0, after_all_ = 0, after_own_ = 0;
        bool stopped_ = false;
        std::string end_reason_;
        std::string moved_to_;                    // the session a move named, kept by no checkpoint
        long long heard_at_ = 0;                  // when the master last signed a message to all
        long long reported_at_ = 0;               // when this member last reported to its master
        long long told_master_at_ = 0;            // when an update or an evaluation of it last left (0.10.0)
        long long reports_sent_ = 0;
        long long trained_tokens_ = 0;
        long long round_ = 0;
        std::vector<float> state_;
        // The state a member of a session by fragments trains from round to round (0.16.0), empty otherwise.
        std::vector<float> own_;
        bool have_state_ = false;
        dlib::parameter_layout layout_;
        dlib::delta_encoder uplink_;
        // The residual of the secure aggregation: what the rounds of a member left out of its updates, the part
        // clipped away included; the round under way, which no checkpoint keeps, and its input encoded.
        std::vector<float> secure_residual_;
        secure_aggregation::member_round secure_member_;
        std::string secure_attempt_;              // the seed of the attempt of that round, in hexadecimal
        std::vector<uint32_t> secure_input_;
        // The attempts of the round under way whose input this member released, by their seed (0.12.0), kept with
        // the checkpoint: a seed released already is refused, so that no pair seed and no key of a box serves twice.
        long long secure_answered_round_ = -1;
        std::set<std::string> secure_answered_;
        std::vector<float> direction_;
        long long direction_round_ = -1;
        long long trained_round_ = -1, evaluated_round_ = -1;
        long long now_ = 1;
        student_privacy privacy_;
        dlib::privacy_accountant spent_;
        bool exhausted_ = false;
        int failed_rounds_ = 0;                   // trainings in a row that failed for good
        long long stuck_since_ = 0;               // since when the master writes what this member cannot read
        long long skipped_round_ = -1;            // a round whose cohort leaves this member out
        long long withdrawn_round_ = -1;          // a round whose update could not be stored in time
        long long quota_until_ = 0;               // until when a download the quota of the day refused waits
        long long quota_noted_day_ = -1;          // the last day whose quota a refusal noted
        long long deadline_ = 0;                  // of the round in progress
        long long poll_ = 0;                      // the pause between two polls the master published
        long long acked_own_ = 0;
        long long subscribed_at_ = 0;             // the first step of this member
        bool syncing_ = false;                    // this member waits for the state of the session again
        long long resync_at_ = 0;                 // when it last asked its master for that state
        std::map<long long, std::pair<long long, dlib::compressed_delta>> unsent_;   // operation: round, update
        std::string storage_ = "ok";
        // The noise of the privacy of what this student releases, its votes and its rounding: a generator no
        // reader of the releases can predict, which no checkpoint keeps.
        secure_random noise_;
        std::vector<std::string> refusals_;
        checkpoint_store* store_ = nullptr;
        unsigned long long saved_revision_ = 0;
        bool saved_ = false;
        std::string tag_;
        unsigned long long state_rev_ = 1, uplink_rev_ = 1, direction_rev_ = 1, own_rev_ = 1;
        double local_loss_ = std::numeric_limits<double>::quiet_NaN();
        long long local_round_ = -1;
        long long upload_round_ = -1, upload_bytes_ = 0, upload_curvature_bytes_ = 0;
        unsigned long long upload_count_ = 0;
        bool subscribed_ = false;
        documents_ptr data_;                      // the share of the data of the master
        std::string data_digest_;                 // SHA-256 of its packed documents, in hexadecimal
        std::string refused_data_digest_;         // that of a share whose documents were refused (0.19.0)
        unsigned long long data_revision_ = 0, data_rev_ = 1;
        long long data_limit_ = 0;
        bool expects_data_ = false;
        std::function<void(documents_ptr)> data_receiver_;
        tokenizer_ptr tokenizer_;                 // the tokenizer of the session
        std::string tokenizer_digest_, expected_tokenizer_;
        unsigned long long tokenizer_rev_ = 1;
        std::function<void(tokenizer_ptr)> tokenizer_receiver_;
        json teacher_body_;                       // the last "teacher" message of the master, null before one
        json teacher_state_;                      // the "teacher" member of the next report, null for none
        json teacher_told_;                       // the one the last report carried
        long long teacher_told_at_ = 0;           // when a report last carried a change of it
        json managed_body_;                       // the body of the last "managed" message (0.14.0), null for none
        json managed_state_;                      // the "managed" member of the next report, null for none
        json managed_told_;                       // the one the last report carried
        long long managed_told_at_ = 0;           // when a report last carried a change of it
        // The state of the storage the last report carried, and when a report of its own last carried a change of
        // it (0.10.0); in memory alone, a restored member taking the state it restored for told, "ok" while it
        // waits for its acceptance.
        std::string storage_told_ = "ok";
        long long storage_told_at_ = 0;
        // A member restored that sent no report since (0.10.0): its next report leaves within a day of its last one,
        // whatever it sent meanwhile, so that its master learns the state of its storage the restore took for told.
        bool unreported_ = false;
        // A report that carries what changed of the generation, when the time allows it; the caller sends it.
        json report_body();
    };

    // How bad a state of the storage is (0.10.0): 0 for "ok" and any other, 1 for "low", 2 for "full".
    int storage_rank(const std::string& state);

    /*
        The documents of a share of the data of a master, each behind its length on eight bytes; unpack_documents()
        throws schema_error on bytes out of that form, holding more than max_documents or a document that is no text
        (utf8_text(), 0.19.0), which as_text takes in its text form instead (text_form()), as a checkpoint of a former
        version holds it, setting *rewritten when given.
    */
    std::string pack_documents(const std::vector<std::string>& documents);
    std::vector<std::string> unpack_documents(const std::string& bytes, size_t max_documents = 10000000,
        bool as_text = false, bool* rewritten = nullptr);

    // The data a session of a master carries at most, its shares together: each share then fits in one object
    // of the relay, which bounds an object at 2 GiB and counts them against the installation of the master.
    const long long max_master_data_bytes = 1LL << 30;

    // Splits documents into shares of close sizes, the largest documents first, each to the share that holds the
    // fewest bytes: as many shares as asked (one when 0 is asked), fewer when there are fewer documents, none
    // empty, and none without documents.
    std::vector<std::vector<std::string>> split_documents(std::vector<std::string> documents, size_t shares);

    // A share of the data of a master that a member needs a week after its object went goes again on the
    // relay under a new key, within the retention of its objects (14 days by default).
    const long long data_refresh_seconds = 7 * 86400;

    // The lease of the members: renewed every day, lost after 14 days without a signed message.
    const long long lease_seconds = 86400;
    const long long lease_days = 14;
    // A member that sends nothing for 7 days is removed by its master.
    const long long master_lease_days = 7;
    // The directions a master keeps on the relay, those of its last rounds: a member further behind
    // asks its master for the state of the session, which it receives at the next round boundary or
    // extension, once a day at most; a member that asks a fourth time without an update taken in
    // between is excluded (out_of_sync).
    const size_t kept_directions = 8;
    const int max_resyncs = 3;
    /*
        A member whose messages, its own signature checked, the master refuses more than this within an hour sends
        what no program of Albireo-Training sends: a message for another session or another recipient, of a type a
        member never sends, or out of form. Its master excludes it (excluded), the refusals saying why. A replay
        counts against no one: the relay, which holds the sealed messages of a member, could replay them.
    */
    const int max_member_faults = 32;

    // The largest objects a layout can give: a compressed delta and a summary of curvature.
    long long delta_bound(const dlib::parameter_layout& layout);
    long long curvature_bound(const dlib::parameter_layout& layout);
    // The bytes a delta takes under a codec, with a quarter of margin, which bounds what a master reads of
    // an update; and the bytes an update of a student stores on the relay with the codec of the session,
    // its curvature and its message included, as the relay counts them, with a quarter of margin.
    long long expected_delta_bytes(const dlib::parameter_layout& layout, const dlib::delta_codec_options& codec);
    long long expected_update_bytes(const dlib::parameter_layout& layout, const session_settings& settings,
        bool curvature);

    /*
        For the tests of the reading of earlier checkpoints: the records the engines write from then on take the
        layout of version (10 to the current one, 0 setting the current one back), which a test then restores.
    */
    void write_checkpoints_as(int version);

}
}

#endif // ALBIREO_TRAINING_CORE_ROUND_H_
