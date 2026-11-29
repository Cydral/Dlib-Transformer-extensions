// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_SESSION_RUNNER_H_
#define ALBIREO_TRAINING_CORE_SESSION_RUNNER_H_

#include <atomic>
#include <condition_variable>
#include <functional>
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
                The trainable of a session on the worker of the moment. Before each call it makes
                sure that the worker of the current generation holds the model: if not, feed() gives
                it the tokenizer and the corpus (send_tokenizer(), send_text()), and the model is
                built anew. Every call throws worker_failure while no worker answers, and a call that
                needs the parameters throws it, transient, until they are set on a worker started
                anew.
        !*/
    public:
        worker_trainable(worker_client& client, const std::atomic<unsigned long>& generation,
            std::function<void(worker_client&)> feed, const std::string& architecture_id,
            const training_options& options);

        // Loads the model on the worker of the current generation if it does not hold it yet.
        void ensure();

        dlib::parameter_layout layout() override;
        void get_parameters(std::vector<float>& out) override;
        void set_parameters(const std::vector<float>& in) override;
        double train_step(std::vector<float>* squares) override;
        double train_steps(long long count, long long curvature_every, std::vector<float>* squares) override;
        double evaluation_loss() override;
        double tokens_per_step() override;

    private:
        void ensure_primed();

        worker_client& client_;
        const std::atomic<unsigned long>& generation_;
        std::function<void(worker_client&)> feed_;
        std::string architecture_;
        training_options options_;
        std::unique_ptr<remote_trainable> remote_;
        unsigned long loaded_ = 0;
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
        training_options training;
        subscription_offer offer;
        std::string proof_key;                 // empty for a public session
        unsigned long seed = 1;
        double poll_seconds = 600;             // between two steps with nothing to do, before the master tells
        double retry_seconds = 60;             // first bound of the backoff after a failure
        double retry_ceiling_seconds = 1800;   // largest bound of the backoff
    };

    class student_runner
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                A subscription run by a thread of its own: start() subscribes once the worker holds
                the model, then steps the engine until the membership ends and what it decided to
                send has left; a relay that refuses the membership for good ends it too
                ("join_refused"). stop() ends the thread at its next wait, cancelling the request the
                worker computes; the engine is gone with it. A request to the relay in progress runs
                to its end (minutes for a chunk on a slow link): a service that stops first calls
                albireo::http_cancel_all(), which stops it at once. clock() gives the time in seconds
                since 1970.
        !*/
    public:
        student_runner(relay& r, worker_client& client, const std::atomic<unsigned long>& generation,
            std::function<void(worker_client&)> feed, const student_session& session,
            std::function<long long()> clock);
        ~student_runner();

        void start();
        void stop();
        // Wakes the thread before the end of its wait, when the service knows there is something to do.
        void wake();
        // How the storage of the computer stands (storage_state()), which the daily report tells the master.
        void set_storage(const std::string& state);

        struct status
        {
            bool running = false;
            bool accepted = false;
            bool stopped = false;              // the membership ended
            bool finished = false;             // ended, and nothing left to send
            std::string end_reason;
            long long round = 0;
            std::string digest;                // of the state the student holds
            double epsilon = 0;
            size_t queued = 0;
            std::string last_error;
        };
        status snapshot() const;

    private:
        void run();
        // Waits seconds at most; true when wake() ended the wait.
        bool wait_for(double seconds);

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
        std::string storage_ = "ok";
        status status_;
    };
}
}

#endif // ALBIREO_TRAINING_CORE_SESSION_RUNNER_H_
