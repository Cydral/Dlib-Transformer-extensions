// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "session_runner.h"

#include <chrono>
#include <cmath>
#include <random>
#include <utility>
#include "pacing.h"

namespace albireo
{
namespace training
{
    worker_trainable::worker_trainable(worker_client& client, const std::atomic<unsigned long>& generation,
        std::function<void(worker_client&)> feed, const std::string& architecture_id, const training_options& options)
        : client_(client), generation_(generation), feed_(std::move(feed)), architecture_(architecture_id),
          options_(options)
    {
    }

    void worker_trainable::ensure()
    {
        // A worker started since the model was built holds nothing of the session: it receives the
        // corpus and the model again. A worker that fails meanwhile fails the call, which comes back.
        const unsigned long generation = generation_.load();
        if (remote_ && loaded_ == generation)
            return;
        remote_.reset();
        primed_ = false;
        feed_(client_);
        std::unique_ptr<remote_trainable> fresh(new remote_trainable(client_, architecture_, options_));
        // The engine keeps the layout of the first model: every later one has to match it.
        if (built_ && fresh->layout() != layout_)
            throw worker_failure("the worker built another layout than before");
        layout_ = fresh->layout();
        built_ = true;
        remote_ = std::move(fresh);
        loaded_ = generation;
    }

    dlib::parameter_layout worker_trainable::layout()
    {
        ensure();
        return remote_->layout();
    }

    void worker_trainable::ensure_primed()
    {
        ensure();
        // A worker started anew since the parameters were set holds a model of its own: what it would
        // compute belongs to no round, and the engine takes the round again from its state.
        if (!primed_)
            throw worker_failure("the worker started anew since the parameters were set");
    }

    void worker_trainable::get_parameters(std::vector<float>& out)
    {
        ensure_primed();
        remote_->get_parameters(out);
    }

    void worker_trainable::set_parameters(const std::vector<float>& in)
    {
        ensure();
        remote_->set_parameters(in);
        primed_ = true;
    }

    double worker_trainable::train_step(std::vector<float>* squares)
    {
        ensure_primed();
        return remote_->train_step(squares);
    }

    double worker_trainable::train_steps(long long count, long long curvature_every, std::vector<float>* squares)
    {
        ensure_primed();
        return remote_->train_steps(count, curvature_every, squares);
    }

    double worker_trainable::evaluation_loss()
    {
        ensure_primed();
        return remote_->evaluation_loss();
    }

    double worker_trainable::tokens_per_step()
    {
        ensure();
        return remote_->tokens_per_step();
    }

// ----------------------------------------------------------------------------------------

    student_runner::student_runner(relay& r, worker_client& client, const std::atomic<unsigned long>& generation,
        std::function<void(worker_client&)> feed, const student_session& session, std::function<long long()> clock)
        : relay_(r), client_(client), session_(session), clock_(std::move(clock)),
          model_(client, generation, std::move(feed), session.architecture, session.training)
    {
    }

    student_runner::~student_runner()
    {
        stop();
    }

    void student_runner::start()
    {
        std::lock_guard<std::mutex> lock(m_);
        if (thread_.joinable())
            return;
        stop_ = false;
        status_.running = true;
        thread_ = std::thread([this] { run(); });
    }

    void student_runner::stop()
    {
        {
            std::lock_guard<std::mutex> lock(m_);
            stop_ = true;
        }
        cv_.notify_all();
        // A request the worker computes is abandoned at its next step.
        client_.cancel();
        if (thread_.joinable())
            thread_.join();
    }

    void student_runner::wake()
    {
        {
            std::lock_guard<std::mutex> lock(m_);
            woken_ = true;
        }
        cv_.notify_all();
    }

    void student_runner::set_storage(const std::string& state)
    {
        std::lock_guard<std::mutex> lock(m_);
        storage_ = state;
    }

    student_runner::status student_runner::snapshot() const
    {
        std::lock_guard<std::mutex> lock(m_);
        return status_;
    }

    bool student_runner::wait_for(double seconds)
    {
        std::unique_lock<std::mutex> lock(m_);
        cv_.wait_for(lock, std::chrono::duration<double>(seconds), [this] { return stop_ || woken_; });
        const bool woken = woken_;
        woken_ = false;
        return woken;
    }

    void student_runner::run()
    {
        bool subscribed = false;
        std::random_device device;
        retry_pacing pacing(session_.retry_seconds, session_.retry_ceiling_seconds,
            (static_cast<uint64_t>(device()) << 32) ^ device() ^ session_.seed);
        // On the clock of the session, the time before which a step has nothing to do: the pause the master
        // published, the end of a round this member does not take part in, or the pause the relay gave to an
        // update waiting for room. The thread wakes at least every poll_seconds to look at the clock.
        long long next_step_at = 0;
        while (true)
        {
            {
                std::lock_guard<std::mutex> lock(m_);
                if (stop_)
                    break;
            }
            double wait = session_.poll_seconds;
            try
            {
                bool moved = false;
                if (!engine_)
                {
                    // The engine takes the layout of the model, which the worker builds first.
                    model_.ensure();
                    engine_.reset(new student_engine(relay_, session_.session, session_.master_sign_der,
                        session_.master_agree_der, model_, session_.settings, session_.privacy, session_.seed));
                }
                if (!subscribed)
                {
                    try
                    {
                        engine_->subscribe(session_.offer, session_.proof_key);
                    }
                    catch (const unavailable& e)
                    {
                        if (e.transient() || e.full())
                            throw;
                        // The relay refuses the membership for good (a key removed, a closed session, the
                        // keys of the installation spent): the subscription cannot run.
                        std::lock_guard<std::mutex> lock(m_);
                        status_.last_error = e.what();
                        status_.end_reason = "join_refused";
                        status_.stopped = status_.finished = true;
                        break;
                    }
                    subscribed = true;
                    moved = true;
                }
                if (next_step_at == 0 || clock_() >= next_step_at)
                {
                    {
                        std::lock_guard<std::mutex> lock(m_);
                        engine_->set_storage(storage_);
                    }
                    moved = engine_->step(clock_()) || moved;
                    pacing.succeeded();
                    next_step_at = 0;
                    if (!moved)
                    {
                        const long long hint = engine_->poll_after(clock_());
                        if (hint > 0)
                            next_step_at = clock_() + static_cast<long long>(std::llround(pacing.poll(
                                std::max(30.0, std::min(6.0 * 3600, static_cast<double>(hint))))));
                    }
                }
                wait = pacing.poll(session_.poll_seconds);
                if (next_step_at > 0)
                    wait = std::min(wait, std::max(0.0, static_cast<double>(next_step_at - clock_())));
                std::lock_guard<std::mutex> lock(m_);
                status_.accepted = engine_->accepted();
                status_.stopped = engine_->stopped();
                status_.end_reason = engine_->end_reason();
                status_.round = engine_->round();
                status_.epsilon = engine_->epsilon_spent();
                status_.queued = engine_->queued();
                status_.digest = engine_->digest();
                status_.last_error.clear();
                if (status_.stopped && status_.queued == 0)
                {
                    status_.finished = true;
                    break;
                }
                if (moved)
                    wait = 0;
            }
            catch (const unavailable& e)
            {
                std::lock_guard<std::mutex> lock(m_);
                status_.last_error = e.what();
                if (!e.transient() && !engine_)
                {
                    // The worker refuses the session for good (an architecture it does not hold, a
                    // corpus too short): the subscription cannot run.
                    status_.stopped = status_.finished = true;
                    break;
                }
                wait = pacing.after_failure(static_cast<double>(e.retry_after()));
            }
            catch (const std::exception& e)
            {
                std::lock_guard<std::mutex> lock(m_);
                status_.last_error = e.what();
                wait = pacing.after_failure(0);
            }
            // A wake from the service brings the next step forward.
            if (wait > 0 && wait_for(wait))
                next_step_at = 0;
        }
        std::lock_guard<std::mutex> lock(m_);
        status_.running = false;
    }
}
}
