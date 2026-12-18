// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "session_runner.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <random>
#include <set>
#include <stdexcept>
#include <utility>
#include "../../albireo/common/json.h"
#include "../../albireo/common/log.h"
#include "../../albireo/common/platform.h"
#include "pacing.h"

namespace albireo
{
namespace training
{
    worker_trainable::worker_trainable(worker_client& client, const std::atomic<unsigned long>& generation,
        std::function<void(worker_client&)> feed, const std::string& architecture_id, const training_options& options,
        std::function<unsigned long()> revision, std::shared_ptr<const adapter_settings> adapters,
        std::function<unsigned long()> additions, std::function<bool(worker_client&)> append,
        std::function<bool()> slice_done, std::function<void()> next_slice, std::function<void(double)> trained)
        : client_(client), generation_(generation), feed_(std::move(feed)), architecture_(architecture_id),
          options_(options), revision_(std::move(revision)), adapters_(std::move(adapters)),
          additions_(std::move(additions)), append_(std::move(append)), slice_done_(std::move(slice_done)),
          next_slice_(std::move(next_slice)), trained_tokens_(std::move(trained))
    {
    }

    void worker_trainable::ensure()
    {
        // A worker started since the model was built holds nothing of the session, and one fed before the corpus
        // changed holds documents the corpus may no longer hold: it receives the corpus and the model again. A
        // worker that fails meanwhile fails the call, which comes back.
        const unsigned long generation = generation_.load();
        const unsigned long revision = revision_ ? revision_() : 0;
        if (remote_ && loaded_ == generation && fed_ == revision && !renew_)
            return;
        // The count of the texts added, read before the feed: a text added meanwhile comes at a later feed.
        const unsigned long additions = additions_ ? additions_() : 0;
        remote_.reset();
        primed_ = false;
        feed_(client_);
        std::unique_ptr<remote_trainable> fresh(adapters_ ? new remote_trainable(client_, *adapters_, options_) :
            new remote_trainable(client_, architecture_, options_));
        // The engine keeps the layout of the first model: every later one has to match it.
        if (built_ && fresh->layout() != layout_)
            throw worker_failure("the worker built another layout than before");
        layout_ = fresh->layout();
        built_ = true;
        fresh->select_blocks(trained_);
        remote_ = std::move(fresh);
        loaded_ = generation;
        fed_ = revision;
        fed_additions_ = additions;
        renew_ = false;
    }

    void worker_trainable::begin_computation()
    {
        /*
            The worker receives the texts added since its last feed before the round computes: appended to the
            corpus its model reads, or with a feed and a model built anew at the next call (0.15.0). A worker that
            failed meanwhile is fed anew at the next call whatever this gives.
        */
        if (additions_ && additions_() != fed_additions_)
        {
            const unsigned long additions = additions_();
            bool appended = false;
            if (remote_ && append_ && !renew_ && loaded_ == generation_.load())
            {
                try
                {
                    appended = append_(client_);
                }
                catch (const std::exception&)
                {
                    appended = false;
                }
            }
            if (appended)
                fed_additions_ = additions;
            else
                renew_ = true;
        }
        // A corpus larger than the bound of the worker: the next slice once the rounds trained as many tokens as the
        // slice holds, a count the corpus keeps across the feeds and the starts of the service.
        if (slice_done_ && slice_done_())
        {
            if (next_slice_)
                next_slice_();
            renew_ = true;
        }
    }

    void worker_trainable::select_blocks(const std::vector<bool>& trained)
    {
        ensure();
        remote_->select_blocks(trained);
        trained_ = trained;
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
        const double loss = remote_->train_step(squares);
        if (trained_tokens_)
            trained_tokens_(remote_->tokens_per_step());
        return loss;
    }

    double worker_trainable::train_steps(long long count, long long curvature_every, std::vector<float>* squares)
    {
        ensure_primed();
        const double loss = remote_->train_steps(count, curvature_every, squares);
        if (trained_tokens_)
            trained_tokens_(remote_->tokens_per_step() * static_cast<double>(count));
        return loss;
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
          model_(client, generation, std::move(feed), session.architecture, session.training, session.corpus_revision,
              session.adapters, session.corpus_additions, session.corpus_append, session.corpus_slice_done,
              session.corpus_next_slice, session.corpus_trained)
    {
    }

    student_runner::~student_runner()
    {
        stop();
    }

    void student_runner::restore()
    {
        if (!session_.store)
            throw std::logic_error("student_runner: no store to restore from");
        std::unique_ptr<student_engine> e = student_engine::restore(relay_, model_, *session_.store);
        e->set_checkpoint_store(session_.store);
        // The privacy of the session, from the policy the subscription joined with and the rules of its master,
        // holds for the engine restored as well, whatever its checkpoint says.
        privacy_rules floor;
        floor.noise_multiplier = session_.privacy.noise_multiplier;
        floor.max_epsilon = session_.privacy.max_epsilon;
        floor.delta = session_.privacy.delta;
        e->restrict_privacy(floor);
        e->set_data_limit(session_.data_limit);
        e->set_expects_data(session_.master_data);
        e->set_data_receiver(session_.data_receiver);
        e->set_expected_tokenizer(session_.tokenizer_digest);
        e->set_tokenizer_receiver(session_.tokenizer_receiver);
        // The share of the data of the master and the tokenizer the checkpoint holds feed the worker again.
        if (session_.data_receiver && e->data())
            session_.data_receiver(e->data());
        if (session_.tokenizer_receiver && e->tokenizer())
            session_.tokenizer_receiver(e->tokenizer());
        std::lock_guard<std::mutex> lock(m_);
        engine_ = std::move(e);
        read_engine();
    }

    void student_runner::start()
    {
        std::lock_guard<std::mutex> lock(m_);
        if (thread_.joinable())
            return;
        stop_ = false;
        stopping_.reset();
        status_.running = true;
        thread_ = std::thread([this] { run(); });
    }

    void student_runner::stop()
    {
        {
            std::lock_guard<std::mutex> lock(m_);
            stop_ = true;
        }
        stopping_.stop();
        cv_.notify_all();
        if (!thread_.joinable())
            return;
        /*
            A request the worker computes is abandoned at its next step, and so is one the thread sends just after a
            cancellation: the thread is cancelled until it ends. A computation that does not end within ten seconds
            is released, its answer no longer waited for (0.10.0).
        */
        const auto released_after = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (true)
        {
            client_.cancel();
            if (std::chrono::steady_clock::now() >= released_after)
                client_.release("the session stops");
            std::unique_lock<std::mutex> lock(m_);
            if (cv_.wait_for(lock, std::chrono::milliseconds(100), [this] { return !status_.running; }))
                break;
        }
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
        /*
            A state worse than the one the last report carried wakes the thread once the member is accepted (0.10.0):
            the engine reports it at once. A better one waits for the next step, which reports it ten minutes after
            the last such report at the soonest (at once for a member restored, until its first such report), so that
            a state that comes and goes costs no request.
        */
        {
            std::lock_guard<std::mutex> lock(m_);
            if (state == storage_)
                return;
            storage_ = state;
            if (!status_.accepted || storage_rank(state) <= storage_rank(storage_told_))
                return;
            woken_ = true;
        }
        cv_.notify_all();
    }

    void student_runner::set_managed_state(const json& state)
    {
        {
            std::lock_guard<std::mutex> lock(m_);
            if (state == managed_state_)
                return;
            // Checked now, as the engine checks it, so that the caller learns at once of a state out of its form.
            if (!managed_report_form(state))
                throw schema_error("a state of the configuration of the students out of the schema of a report");
            managed_state_ = state;
            managed_changed_ = true;
        }
        wake();
    }

    void student_runner::set_teacher_state(const std::string& state, const std::string& reason, long long dialogues)
    {
        {
            std::lock_guard<std::mutex> lock(m_);
            if (state == teacher_state_ && reason == teacher_reason_ && dialogues == teacher_dialogues_)
                return;
            teacher_state_ = state;
            teacher_reason_ = reason;
            teacher_dialogues_ = dialogues;
            teacher_changed_ = true;
        }
        wake();
    }

    void student_runner::leave(const std::string& reason)
    {
        {
            std::lock_guard<std::mutex> lock(m_);
            leave_reason_ = reason.empty() ? std::string("student_left") : reason;
        }
        wake();
        // The computation under way stops at its next step, so that the unsubscription leaves at once (0.10.0).
        client_.cancel();
    }

    student_runner::status student_runner::snapshot() const
    {
        std::lock_guard<std::mutex> lock(m_);
        status s = status_;
        // The last error may carry the words of a relay or of another computer: it reads as one line (0.19.0).
        s.last_error = log_text(s.last_error);
        return s;
    }

    bool student_runner::wait_for(double seconds)
    {
        std::unique_lock<std::mutex> lock(m_);
        cv_.wait_for(lock, std::chrono::duration<double>(seconds), [this] { return stop_ || woken_; });
        const bool woken = woken_;
        woken_ = false;
        return woken;
    }

    std::string student_runner::spending() const
    {
        std::lock_guard<std::mutex> lock(m_);
        return engine_ ? engine_->spending() : std::string();
    }

    void student_runner::read_engine()
    {
        status_.accepted = engine_->accepted();
        status_.stopped = engine_->stopped();
        status_.end_reason = engine_->end_reason();
        status_.moved_to = engine_->moved_to();
        status_.round = engine_->round();
        status_.epsilon = engine_->epsilon_spent();
        status_.epsilon_max = session_.privacy.max_epsilon;
        status_.clip_norm = engine_->clip_norm();
        status_.queued = engine_->queued();
        status_.digest = engine_->digest();
        status_.local_loss = engine_->local_loss();
        status_.local_round = engine_->local_round();
        status_.subscribed = engine_->subscribed();
        storage_told_ = engine_->storage_told();
        const json& teachers = engine_->teacher_body();
        status_.teacher = engine_->teacher();
        status_.teacher_revision = teachers["revision"].as_int(0);
        status_.teacher_rule = teachers["rule"].as_string();
        status_.teacher_count = static_cast<long long>(teachers["teachers"].size());
        status_.managed = engine_->managed_body();
        status_.upload_count = engine_->upload_count();
        status_.upload_round = engine_->upload_round();
        status_.upload_bytes = engine_->upload_bytes();
        status_.upload_curvature_bytes = engine_->upload_curvature_bytes();
    }

    void student_runner::run()
    {
        // The requests of this thread to the relay end once the runner is told to stop (0.10.0).
        set_thread_scope(&stopping_);
        std::random_device device;
        retry_pacing pacing(session_.retry_seconds, session_.retry_ceiling_seconds,
            (static_cast<uint64_t>(device()) << 32) ^ device() ^ session_.seed);
        // On the clock of the session, the time before which a step has nothing to do: the pause the master
        // published, the end of a round this member does not take part in, or the pause the relay gave to an
        // update waiting for room. The thread wakes at least every poll_seconds to look at the clock.
        long long next_step_at = 0;
        /*
            A subscription that starts, or a member just accepted, reads its boxes every minute for an hour (0.10.0):
            its acceptance, the state and the first round reach it within a minute, where the poll of a member
            without the pace of its session waits ten minutes. The hour counts from the first step of the
            subscription, which a restart of the service does not move, and a member accepted before the restart is
            no member just accepted.
        */
        long long eager_until = clock_() + 3600;
        bool was_accepted = false;
        bool eager_known = false;
        const auto end_here = [this](const std::string& reason, const std::string& error) {
            std::lock_guard<std::mutex> lock(m_);
            if (!error.empty())
                status_.last_error = error;
            status_.end_reason = reason;
            status_.stopped = status_.finished = true;
        };
        while (true)
        {
            std::string leaving;
            {
                std::lock_guard<std::mutex> lock(m_);
                if (stop_)
                    break;
                leaving = leave_reason_;
            }
            double wait = session_.poll_seconds;
            try
            {
                bool moved = false;
                // A subscription that never left this computer ends here when the administrator leaves it.
                if (!leaving.empty() && (!engine_ || !engine_->subscribed()))
                {
                    end_here(leaving, std::string());
                    break;
                }
                if (!engine_)
                {
                    // The engine takes the layout of the model, which the worker builds first, or the layout given,
                    // and its keys reach the store before its subscription reaches the relay.
                    std::unique_ptr<student_engine> e;
                    if (session_.layout.size() > 0)
                        e.reset(new student_engine(relay_, session_.session, session_.master_sign_der,
                            session_.master_agree_der, model_, session_.layout, session_.settings, session_.privacy,
                            session_.seed));
                    else
                    {
                        model_.ensure();
                        e.reset(new student_engine(relay_, session_.session, session_.master_sign_der,
                            session_.master_agree_der, model_, session_.settings, session_.privacy, session_.seed));
                    }
                    e->set_data_limit(session_.data_limit);
                    e->set_expects_data(session_.master_data);
                    e->set_data_receiver(session_.data_receiver);
                    e->set_expected_tokenizer(session_.tokenizer_digest);
                    e->set_tokenizer_receiver(session_.tokenizer_receiver);
                    e->set_prior_spending(session_.prior_spending);
                    if (session_.store)
                    {
                        e->set_checkpoint_store(session_.store);
                        e->checkpoint(*session_.store);
                    }
                    std::lock_guard<std::mutex> lock(m_);
                    engine_ = std::move(e);
                }
                if (!eager_known)
                {
                    const long long first = engine_->subscribed_at();
                    eager_until = (first > 0 ? first : clock_()) + 3600;
                    was_accepted = engine_->accepted();
                    eager_known = true;
                }
                if (!engine_->subscribed())
                {
                    try
                    {
                        engine_->subscribe(session_.offer);
                        // The private half of the identity of the computer stays no longer than the request it
                        // signs; a runner started again takes it from the record of the host.
                        volatile char* p = session_.offer.identity_pem.empty() ? nullptr :
                            &session_.offer.identity_pem[0];
                        for (size_t i = 0; i < session_.offer.identity_pem.size(); ++i)
                            p[i] = 0;
                        session_.offer.identity_pem.clear();
                    }
                    catch (const unavailable& e)
                    {
                        if (e.transient() || e.full())
                            throw;
                        // The relay refuses the membership for good (a key removed, a closed session, the
                        // keys of the installation spent): the subscription cannot run.
                        end_here(e.closed() ? "session_closed" : "join_refused", e.what());
                        break;
                    }
                    moved = true;
                }
                if (!leaving.empty())
                {
                    // The administrator asked to leave: the engine stops and sends its unsubscription, which its
                    // checkpoint holds before it leaves; the request is forgotten once the engine took it.
                    if (!engine_->stopped())
                    {
                        engine_->unsubscribe(leaving);
                        moved = true;
                        next_step_at = 0;
                    }
                    std::lock_guard<std::mutex> lock(m_);
                    if (leave_reason_ == leaving)
                        leave_reason_.clear();
                }
                {
                    // A change of the generation, or of the configuration of the students, steps the engine now, so
                    // that its report leaves.
                    std::lock_guard<std::mutex> lock(m_);
                    if (teacher_changed_ || managed_changed_)
                        next_step_at = 0;
                }
                if (next_step_at == 0 || clock_() >= next_step_at)
                {
                    {
                        std::lock_guard<std::mutex> lock(m_);
                        engine_->set_storage(storage_);
                        // A state out of its list leaves the report as it was: the step goes on all the same.
                        const bool changed = teacher_changed_ && !teacher_state_.empty();
                        teacher_changed_ = false;
                        if (changed)
                        {
                            try
                            {
                                engine_->set_teacher_state(teacher_state_, teacher_reason_, teacher_dialogues_);
                            }
                            catch (const std::invalid_argument&)
                            {
                            }
                        }
                        // Checked when it was set: the engine takes it as it is.
                        if (managed_changed_ && managed_state_.is_object())
                            engine_->set_managed_state(managed_state_);
                        managed_changed_ = false;
                    }
                    moved = engine_->step(clock_()) || moved;
                    pacing.succeeded();
                    next_step_at = 0;
                    if (engine_->accepted() && !was_accepted)
                        eager_until = clock_() + 3600;
                    was_accepted = engine_->accepted();
                    if (!moved)
                    {
                        // The pace the master published, ten seconds at least as the wire allows it (0.10.0).
                        const long long hint = engine_->poll_after(clock_());
                        if (hint > 0)
                            next_step_at = clock_() + static_cast<long long>(std::llround(pacing.poll(
                                std::max(10.0, std::min(6.0 * 3600, static_cast<double>(hint))))));
                    }
                }
                wait = pacing.poll(clock_() < eager_until ? std::min(60.0, session_.poll_seconds) :
                    session_.poll_seconds);
                if (next_step_at > 0)
                    wait = std::min(wait, std::max(0.0, static_cast<double>(next_step_at - clock_())));
                std::lock_guard<std::mutex> lock(m_);
                read_engine();
                status_.last_error.clear();
                if (status_.stopped && status_.queued == 0)
                {
                    status_.finished = true;
                    break;
                }
                // A state worse than the report of this step told, which the service gave during the step, leaves at
                // once: set_storage() compared it with the state told before (0.10.0). The next step reports it, which
                // a member that stopped never does.
                if (moved || (status_.accepted && !status_.stopped &&
                        storage_rank(storage_) > storage_rank(storage_told_)))
                {
                    // The step that follows at once serves a wake given meanwhile.
                    wait = 0;
                    next_step_at = 0;
                    woken_ = false;
                }
            }
            catch (const unavailable& e)
            {
                // The relay closed the session (its master closed it, or the operator withdrew it): the subscription
                // ends, which no later attempt would change (0.10.0).
                if (e.closed())
                {
                    end_here("session_closed", e.what());
                    break;
                }
                const bool refused = !e.transient() && !e.full() && dynamic_cast<const worker_failure*>(&e) != nullptr;
                if (refused && (!engine_ || !engine_->subscribed()))
                {
                    // The worker refuses the session for good (an architecture it does not hold, a tokenizer
                    // this version does not carry) before anything left: the subscription cannot run.
                    end_here("worker_refused", e.what());
                    break;
                }
                std::lock_guard<std::mutex> lock(m_);
                // What the step read before it failed counts: the teacher of a distillation whose students write
                // their dialogues comes before the first round, which waits for those dialogues.
                if (engine_)
                    read_engine();
                status_.last_error = e.what();
                wait = pacing.after_failure(static_cast<double>(e.retry_after()));
            }
            catch (const std::exception& e)
            {
                std::lock_guard<std::mutex> lock(m_);
                if (engine_)
                    read_engine();
                status_.last_error = e.what();
                wait = pacing.after_failure(0);
            }
            // A wake from the service brings the next step forward.
            if (wait > 0 && wait_for(wait))
                next_step_at = 0;
        }
        {
            std::lock_guard<std::mutex> lock(m_);
            status_.running = false;
        }
        cv_.notify_all();
    }

// ----------------------------------------------------------------------------------------

    master_runner::master_runner(std::unique_ptr<master_engine> engine, checkpoint_store& store,
        const master_session& session, std::function<long long()> clock)
        : engine_(std::move(engine)), store_(store), session_(session), clock_(std::move(clock))
    {
        engine_->set_checkpoint_store(&store_);
        state_ = engine_->state();
        tokenizer_ = engine_->tokenizer();
        // A session restored says where it stands before its first step: its members, its requests, its pause and
        // its end, which the host reads at once.
        read_engine();
        // The decisions a stop of the service left waiting.
        std::string text;
        if (!session_.orders_path.empty() && file_exists(session_.orders_path) &&
            read_file(session_.orders_path, text, 1 << 22))
        {
            const json queue = json::parse_or_null(text);
            for (const json& o : queue.elements())
            {
                order d;
                d.type = o["type"].as_string();
                d.key = o["key"].as_string();
                d.reason = o["reason"].as_string();
                static const std::set<std::string> known = {"accept", "decline", "exclude", "move", "bar", "unbar",
                    "pause", "resume", "dissolve", "teacher", "managed"};
                if (known.count(d.type))
                    orders_.push_back(d);
            }
        }
        status_.orders = orders_.size();
    }

    master_runner::~master_runner()
    {
        stop();
    }

    void master_runner::start()
    {
        std::lock_guard<std::mutex> lock(m_);
        if (thread_.joinable())
            return;
        stop_ = false;
        stopping_.reset();
        status_.running = true;
        thread_ = std::thread([this] { run(); });
    }

    void master_runner::request_stop()
    {
        {
            std::lock_guard<std::mutex> lock(m_);
            stop_ = true;
        }
        stopping_.stop();
        cv_.notify_all();
    }

    void master_runner::stop()
    {
        request_stop();
        if (thread_.joinable())
            thread_.join();
    }

    void master_runner::wake()
    {
        {
            std::lock_guard<std::mutex> lock(m_);
            woken_ = true;
        }
        cv_.notify_all();
    }

    void master_runner::save_orders()
    {
        status_.orders = orders_.size();
        if (session_.orders_path.empty())
            return;
        if (orders_.empty())
        {
            if (file_exists(session_.orders_path) && !remove_file(session_.orders_path))
                throw std::runtime_error("the decisions of the administrator cannot be written");
            return;
        }
        json queue = json::array();
        for (const order& o : orders_)
        {
            json item = json::object();
            item["type"] = o.type;
            item["key"] = o.key;
            item["reason"] = o.reason;
            queue.push_back(item);
        }
        if (!write_file_atomic(session_.orders_path, queue.dump()))
            throw std::runtime_error("the decisions of the administrator cannot be written");
    }

    void master_runner::add(const order& o)
    {
        {
            std::lock_guard<std::mutex> lock(m_);
            orders_.push_back(o);
            try
            {
                save_orders();
            }
            catch (...)
            {
                orders_.pop_back();
                status_.orders = orders_.size();
                throw;
            }
        }
        wake();
    }

    void master_runner::apply(const order& o)
    {
        if (o.type == "accept")
            engine_->accept(o.key);
        else if (o.type == "decline")
            engine_->decline(o.key);
        else if (o.type == "exclude")
            engine_->exclude(o.key, o.reason.empty() ? std::string("excluded") : o.reason);
        else if (o.type == "move")
        {
            // A move that names no other session of the pool goes, rather than hold the decisions after it.
            try { engine_->move(o.key, o.reason); }
            catch (const std::invalid_argument&) {}
        }
        else if (o.type == "bar")
            engine_->bar(o.key);
        else if (o.type == "unbar")
            engine_->unbar(o.key);
        else if (o.type == "pause")
            engine_->pause();
        else if (o.type == "resume")
            engine_->resume();
        else if (o.type == "dissolve")
            engine_->dissolve(o.reason.empty() ? std::string("master_stopped") : o.reason);
        else if (o.type == "teacher")
        {
            // An assignment the session no longer takes (its member gone, another rule) goes, rather than hold the
            // decisions after it.
            try { engine_->assign_teacher(o.key, std::atoll(o.reason.c_str())); }
            catch (const std::invalid_argument&) {}
        }
        else if (o.type == "managed")
        {
            // A configuration out of its schema, which the host never gives, goes, rather than hold the decisions
            // after it.
            try { engine_->set_managed(json::parse_or_null(o.reason)); }
            catch (const std::exception&) {}
        }
    }

    void master_runner::accept(const std::string& key_id)
    {
        add(order{"accept", key_id, std::string()});
    }

    void master_runner::decline(const std::string& key_id)
    {
        add(order{"decline", key_id, std::string()});
    }

    void master_runner::exclude(const std::string& key_id, const std::string& reason)
    {
        add(order{"exclude", key_id, reason});
    }

    void master_runner::move(const std::string& key_id, const std::string& session)
    {
        add(order{"move", key_id, session});
    }

    void master_runner::bar(const std::string& identity)
    {
        add(order{"bar", identity, std::string()});
    }

    void master_runner::unbar(const std::string& identity)
    {
        add(order{"unbar", identity, std::string()});
    }

    void master_runner::pause()
    {
        add(order{"pause", std::string(), std::string()});
    }

    void master_runner::resume()
    {
        add(order{"resume", std::string(), std::string()});
    }

    void master_runner::dissolve(const std::string& reason)
    {
        add(order{"dissolve", std::string(), reason});
    }

    void master_runner::assign_teacher(const std::string& key_id, long long rank)
    {
        add(order{"teacher", key_id, std::to_string(rank)});
    }

    void master_runner::set_managed(const json& managed)
    {
        add(order{"managed", std::string(), managed.dump()});
    }

    void master_runner::read_engine()
    {
        const auto& history = engine_->history();
        status_.ended = engine_->finished() || !engine_->end_reason().empty();
        status_.end_reason = engine_->end_reason();
        status_.rounds = static_cast<long long>(history.size());
        status_.members = engine_->members();
        status_.min_students = engine_->min_students();
        status_.pool = engine_->pool();
        status_.departures = engine_->departures();
        status_.contribution_bars = engine_->contribution_bars();
        status_.pending = engine_->pending();
        status_.paused = engine_->paused();
        status_.last_rounds.assign(history.size() > 20 ? history.end() - 20 : history.begin(), history.end());
        status_.digest = engine_->digest();
        status_.queued = engine_->queued();
        status_.teachers = engine_->teachers();
        status_.teacher_rule = engine_->teacher_rule();
    }

    bool master_runner::pause_asked() const
    {
        std::lock_guard<std::mutex> lock(m_);
        for (auto it = orders_.rbegin(); it != orders_.rend(); ++it)
            if (it->type == "pause" || it->type == "resume")
                return it->type == "pause";
        return status_.paused;
    }

    master_runner::status master_runner::snapshot() const
    {
        std::lock_guard<std::mutex> lock(m_);
        status s = status_;
        // The last error may carry the words of a relay or of another computer: it reads as one line (0.19.0).
        s.last_error = log_text(s.last_error);
        return s;
    }

    std::vector<float> master_runner::state() const
    {
        std::lock_guard<std::mutex> lock(m_);
        return state_;
    }

    std::string master_runner::tokenizer() const
    {
        std::lock_guard<std::mutex> lock(m_);
        return tokenizer_;
    }

    bool master_runner::wait_for(double seconds)
    {
        std::unique_lock<std::mutex> lock(m_);
        cv_.wait_for(lock, std::chrono::duration<double>(seconds), [this] { return stop_ || woken_; });
        const bool woken = woken_;
        woken_ = false;
        return woken;
    }

    void master_runner::run()
    {
        // The requests of this thread to the relay end once the runner is told to stop (0.10.0).
        set_thread_scope(&stopping_);
        std::random_device device;
        retry_pacing pacing(session_.retry_seconds, session_.retry_ceiling_seconds,
            (static_cast<uint64_t>(device()) << 32) ^ device() ^ session_.seed);
        while (true)
        {
            std::vector<order> orders;
            {
                std::lock_guard<std::mutex> lock(m_);
                if (stop_)
                    break;
                orders = orders_;
            }
            double wait = session_.poll_seconds;
            try
            {
                // The decisions of the administrator first, held by a checkpoint before they leave the queue:
                // what they decide leaves with the step that follows. A decision that fails stays in the queue
                // with those after it, for the next step.
                if (!orders.empty())
                {
                    // The sendings of the batch leave with the step below, after the checkpoint that holds it (0.10.0).
                    struct deferral
                    {
                        master_engine& e;
                        explicit deferral(master_engine& engine) : e(engine) { e.defer_sendings(true); }
                        ~deferral() { e.defer_sendings(false); }
                    };
                    {
                        const deferral held(*engine_);
                        for (const order& o : orders)
                            apply(o);
                    }
                    engine_->checkpoint(store_);
                    std::lock_guard<std::mutex> lock(m_);
                    orders_.erase(orders_.begin(), orders_.begin() + static_cast<std::ptrdiff_t>(orders.size()));
                    // The pause the orders left, which pause_asked() reads before the step that follows.
                    status_.paused = engine_->paused();
                    save_orders();
                }
                const bool moved = engine_->step(clock_()) || !orders.empty();
                pacing.succeeded();
                // Fifteen seconds while the phase in progress waits for updates or evaluations (0.10.0).
                const double pace = engine_->awaiting() ? std::min(15.0, session_.poll_seconds) :
                    session_.poll_seconds;
                wait = moved ? 0 : pacing.poll(pace);
                std::lock_guard<std::mutex> lock(m_);
                read_engine();
                status_.last_error.clear();
                // The step that follows at once serves a wake given meanwhile, the orders it brought read first.
                if (moved)
                {
                    state_ = engine_->state();
                    woken_ = false;
                }
                if (status_.ended && status_.queued == 0)
                {
                    status_.finished = true;
                    state_ = engine_->state();
                    break;
                }
            }
            catch (const unavailable& e)
            {
                /*
                    The relay closed the session (the operator withdrew it): the engine ends here, nothing more leaving
                    for it, its checkpoint kept so that a later start takes it up ended, and the host closes it on its
                    side (0.10.0).
                */
                if (e.closed())
                {
                    try
                    {
                        engine_->end_closed("session_closed");
                        engine_->checkpoint(store_);
                    }
                    catch (const std::exception&)
                    {
                    }
                    std::lock_guard<std::mutex> lock(m_);
                    read_engine();
                    status_.last_error = e.what();
                    status_.ended = status_.finished = true;
                    status_.end_reason = "session_closed";
                    state_ = engine_->state();
                    break;
                }
                std::lock_guard<std::mutex> lock(m_);
                status_.last_error = e.what();
                wait = pacing.after_failure(static_cast<double>(e.retry_after()));
            }
            catch (const std::exception& e)
            {
                // A store that fails keeps the sendings back: the step comes again after the backoff.
                std::lock_guard<std::mutex> lock(m_);
                status_.last_error = e.what();
                wait = pacing.after_failure(0);
            }
            if (wait > 0)
                wait_for(wait);
        }
        std::lock_guard<std::mutex> lock(m_);
        status_.running = false;
    }
}
}
