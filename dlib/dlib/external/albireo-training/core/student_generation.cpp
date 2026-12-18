// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "student_generation.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>
#include "../../albireo/host/certificates.h"
#include "wire.h"

namespace albireo
{
namespace training
{
    namespace
    {
        // A refusal that lasts until the teacher changes, an hour at most.
        bool lasting(const std::string& reason)
        {
            return reason == "license" || reason == "teacher" || reason == "space" || reason == "policy";
        }

        std::string lowered(std::string s)
        {
            for (char& c : s)
                if (c >= 'A' && c <= 'Z')
                    c = static_cast<char>(c - 'A' + 'a');
            return s;
        }

        // A text for the log of the computer, with the names of the teacher replaced, the longest first, case ignored.
        std::string unnamed(const std::string& text, const std::vector<std::string>& names)
        {
            const std::string low = lowered(text);
            std::string out;
            for (size_t i = 0; i < text.size();)
            {
                size_t best = 0;
                for (const std::string& name : names)
                    if (name.size() >= 3 && name.size() > best && low.compare(i, name.size(), lowered(name)) == 0)
                        best = name.size();
                if (best > 0)
                {
                    out += "the teacher";
                    i += best;
                }
                else
                    out += text[i++];
            }
            return out;
        }

        const long long first_backoff = 600;
        const long long last_backoff = 6 * 3600;
        // A pause of the protection this long gives the teacher back to Albireo.
        const long long hold_seconds = 120;
    }

    student_generation::student_generation(const teacher_services& services, std::shared_ptr<student_corpus> corpus,
        const std::string& session, const distillation_settings& settings, std::function<local_policy()> policy,
        std::function<void(const std::string&)> event, std::function<long long()> clock,
        std::function<long long()> room, passage_reader passages)
        : services_(services), corpus_(std::move(corpus)), session_(session), settings_(settings),
          policy_(std::move(policy)), event_(std::move(event)), clock_(std::move(clock)), room_(std::move(room)),
          passages_(std::move(passages))
    {
        if (!corpus_ || !corpus_->dialogues())
            throw std::invalid_argument("student_generation: a corpus of a session whose students write their "
                "dialogues is expected");
        if (!services_.prepare || !services_.ask || !services_.release)
            throw std::invalid_argument("student_generation: the teachers of this computer are not available");
        state_.target = settings_.dialogues;
    }

    student_generation::~student_generation()
    {
        stop();
    }

    void student_generation::start()
    {
        std::lock_guard<std::mutex> lock(m_);
        if (thread_.joinable())
            return;
        stop_ = false;
        thread_ = std::thread([this] {
            for (;;)
            {
                try
                {
                    run();
                    return;
                }
                catch (...)
                {
                    /*
                        An error the generation could not handle: the teacher goes back, the log tells it, and the
                        generation starts again ten minutes later, as after a failure, or once a new teacher comes, as
                        a refusal waits for one (pause()); a second passes first in any case, so that an error that
                        comes back at once never keeps the thread busy.
                    */
                    try
                    {
                        if (held_)
                            services_.release();
                    }
                    catch (...)
                    {
                    }
                    held_ = false;
                    try
                    {
                        event_("student: the writing of the dialogues stopped on an error; it starts again in ten "
                            "minutes, or with a new teacher of the session");
                    }
                    catch (...)
                    {
                    }
                    std::unique_lock<std::mutex> lock(m_);
                    state_.state = "unavailable";
                    state_.reason = "failed";
                    if (cv_.wait_for(lock, std::chrono::seconds(1), [this] { return stop_; }))
                        return;
                    // The teacher the state tells of, which this thread alone writes: the one the error came with, or
                    // the former one when the error came before the pass took the teacher given, a new one then.
                    cv_.wait_for(lock, std::chrono::seconds(first_backoff - 1),
                        [this] { return stop_ || teacher_ != state_.teacher; });
                    if (stop_)
                        return;
                }
            }
        });
    }

    void student_generation::stop()
    {
        {
            std::lock_guard<std::mutex> lock(m_);
            stop_ = true;
        }
        cv_.notify_all();
        if (thread_.joinable())
            thread_.join();
    }

    void student_generation::set_teacher(const std::string& model)
    {
        {
            std::lock_guard<std::mutex> lock(m_);
            if (teacher_ == model)
                return;
            teacher_ = model;
            // The window names no former teacher beside the new one while the question under way ends.
            state_.name.clear();
            state_.publisher.clear();
            state_.license.clear();
        }
        cv_.notify_all();
    }

    void student_generation::documents_changed()
    {
        {
            std::lock_guard<std::mutex> lock(m_);
            ++documents_revision_;
        }
        cv_.notify_all();
    }

    long long student_generation::target_locked() const
    {
        if (!settings_.documents || documents_base_ <= 0 || documents_used_ <= documents_base_)
            return settings_.dialogues;
        const double grown = static_cast<double>(settings_.dialogues) * documents_used_ / documents_base_;
        return static_cast<long long>(std::min(8.0 * settings_.dialogues, std::floor(grown)));
    }

    void student_generation::set_documents(long long base, long long used)
    {
        bool grew = false;
        {
            std::lock_guard<std::mutex> lock(m_);
            const long long before = target_locked();
            documents_base_ = base;
            documents_used_ = used;
            const long long after = target_locked();
            state_.target = after;
            // A count that grows has a teacher whose writing ended write on the new documents.
            grew = after > before;
            if (grew)
                ++documents_revision_;
        }
        if (grew)
            cv_.notify_all();
    }

    student_generation::state student_generation::snapshot() const
    {
        std::lock_guard<std::mutex> lock(m_);
        return state_;
    }

    void student_generation::set_state(const std::string& state, const std::string& reason)
    {
        std::lock_guard<std::mutex> lock(m_);
        state_.state = state;
        state_.reason = reason;
    }

    void student_generation::refresh(bool ended)
    {
        // The worker receives the dialogues again at the first batch, when they grew by a quarter, and at the end
        // of a teacher: never at every batch, each feed giving it all of them.
        const long long held = corpus_->dialogues()->generated();
        {
            std::lock_guard<std::mutex> lock(m_);
            state_.dialogues = held;
        }
        if (held > 0 && (fed_ == 0 || held >= fed_ + fed_ / 4 || (ended && held != fed_)))
        {
            fed_ = held;
            corpus_->dialogues_changed();
        }
    }

    bool student_generation::pause(long long seconds, const std::string& model)
    {
        unsigned long revision = 0;
        {
            std::lock_guard<std::mutex> lock(m_);
            revision = documents_revision_;
        }
        return pause(seconds, model, revision);
    }

    bool student_generation::pause(long long seconds, const std::string& model, unsigned long revision)
    {
        const long long until = seconds < 0 ? -1 : clock_() + seconds;
        for (;;)
        {
            {
                std::unique_lock<std::mutex> lock(m_);
                if (stop_)
                    return false;
                if (teacher_ != model || documents_revision_ != revision)
                    return true;
                cv_.wait_for(lock, std::chrono::seconds(1));
                if (stop_)
                    return false;
                if (teacher_ != model || documents_revision_ != revision)
                    return true;
            }
            if (until >= 0 && clock_() >= until)
                return true;
        }
    }

    bool student_generation::wait_allowed(const std::string& model, bool& held)
    {
        if (!services_.allowed)
            return true;
        const long long since = clock_();
        while (!services_.allowed())
        {
            // The people of the computer get their own model back when the pause lasts.
            if (held && clock_() - since >= hold_seconds)
            {
                held = false;
                try
                {
                    services_.release();
                }
                catch (const std::exception& e)
                {
                    event_(unnamed(std::string("student: the general model of Albireo waits to be given back (") +
                        e.what() + ")", {model}));
                }
            }
            std::unique_lock<std::mutex> lock(m_);
            if (stop_ || teacher_ != model)
                return false;
            cv_.wait_for(lock, std::chrono::seconds(1));
            if (stop_ || teacher_ != model)
                return false;
        }
        return true;
    }

    void student_generation::run()
    {
        dialogue_store& store = *corpus_->dialogues();
        std::string last_model;
        for (;;)
        {
            std::string model;
            // The documents as this pass finds them: dialogues the corpus drops while it writes are written again
            // once it ends, rather than waited for.
            unsigned long pass_revision = 0;
            {
                std::unique_lock<std::mutex> lock(m_);
                cv_.wait(lock, [this] { return stop_ || !teacher_.empty(); });
                if (stop_)
                    return;
                model = teacher_;
                pass_revision = documents_revision_;
                // A new teacher: what the former one was no longer describes this computer, and the state tells of
                // the new one from here on.
                if (model != last_model)
                {
                    state_.teacher = model;
                    state_.name.clear();
                    state_.publisher.clear();
                    state_.license.clear();
                    state_.state = "generating";
                    state_.reason.clear();
                    backoff_ = first_backoff;
                    last_model = model;
                }
            }
            const auto moved = [this, &model] {
                std::lock_guard<std::mutex> lock(m_);
                return stop_ || teacher_ != model;
            };
            const auto stopping = [this] {
                std::lock_guard<std::mutex> lock(m_);
                return stop_;
            };
            const auto release = [this, &model] {
                held_ = false;
                try
                {
                    services_.release();
                }
                catch (const std::exception& e)
                {
                    event_(unnamed(std::string("student: the general model of Albireo waits to be given back (") +
                        e.what() + ")", {model}));
                }
            };
            // A refusal that lasts waits on the teacher, an hour at most; a failure waits twice longer each time, six
            // hours at most. False when the object stops.
            const auto refused = [&](const std::string& reason, const std::vector<std::string>& names,
                                     const std::string& told) {
                set_state("unavailable", reason);
                event_(unnamed(told, names));
                const bool lasts = lasting(reason);
                const long long wait = lasts ? 3600 : backoff_;
                if (!lasts)
                    backoff_ = std::min(last_backoff, 2 * backoff_);
                return pause(wait, model);
            };
            // The protection pauses the computer.
            const auto paused = [this] { return services_.allowed && !services_.allowed(); };
            std::vector<std::string> names = {model};
            try
            {
                const std::string tag = corpus_->teacher_tag(model);
                const long long done = store.generated(tag);
                // The count of the session, grown with the documents added since the first inventory (0.10.0).
                long long target = settings_.dialogues;
                {
                    std::lock_guard<std::mutex> lock(m_);
                    target = target_locked();
                }
                refresh(false);
                /*
                    A count grown with the documents takes what the workspace holds of it beyond the count of the
                    session (0.10.0): the dialogues that fit are written, the others wait for room, which the pass
                    looks at again an hour later. Beyond the count of the session, the teacher is prepared for a batch
                    at least, or for all that remains, never for the few dialogues a little room lets in.
                */
                bool cut = false;
                if (room_ && target > settings_.dialogues && done < target)
                {
                    const long long fits = std::max<long long>(0, room_()) / std::max<long long>(1,
                        dialogue_bytes(settings_));
                    const long long within = std::max(std::min<long long>(settings_.dialogues, target),
                        std::min(target, done + fits));
                    const long long batch = std::max<long long>(25, settings_.dialogues / 64);
                    cut = within < target;
                    if (cut && done >= settings_.dialogues && within - done < std::min(batch, target - done))
                        target = done;
                    else
                        target = within;
                }
                if (done < target)
                {
                    // The dialogues of this teacher fit in the workspace beside what the engine needs.
                    const long long need = (target - done) * dialogue_bytes(settings_);
                    if (room_ && room_() < need)
                    {
                        if (!refused("space", names, "student: the workspace leaves no room for the dialogues of the "
                                "teacher of the session"))
                            return;
                        continue;
                    }
                    /*
                        The texts of the documents of the computer the examples are written on (D30): the teacher is
                        prepared once the corpus knows them, which is asked a minute at a time, and they are read once
                        it is ready, wiped on every way out.
                    */
                    std::vector<std::string> documents, sources;
                    struct wiped
                    {
                        std::vector<std::string>& texts;
                        ~wiped()
                        {
                            for (std::string& t : texts)
                                wipe_secret(t);
                        }
                    } wipe{documents};
                    const bool on_documents = settings_.documents && passages_;
                    if (on_documents)
                    {
                        bool known = passages_(nullptr, nullptr);
                        while (!known)
                        {
                            if (!pause(60, model))
                                return;
                            if (moved())
                                break;
                            known = passages_(nullptr, nullptr);
                        }
                        if (!known)
                            continue;
                    }
                    // Nothing is prepared or asked while the protection does not let the computer compute.
                    if (!wait_allowed(model, held_))
                    {
                        if (stopping())
                            return;
                        continue;
                    }
                    const local_policy policy = policy_();
                    teacher_services::preparation p;
                    if (!policy.teacher_generation)
                        p.reason = "policy";
                    else
                    {
                        held_ = true;
                        try
                        {
                            p = services_.prepare(model, policy, moved);
                        }
                        catch (const std::exception& e)
                        {
                            p.reason = "failed";
                            p.detail = e.what();
                        }
                    }
                    {
                        std::lock_guard<std::mutex> lock(m_);
                        if (teacher_ == model)
                        {
                            state_.name = p.name;
                            state_.publisher = p.publisher;
                            state_.license = p.license;
                        }
                    }
                    names = {model, p.name, p.publisher};
                    if (moved())
                    {
                        if (held_)
                            release();
                        continue;
                    }
                    if (!p.reason.empty())
                    {
                        if (held_)
                            release();
                        if (!refused(p.reason, names, "student: the teacher of the session cannot write on this "
                                "computer (" + p.reason + (p.detail.empty() ? std::string() : ": " + p.detail) + ")"))
                            return;
                        continue;
                    }
                    // The texts, read now, those an inventory under way kept so far included (0.11.0): a corpus
                    // that gives none yet gives the teacher back for a minute.
                    if (on_documents && !passages_(&documents, &sources))
                    {
                        if (held_)
                            release();
                        if (!pause(60, model))
                            return;
                        continue;
                    }
                    /*
                        The dialogues written beforehand of the languages of the session, once, and those of the
                        teacher; a foundation learns texts, without them (D18). The plan never writes again what the
                        store holds.
                    */
                    if (!settings_.texts)
                        for (const std::string& language : settings_.languages)
                            store.ensure_canonical(language);
                    // The source of the seed of the plan, made within the pass, which handles its errors.
                    std::random_device device;
                    distillation_plan plan(settings_, documents, forbidden_names(names),
                        (static_cast<unsigned long>(device()) << 1) ^ static_cast<unsigned long>(device()),
                        corpus_->known_examples());
                    if (!documents.empty())
                    {
                        // What the documents gave as passages and what they left out, by reason (0.9.0).
                        std::string aside;
                        for (const auto& kv : plan.set_aside())
                            aside += ", " + kv.first + " " + std::to_string(kv.second);
                        event_("student: " + std::to_string(plan.passages()) + " passages from " +
                            std::to_string(documents.size()) + " documents for the teacher" + (aside.empty() ?
                            std::string() : "; set aside" + aside.substr(1)));
                    }
                    for (std::string& t : documents)
                        wipe_secret(t);
                    documents.clear();
                    set_state("generating", "");
                    distillation_counts counts;
                    std::vector<std::string> batch;
                    wiped wipe_batch{batch};
                    // The key of the document each dialogue of the batch stands on, empty for none, its task and its
                    // language (D18), and whether one of them left; the pairs of preference likewise.
                    std::vector<std::string> batch_sources, pairs, pair_sources;
                    std::vector<example_mark> batch_marks, pair_marks;
                    wiped wipe_pairs{pairs};
                    bool stale = false;
                    const auto flush = [&] {
                        if (batch.empty() && pairs.empty())
                            return;
                        long long bytes = 0;
                        for (const std::string& d : batch)
                            bytes += static_cast<long long>(d.size());
                        for (const std::string& d : pairs)
                            bytes += static_cast<long long>(d.size());
                        if (room_ && room_() < bytes)
                            throw workspace_error("the workspace leaves no room for more dialogues beside the "
                                "checkpoints of the session");
                        if (!batch.empty())
                            stale = stale || !corpus_->add_dialogues(batch, tag, batch_sources, batch_marks);
                        if (!pairs.empty() && corpus_->preferences())
                            stale = stale || !corpus_->add_preferences(pairs, tag, pair_sources, pair_marks);
                        batch_sources.clear();
                        batch_marks.clear();
                        pair_sources.clear();
                        pair_marks.clear();
                        // The dialogues, which may hold passages of the documents of this computer, sealed in the
                        // store: their copies here are wiped, as they are on any way out (wipe_batch).
                        for (std::string& d : batch)
                            wipe_secret(d);
                        batch.clear();
                        for (std::string& d : pairs)
                            wipe_secret(d);
                        pairs.clear();
                        refresh(false);
                    };
                    /*
                        A teacher given back during a pause of the protection is prepared again before the next
                        question, and a question that a pause cut short is put again once the pause ends.
                    */
                    std::string again;
                    const std::function<bool()> halted = [&] { return moved() || paused(); };
                    const teacher_function ask = [&](const std::string& instructions, const std::string& question,
                                                     long long max_tokens, double temperature, unsigned long seed) {
                        for (;;)
                        {
                            teacher_answer a;
                            // A teacher the scoring of an answer could not prepare again is asked nothing more.
                            if (!again.empty())
                            {
                                a.error = "the teacher cannot write again (" + again + ")";
                                return a;
                            }
                            if (!wait_allowed(model, held_))
                            {
                                a.error = "stopped";
                                return a;
                            }
                            if (!held_)
                            {
                                const local_policy now = policy_();
                                teacher_services::preparation q;
                                if (!now.teacher_generation)
                                    q.reason = "policy";
                                else
                                {
                                    held_ = true;
                                    q = services_.prepare(model, now, moved);
                                }
                                if (!q.reason.empty())
                                {
                                    again = q.reason;
                                    a.error = "the teacher cannot write again (" + q.reason + ")";
                                    return a;
                                }
                            }
                            a = services_.ask(model, instructions, question, max_tokens, temperature, seed, halted);
                            if (!a.ok && paused() && !moved())
                                continue;
                            return a;
                        }
                    };
                    /*
                        The probabilities the teacher gives each answer it keeps, for a session that asks for them
                        (0.17.0): asked as the answers, the teacher prepared again after a pause.
                    */
                    teacher_scoring score;
                    if (settings_.probabilities && services_.score)
                        score = [&](const std::string& instructions, const std::vector<dialogue_turn>& turns,
                                    const std::string& answer) {
                            for (;;)
                            {
                                teacher_scores out;
                                if (!wait_allowed(model, held_))
                                {
                                    out.error = "stopped";
                                    return out;
                                }
                                if (!held_)
                                {
                                    const local_policy now = policy_();
                                    teacher_services::preparation q;
                                    if (!now.teacher_generation)
                                        q.reason = "policy";
                                    else
                                    {
                                        held_ = true;
                                        q = services_.prepare(model, now, moved);
                                    }
                                    if (!q.reason.empty())
                                    {
                                        again = q.reason;
                                        out.error = "stopped";
                                        return out;
                                    }
                                }
                                out = services_.score(model, instructions, turns, answer, halted);
                                if (!out.ok && paused() && !moved())
                                    continue;
                                return out;
                            }
                        };
                    // Batches of 25 dialogues, or of a 64th of the dialogues of a teacher: a few dozen files at most.
                    const size_t batch_size = static_cast<size_t>(std::max<long long>(25, settings_.dialogues / 64));
                    // The source of the dialogue emitted last: the key of its document, empty for none.
                    const auto origin_key = [&] {
                        const long origin = plan.last_origin();
                        return origin >= 0 && static_cast<size_t>(origin) < sources.size() ?
                            sources[static_cast<size_t>(origin)] : std::string();
                    };
                    plan.generate(target - done, ask, [&] { return moved() || stale; },
                        [&](const std::string& d) {
                            batch.push_back(d);
                            batch_sources.push_back(origin_key());
                            batch_marks.push_back(plan.last_mark());
                            if (batch.size() >= batch_size)
                                flush();
                        }, counts,
                        [&](const std::string& pair) {
                            // The pair of the dialogue emitted last, on its document (D18).
                            pairs.push_back(pair);
                            pair_sources.push_back(origin_key());
                            pair_marks.push_back(plan.last_mark());
                        }, score);
                    flush();
                    if (held_)
                        release();
                    if (moved())
                        continue;
                    // A document the batches stood on left the corpus or changed: the teacher writes again on the
                    // documents as they are.
                    if (stale)
                    {
                        event_("student: a document the dialogues of the session stood on changed; the teacher of the "
                            "session writes on the documents as they are");
                        continue;
                    }
                    // An attempt that wrote dialogues brings the wait of the next one back to ten minutes.
                    const long long written = store.generated(tag);
                    if (written > done)
                        backoff_ = first_backoff;
                    if (!again.empty())
                    {
                        if (!refused(again, names, "student: the teacher of the session cannot write on this computer "
                                "again (" + again + ")"))
                            return;
                        continue;
                    }
                    if (written == 0 || (!counts.error.empty() && written < target))
                    {
                        if (!refused("failed", names, "student: the teacher of the session stopped answering after " +
                                std::to_string(counts.kept) + " dialogues" +
                                (counts.error.empty() ? std::string() : " (" + counts.error + ")")))
                            return;
                        continue;
                    }
                    // The probabilities of the answers of this pass, told when the session asks for them (0.17.0).
                    std::string scored;
                    if (settings_.probabilities)
                        scored = counts.unscored.count("unavailable") ? std::string(", without probabilities: the "
                            "Albireo of this computer gives none, version 1.1.8 or later does") : "; " +
                            std::to_string(counts.scored) + " answers of this pass have their probabilities";
                    event_("student: the teacher of the session wrote " + std::to_string(written) +
                        " dialogues for it" + scored);
                }
                refresh(true);
                set_state("ready", "");
                backoff_ = first_backoff;
                if (!pause(cut ? 3600 : -1, model, pass_revision))
                    return;
            }
            catch (const std::exception& e)
            {
                if (held_)
                    release();
                // The store cannot write a batch: the workspace lacks room, or a file of the store is out of its form.
                const bool room = dynamic_cast<const workspace_error*>(&e) != nullptr;
                if (!refused(room ? "space" : "failed", names, std::string("student: the dialogues of the session "
                        "wait (") + e.what() + ")"))
                    return;
            }
        }
    }
}
}
