// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "student_corpus.h"

#include <algorithm>
#include <chrono>
#include <random>

#include "../../albireo/host/certificates.h"
#include "keys.h"
#include "model.h"

namespace albireo
{
namespace training
{
    student_corpus::student_corpus(journal& j, workspace& ws, const std::string& session, const std::string& secret,
        const local_policy& local, const master_rules& rules)
        : j_(j), ws_(ws), session_(session)
    {
        if (secret.size() != 32)
            throw std::invalid_argument("student_corpus: a secret of 32 bytes is expected");
        data_key_ = hkdf_sha256(secret, session, "albireo-training corpus data", 32);
        std::string journal_key = hkdf_sha256(secret, session, "albireo-training corpus journal", 32);
        builder_.reset(new corpus_builder(j, ws, session, data_key_, journal_key,
            intersect(local, rules)));
        wipe_secret(journal_key);
        // Each change of a document under the lock of the readings (0.11.0): the corpus stays open during an inventory.
        builder_->set_commit_lock(&m_);
        // The slice a former start of the service left, and the tokens its rounds trained (0.15.0).
        std::string slice;
        if (j_.get(slice_key(), slice))
        {
            const size_t end = slice.find('\n');
            const std::string count = end == std::string::npos ? std::string() : slice.substr(0, end);
            if (!count.empty() && count.size() <= 18 && count.find_first_not_of("0123456789") == std::string::npos)
            {
                slice_trained_ = static_cast<double>(std::stoll(count));
                slice_from_ = slice.substr(end + 1);
            }
        }
        if (builder_->policy().generated)
        {
            tag_key_ = hkdf_sha256(data_key_, session, "albireo-training teacher tags", 32);
            // The key stays with the object, which outlives none of its users: the host holds it beside the corpus.
            const std::string key = data_key_, area = session;
            dialogues_.reset(new dialogue_store(ws, j,
                [key, area](const std::string& name, const std::string& bytes) {
                    return seal_dialogue_batch(key, area, name, bytes);
                },
                [key, area](const std::string& name, const std::string& sealed) {
                    std::string bytes;
                    if (!open_dialogue_batch(key, area, name, sealed, bytes))
                        throw workspace_error("a batch of dialogues that does not open with the key of the corpus");
                    return bytes;
                },
                session, "corpus/" + session + "/dialogues"));
            // The pairs of preference (D18), in a store of their own whose seal binds the name of their folder.
            preferences_.reset(new dialogue_store(ws, j,
                [key, area](const std::string& name, const std::string& bytes) {
                    return seal_dialogue_batch(key, area, "preferences/" + name, bytes);
                },
                [key, area](const std::string& name, const std::string& sealed) {
                    std::string bytes;
                    if (!open_dialogue_batch(key, area, "preferences/" + name, sealed, bytes))
                        throw workspace_error("a batch of pairs that does not open with the key of the corpus");
                    return bytes;
                },
                session, "corpus/" + session + "/preferences", true));
            /*
                The documents the dialogues on them may stand on, as the corpus holds them now (D30). The dialogues on
                a text that an inventory stopped by the end of the service replaced, or removed, go before the worker
                receives any (compare_store()), out of the lock of the host: the inventories compare the store with
                these keys alone.
            */
            if (builder_->policy().generated_documents)
            {
                sources_ = source_keys();
                unchecked_ = true;
            }
        }
        /*
            A corpus that holds documents already, which an earlier start of the same subscription kept before its
            first inventory ended (a pass cut short or failed), gives them to the worker as that pass did (0.11.0). A
            dataset a new subscription takes back with documents is marked taken back whatever its inventories
            (training_host::assign_dataset()), and waits for its first inventory all the same (feed()).
        */
        early_ = !builder_->corpus_files().empty();
    }

    std::set<std::string> student_corpus::source_keys()
    {
        // The key of a document of the corpus: the SHA-256 of the sealed file the inventory wrote for its text, which
        // a document read again writes anew.
        std::set<std::string> keys;
        for (const std::string& path : builder_->corpus_files())
        {
            file_entry entry;
            if (j_.find_file(path, entry) && entry.complete && !entry.sha256.empty())
                keys.insert(entry.sha256);
        }
        return keys;
    }

    bool student_corpus::add_dialogues(const std::vector<std::string>& batch, const std::string& tag,
        const std::vector<std::string>& sources, const std::vector<example_mark>& marks)
    {
        std::lock_guard<std::mutex> lock(store_m_);
        for (const std::string& key : sources)
            if (!key.empty() && !sources_.count(key))
                return false;
        dialogues_->add(batch, tag, sources, marks);
        return true;
    }

    bool student_corpus::add_preferences(const std::vector<std::string>& batch, const std::string& tag,
        const std::vector<std::string>& sources, const std::vector<example_mark>& marks)
    {
        std::lock_guard<std::mutex> lock(store_m_);
        for (const std::string& key : sources)
            if (!key.empty() && !sources_.count(key))
                return false;
        preferences_->add(batch, tag, sources, marks);
        return true;
    }

    std::set<std::string> student_corpus::known_examples()
    {
        std::lock_guard<std::mutex> lock(store_m_);
        try
        {
            return dialogues_->fingerprints(builder_->policy().generated_documents ? sources_ :
                std::set<std::string>());
        }
        catch (const std::exception&)
        {
            return std::set<std::string>();
        }
    }

    bool student_corpus::take_rewrite()
    {
        return rewrite_.exchange(false);
    }

    bool student_corpus::compare_store(bool feeding)
    {
        /*
            The caller holds store_m_. A comparison that fails, or leaves a file the workspace could not remove, is
            taken again by the next feed or inventory: the inventory itself ends, so that its time is kept and no
            inventory starts again at once. One made by a feed changes no revision: the feed that follows gives the
            store as it leaves it.
        */
        if (!unchecked_)
            return false;
        bool complete = true, pairs_complete = true;
        long long dropped = 0;
        try
        {
            dropped = dialogues_->drop_stale(sources_, &complete);
        }
        catch (const std::exception&)
        {
            complete = false;
        }
        // The pairs of preference on a document gone leave with it (D18); no feed reads them.
        try
        {
            preferences_->drop_stale(sources_, &pairs_complete);
        }
        catch (const std::exception&)
        {
            pairs_complete = false;
        }
        unchecked_ = !complete || !pairs_complete;
        if (dropped > 0)
        {
            if (!feeding)
                ++revision_;
            rewrite_ = true;
        }
        return dropped > 0;
    }

    bool student_corpus::refresh_sources(bool feeding)
    {
        /*
            The keys read under the lock of the changes, so that no document is seen between its removal and its
            writing, and set under the lock of the keys taken first, so that no other refresh sets older keys after
            newer ones (0.11.0).
        */
        std::lock_guard<std::mutex> store_lock(store_m_);
        sources_stale_ = false;
        std::set<std::string> keys;
        try
        {
            std::lock_guard<std::mutex> lock(m_);
            keys = source_keys();
        }
        catch (...)
        {
            sources_stale_ = true;
            throw;
        }
        bool left = false;
        for (const std::string& key : sources_)
            left = left || keys.count(key) == 0;
        sources_ = keys;
        if (unchecked_ || left)
        {
            unchecked_ = true;
            /*
                A document that left: the worker receives the store again, through for_each_current() and the keys of
                now, even when the workspace could not remove a batch on it. The counts of the store leave such a
                batch out once its rewrite stands beside it, so that the generation writes again what the worker no
                longer receives; a batch without a rewrite counts until it can be removed.
            */
            if (!compare_store(feeding) && left)
            {
                // A feed gives the store as the keys of now leave it: no revision grows for it.
                if (!feeding)
                    ++revision_;
                if (unchecked_)
                    rewrite_ = true;
            }
        }
        return left;
    }

    void student_corpus::step(const corpus_builder::counts& c)
    {
        const bool counted = !builder_->policy().generated || mixes();
        const bool written = builder_->policy().generated_documents;
        step_held_ = c.document_bytes;
        /*
            A document that left the corpus, or that the inventory kept again under the pseudonymization of another
            provenance, leaves what the worker receives at its next call, with the dialogues written on it: the
            revision grows for the first at once, then once a minute at most while the inventory runs, and at its
            end, so that the worker is not fed again at each document; the keys of the store are read again at the
            next feed, share or end of the inventory (sources_stale_), so that a removal costs no reading of the whole
            corpus.
        */
        if (c.removed != step_removed_ || c.replaced != step_replaced_)
        {
            step_removed_ = c.removed;
            step_replaced_ = c.replaced;
            if (counted || written)
                left_ = true;
            if (written)
                sources_stale_ = true;
        }
        const auto now = std::chrono::steady_clock::now();
        if (left_ && (!left_told_ || now - left_at_ >= std::chrono::seconds(60)))
        {
            ++revision_;
            left_ = false;
            left_told_ = true;
            left_at_ = now;
        }
        // The first share of documents held, those an earlier inventory kept included: the worker may train on them.
        if (c.document_bytes >= share_step_)
            early_ = true;
        /*
            The documents an inventory added so far reach the worker before its next round (0.11.0): a first share,
            then a quarter of the corpus as it stood at the last step, at least, so that a long inventory feeds the
            worker again now and then and not at each document.
        */
        const long long needed = std::max(share_step_, step_corpus_ / 4);
        if (c.added_bytes - step_bytes_ < needed)
            return;
        step_bytes_ = c.added_bytes;
        step_corpus_ = c.corpus_bytes;
        step_added_ = c.added;
        early_ = true;
        if (counted)
            ++additions_;
        if (builder_->policy().generated_documents)
        {
            /*
                A refresh that saw documents leave, or took dialogues out of the store, grew the revision: a removal
                this inventory told before waits no more, the minute starting again; the first removal still grows
                the revision at once.
            */
            const unsigned long before = revision_;
            refresh_sources();
            if (revision_ != before && left_told_)
            {
                left_ = false;
                left_at_ = now;
            }
        }
    }

    corpus_builder::counts student_corpus::update(const corpus_builder::walker& walk, int64_t now,
        const corpus_builder::reader& read, const corpus_builder::pseudonymizer& pseudo, const std::string& writer,
        const corpus_builder::readiness& ready, const document_folders* folders,
        const corpus_builder::progress& progress)
    {
        return update([&walk](const corpus_builder::walk_mark&, const corpus_builder::visitor& visit) { walk(visit); },
            std::string(), now, read, pseudo, writer, ready, folders, progress);
    }

    corpus_builder::counts student_corpus::update(const corpus_builder::resumable_walker& walk,
        const std::string& digest, int64_t now, const corpus_builder::reader& read,
        const corpus_builder::pseudonymizer& pseudo, const std::string& writer,
        const corpus_builder::readiness& ready, const document_folders* folders,
        const corpus_builder::progress& progress)
    {
        std::lock_guard<std::mutex> pass(pass_m_);
        if (cancelled_)
            throw std::runtime_error("the subscription ended: no inventory");
        // The folders of the account whose documents this inventory reads (D20).
        if (folders)
            builder_->set_folders(*folders);
        // A session that gives the computer no document to read takes no inventory.
        if (!builder_->policy().local_documents)
            return corpus_builder::counts();
        // Once cancelled, the walk or the reading stops at once, nothing more read or pseudonymized: the purge
        // erases what the inventory decided.
        // The builder writes nothing before its walk returned: a failure of the walk leaves the corpus as it was.
        bool walked = false;
        const corpus_builder::resumable_walker cancellable_walk = [&](const corpus_builder::walk_mark& from,
            const corpus_builder::visitor& visit) {
            walk(from, [&](const file_facts& f, const std::string& why) {
                if (cancelled_)
                    throw inventory_stopped("the subscription ended");
                return visit(f, why);
            });
            walked = true;
        };
        /*
            A reading the cancel cut short (its collector ended by the service, 0.10.0) stops the inventory as well,
            its document never recorded as unreadable.
        */
        const corpus_builder::reader cancellable_read = [&](const file_facts& f) {
            if (cancelled_)
                throw inventory_stopped("the subscription ended");
            try
            {
                return read(f);
            }
            catch (const inventory_stopped&)
            {
                throw;
            }
            catch (...)
            {
                if (cancelled_)
                    throw inventory_stopped("the subscription ended");
                throw;
            }
        };
        /*
            The pseudonymizer and the readiness stop the inventory as the reader does (0.10.0): a cancel never lets
            the inventory record, one by one, the documents left to pseudonymize; nor does the builder go on to the
            next document (stopped).
        */
        const corpus_builder::pseudonymizer cancellable_pseudo = [&](std::string& text, const std::string& document,
            std::string& by) {
            if (cancelled_)
                throw inventory_stopped("the subscription ended");
            return pseudo && pseudo(text, document, by);
        };
        const corpus_builder::readiness cancellable_ready = [&] {
            if (cancelled_)
                throw inventory_stopped("the subscription ended");
            return !ready || ready();
        };
        // The inventory under way, which the steps follow as its documents come (step()).
        struct running
        {
            std::atomic<bool>& flag;
            corpus_builder& builder;
            explicit running(std::atomic<bool>& f, corpus_builder& b) : flag(f), builder(b) { flag = true; }
            ~running()
            {
                builder.set_progress(corpus_builder::progress());
                flag = false;
            }
        } under_way(passing_, *builder_);
        step_bytes_ = 0;
        step_corpus_ = -1;
        step_held_ = 0;
        step_added_ = 0;
        step_removed_ = 0;
        step_replaced_ = 0;
        left_ = false;
        left_told_ = false;
        builder_->set_progress([this, &progress, &walked](const corpus_builder::counts& now_counts) {
            // A listing taken up whose walk had ended walks nothing: its decisions follow a walk all the same.
            if (now_counts.resumed_walked)
                walked = true;
            // Its report before its removals says that alone: the corpus as the walk left it comes after them.
            if (now_counts.before_removals)
                return;
            // The corpus as the walk left it, the documents it no longer lists removed, which the first step measures
            // its quarter on.
            if (step_corpus_ < 0)
                step_corpus_ = now_counts.corpus_bytes;
            step(now_counts);
            if (progress)
                progress(now_counts);
        });
        corpus_builder::counts c;
        try
        {
            const corpus_builder::pseudonymizer used = pseudo ? cancellable_pseudo : corpus_builder::pseudonymizer();
            const std::function<bool()> cancelled = [this] { return cancelled_.load(); };
            c = digest.empty() ? builder_->update([&](const corpus_builder::visitor& visit) {
                    cancellable_walk(corpus_builder::walk_mark(), visit);
                }, now, cancellable_read, used, writer, cancellable_ready, cancelled) :
                builder_->update(cancellable_walk, digest, now, cancellable_read, used, writer, cancellable_ready,
                cancelled);
        }
        catch (const inventory_stopped&)
        {
            /*
                A first inventory cut short leaves the worker the documents it kept (0.11.0): the worker trains on
                them until a later inventory adds more, rather than wait for one that a stop of the collection may
                keep from coming. A corpus taken back still waits for its first whole inventory (feed()).
            */
            if (step_held_ > 0)
                early_ = true;
            // A stop comes after the step that told what left: what left leaves what the worker receives.
            if (left_)
                ++revision_;
            throw;
        }
        catch (...)
        {
            /*
                A failure once the walk returned may come after a document left the corpus and before a step told it,
                a removal written and the journal failing then: the worker receives the corpus again at its next call
                whatever left. A walk that failed changed nothing.
            */
            if (step_held_ > 0)
                early_ = true;
            if (walked)
                ++revision_;
            throw;
        }
        /*
            The worker of a session whose students write their dialogues receives the dialogues alone: a document
            added changes nothing it was given, unless it receives the documents as well (D18), and one that left takes
            the dialogues written on it away (D30). What a step of this inventory told the worker already counts no
            more: the documents that left since make the revision grow, those added since the additions.
        */
        if (left_)
            ++revision_;
        if ((!builder_->policy().generated || mixes()) && c.added != step_added_)
            ++additions_;
        /*
            The dialogues written on a document that left the corpus, or that the inventory read again, leave the
            store with it (D30): the worker receives the others again, and the generation writes anew what they
            held.
        */
        if (builder_->policy().generated_documents)
            refresh_sources();
        inventoried_ = true;
        return c;
    }

    bool student_corpus::passages(std::vector<std::string>* texts, size_t max_bytes,
        const std::vector<std::string>& languages, std::vector<std::string>* sources)
    {
        if (texts)
            texts->clear();
        if (sources)
            sources->clear();
        if (!builder_->policy().generated_documents)
            return true;
        // A corpus taken back from an earlier session gives no text before its first inventory (taken_back()).
        if (taken_back_ && !inventoried_)
            return false;
        /*
            The documents the corpus holds now, those an inventory under way kept so far included (0.11.0): the lock
            of the changes is held for one document at a time, never for a whole inventory.
        */
        std::vector<std::string> files;
        {
            std::lock_guard<std::mutex> lock(m_);
            if (cancelled_)
                return false;
            files = builder_->corpus_files(languages);
            if (files.empty() || !texts)
                return !files.empty() || inventoried_;
        }
        const auto drop = [texts, sources] {
            for (std::string& t : *texts)
                wipe_secret(t);
            texts->clear();
            if (sources)
                sources->clear();
        };
        // The documents in another order at each reading, so that the generations of the teachers take their
        // passages across the corpus.
        std::shuffle(files.begin(), files.end(), std::mt19937_64(std::random_device()()));
        size_t bytes = 0;
        // The documents given and their keys, which the dialogues on their passages stand on (add_dialogues()).
        std::vector<std::pair<std::string, std::string>> given;
        for (const std::string& path : files)
        {
            std::vector<std::string> read;
            file_entry entry;
            {
                std::lock_guard<std::mutex> lock(m_);
                if (cancelled_)
                {
                    drop();
                    return false;
                }
                // Each document under the lock, as feed() reads it: one an inventory removed meanwhile is left out.
                if (!j_.find_file(path, entry) || !entry.complete)
                    continue;
                const std::string id = path.substr(path.find_last_of('/') + 1);
                read = corpus_documents(data_key_, session_, id, ws_.read_file(path, 1LL << 30));
            }
            // The key of the document each text comes from (source_keys()).
            const auto from = [&] {
                if (sources)
                    sources->push_back(entry.sha256);
                if (given.empty() || given.back().first != path)
                    given.emplace_back(path, entry.sha256);
            };
            bool full = false;
            for (std::string& text : read)
            {
                if (!full && bytes + text.size() > max_bytes)
                {
                    // The room left takes the head of the text, up to the end of a line, and the reading ends there.
                    const size_t room = max_bytes - bytes;
                    const size_t cut = room > 0 ? text.rfind('\n', room - 1) : std::string::npos;
                    full = true;
                    if (cut != std::string::npos && cut > 0)
                    {
                        std::string head = text.substr(0, cut);
                        bytes += head.size();
                        texts->push_back(std::move(head));
                        from();
                    }
                }
                if (full)
                {
                    wipe_secret(text);
                    continue;
                }
                bytes += text.size();
                texts->push_back(std::move(text));
                from();
            }
            if (full)
                break;
        }
        /*
            The documents given join the keys the dialogues may stand on (0.11.0), those an inventory under way kept
            since the keys were last read included, while the corpus still holds them as they were read: the lock of
            the keys taken before that of the changes, as refresh_sources() takes them, so that no refresh reads or
            applies the keys between that check and the insertion. A document that leaves later takes the dialogues
            written on it out of the store at the next refresh.
        */
        if (!given.empty())
        {
            std::lock_guard<std::mutex> store_lock(store_m_);
            std::lock_guard<std::mutex> lock(m_);
            for (const auto& g : given)
            {
                file_entry entry;
                if (!g.second.empty() && j_.find_file(g.first, entry) && entry.complete && entry.sha256 == g.second)
                    sources_.insert(g.second);
            }
        }
        return true;
    }

    void student_corpus::mark_inventoried()
    {
        inventoried_ = true;
    }

    std::string student_corpus::teacher_tag(const std::string& model) const
    {
        return albireo::training::teacher_tag(tag_key_, model);
    }

    size_t student_corpus::documents()
    {
        if (builder_->policy().master_data)
        {
            std::lock_guard<std::mutex> lock(shared_m_);
            return master_data_ ? master_data_->size() : 0;
        }
        std::lock_guard<std::mutex> lock(m_);
        if (dialogues_ && !mixes())
            return static_cast<size_t>(dialogues_->count());
        return builder_->corpus_files().size() + (dialogues_ ? static_cast<size_t>(dialogues_->generated()) : 0);
    }

    void student_corpus::set_master_data(std::shared_ptr<const std::vector<std::string>> documents)
    {
        std::lock_guard<std::mutex> lock(shared_m_);
        master_data_ = std::move(documents);
        ++revision_;
    }

    void student_corpus::set_tokenizer(std::shared_ptr<const std::string> serialized)
    {
        std::lock_guard<std::mutex> lock(shared_m_);
        tokenizer_ = std::move(serialized);
        ++revision_;
    }

    void student_corpus::feed(worker_client& client, const std::string& architecture, const std::string& container,
        bool examples)
    {
        // The worker forgets what it held at this feed: from here on, nothing of a former feed stays told as held,
        // whatever ends this one (0.15.0).
        {
            std::lock_guard<std::mutex> lock(m_);
            given_.clear();
            passed_.clear();
            slice_next_.clear();
            appendable_ = false;
        }
        sliced_ = false;
        fed_tokens_ = 0;
        fed_chunks_ = 0;
        const struct architecture* a = container.empty() ? find_architecture(architecture) : nullptr;
        if (container.empty() && !a)
            throw worker_failure("the component does not hold the architecture " + architecture);
        // The tokens of the architecture: its bytes, or the tokenizer of the session, which comes from the master
        // with the state; those of the container of a session of adapters, which the worker reads.
        std::string kind = container.empty() ? "bytes" : "model";
        std::shared_ptr<const std::string> tokenizer;
        if (!container.empty())
            tokenizer = std::make_shared<const std::string>(container);
        else if (a->vocabulary != 256)
        {
            {
                std::lock_guard<std::mutex> lock(shared_m_);
                tokenizer = tokenizer_;
            }
            if (!tokenizer || tokenizer->empty())
                throw worker_failure("the tokenizer of the session has not come yet");
            kind = "bpe";
        }
        const std::string serialized = tokenizer ? *tokenizer : std::string();
        // The share of the data of the master, which never changes once received: a new one changes the revision,
        // which feeds the worker again.
        if (builder_->policy().master_data)
        {
            std::shared_ptr<const std::vector<std::string>> share;
            if (cancelled_)
                throw worker_failure("the subscription ended");
            {
                std::lock_guard<std::mutex> lock(shared_m_);
                share = master_data_;
            }
            if (!share || share->empty())
                throw worker_failure("the share of the data of the master has not come yet");
            send_tokenizer(client, kind, serialized, examples, token_budget_);
            // The texts of the share up to the bound of the worker, which a share never reaches in practice, and the
            // chunks the worker holds after the last one (0.18.0), a share of scored dialogues bringing some.
            bool full = false;
            long long chunks = 0;
            for (const std::string& text : *share)
            {
                if (cancelled_)
                    throw worker_failure("the subscription ended");
                send_text(client, text, &full, &chunks);
                if (full)
                    break;
            }
            fed_chunks_ = chunks;
            return;
        }
        /*
            The dialogues this computer wrote for the session, and those written beforehand: the store reads a batch
            at a time, its files written whole before the journal names them, so that a batch the generation writes
            meanwhile is given or not, never in part, and the additions that grow with it feed the worker again before
            its next round (0.11.0).
        */
        if (dialogues_ && !mixes())
        {
            if (cancelled_)
                throw worker_failure("the subscription ended");
            if (taken_back_ && !inventoried_ && builder_->policy().local_documents)
                throw worker_failure("the corpus taken back from an earlier session waits for its first inventory");
            /*
                The store compared with the documents the corpus holds, once it opened (D30), and the dialogues on
                the documents it holds alone given, whatever file the workspace could not remove yet.
            */
            const bool documents = builder_->policy().generated_documents;
            std::set<std::string> current;
            if (documents)
            {
                // A document that left since the keys were read: the dialogues on it leave before this feed.
                if (sources_stale_)
                    refresh_sources(true);
                std::lock_guard<std::mutex> store_lock(store_m_);
                compare_store(true);
                current = sources_;
            }
            if (dialogues_->generated() == 0)
                throw worker_failure("the dialogues of this computer are not written yet");
            send_tokenizer(client, kind, serialized, examples, token_budget_);
            // The dialogues up to the bound of the worker (0.15.0), the reading stopped there, and the chunks it holds
            // after the last one (0.18.0).
            bool full = false;
            long long chunks = 0;
            const std::function<bool(std::string&)> give = [&](std::string& text) {
                if (cancelled_)
                    throw worker_failure("the subscription ended");
                send_text(client, text, &full, &chunks);
                wipe_secret(text);
                return !full;
            };
            try
            {
                if (documents)
                    dialogues_->for_each_current(current, give);
                else
                    dialogues_->for_each(give);
            }
            catch (const workspace_error&)
            {
                // A batch that cannot be read, or that a comparison took meanwhile, ends this feed: the next one
                // compares the store again, every batch opened, and a batch that cannot be read goes whole.
                if (documents)
                {
                    std::lock_guard<std::mutex> store_lock(store_m_);
                    unchecked_ = true;
                    dialogues_->forget_keys();
                }
                throw;
            }
            fed_chunks_ = chunks;
            return;
        }
        // The list of the documents under the lock, then each document read under it in turn: the requests to the
        // worker, which may wait while it is paused, hold no lock, and an inventory meanwhile changes the revision
        // or the additions, which feed the worker again.
        std::vector<std::string> files;
        {
            std::lock_guard<std::mutex> lock(m_);
            if (cancelled_)
                throw worker_failure("the subscription ended");
            files = builder_->corpus_files();
        }
        if (files.empty())
            throw worker_failure("the corpus of the session holds no document yet");
        if (taken_back_ && !inventoried_)
            throw worker_failure("the corpus taken back from an earlier session waits for its first inventory");
        // A first inventory gives the worker its documents at its end, once the corpus holds a first share, or once
        // it was cut short or failed with documents kept (0.11.0).
        if (!inventoried_ && !early_)
            throw worker_failure("the worker waits for the first inventory of the documents of this computer, or for a "
                "first share of them");
        send_tokenizer(client, kind, serialized, examples, token_budget_);
        /*
            The documents in the order of their names, in a cycle from the first one of the current slice (0.15.0):
            a worker that keeps no more of them, its bound reached, ends the slice there, the next slice starting at
            that document. A first document that the bound alone cannot hold is passed by, and left out of the appends
            until its text changes. The documents of a session that mixes the texts of its teachers stop at the share
            of the bound those texts leave them. given counts the bytes of the texts the worker kept alone.
        */
        long long given = 0, tokens = 0;
        bool full = false;
        const long long documents_bound = token_budget_ > 0 && mixes() ? static_cast<long long>(
            static_cast<double>(token_budget_) * (1 - builder_->policy().generated_share)) : 0;
        std::map<std::string, std::string> taken, passed;
        std::sort(files.begin(), files.end());
        size_t first = 0;
        {
            std::lock_guard<std::mutex> lock(m_);
            if (token_budget_ > 0)
                first = static_cast<size_t>(std::lower_bound(files.begin(), files.end(), slice_from_) - files.begin()) %
                    files.size();
        }
        std::string stopped;
        for (size_t k = 0; k < files.size() && !full; ++k)
        {
            const size_t at = (first + k) % files.size();
            const std::string& path = files[at];
            std::vector<std::string> texts;
            std::string digest;
            {
                std::lock_guard<std::mutex> lock(m_);
                if (cancelled_)
                    throw worker_failure("the subscription ended");
                // A document an inventory removed meanwhile fails the feed, which the runner takes again on the
                // corpus as it stands: the worker never builds its model on a part of it.
                file_entry entry;
                if (!j_.find_file(path, entry) || !entry.complete)
                    throw worker_failure("the corpus changed during the feed");
                digest = entry.sha256;
                const std::string id = path.substr(path.find_last_of('/') + 1);
                texts = corpus_documents(data_key_, session_, id, ws_.read_file(path, 1LL << 30));
            }
            for (std::string& text : texts)
            {
                if (!full)
                {
                    const long long held = send_text(client, text, &full);
                    if (!full)
                    {
                        given += static_cast<long long>(text.size());
                        tokens = held;
                    }
                }
                wipe_secret(text);
            }
            if (full && taken.empty())
            {
                // The first document of the slice, which the bound alone cannot hold, is passed by.
                passed[path] = digest;
                full = false;
                continue;
            }
            if (full)
            {
                stopped = path;
            }
            else
            {
                taken[path] = digest;
                // The share of the documents of a session that mixes the texts of its teachers, reached.
                if (documents_bound > 0 && tokens >= documents_bound && k + 1 < files.size())
                {
                    full = true;
                    stopped = files[(at + 1) % files.size()];
                }
            }
        }
        // A corpus whose every document passes the bound of the worker trains nothing: the feed fails, transient,
        // the runner trying again later.
        if (taken.empty())
            throw worker_failure("every document of the corpus passes the bound of the tokens of the worker");
        long long fed = tokens;
        if (mixes())
            give_teacher_texts(client, given, fed);
        /*
            What the worker holds, told once the feed went whole; a corpus that fits the bound of the worker counts
            the tokens of a slice anew, from the first round of the next one.
        */
        {
            std::lock_guard<std::mutex> lock(m_);
            slice_next_ = full ? stopped : std::string();
            given_ = taken;
            passed_ = passed;
            appendable_ = !full && !mixes();
            if (!full && slice_trained_ != 0)
            {
                slice_trained_ = 0;
                save_slice();
            }
        }
        fed_tokens_ = fed;
        sliced_ = full;
    }

    void student_corpus::give_teacher_texts(worker_client& client, long long given, long long& fed)
    {
        /*
            The texts the teachers wrote on the documents the corpus holds (D18), drawn at random so that each feed
            takes another part of them when they pass the share of the policy: the texts take share / (1 - share) of
            the bytes of the documents at most, the batches drawn by their sealed bytes, a little above those of
            their texts, so that a feed opens about the share it takes (0.2.0). The texts a generation wrote alone,
            never the dialogues written beforehand. A batch that cannot be read ends this feed, as for the dialogues
            of a session.
        */
        std::set<std::string> current;
        if (sources_stale_)
            refresh_sources(true);
        {
            std::lock_guard<std::mutex> store_lock(store_m_);
            compare_store(true);
            current = sources_;
        }
        const double share = builder_->policy().generated_share;
        const long long allowed = static_cast<long long>(share / (1 - share) * static_cast<double>(given));
        std::mt19937_64 random(std::random_device{}());
        long long texts_given = 0;
        try
        {
            /*
                Up to the bound of the worker as well, the texts that fill it ending the drawing (0.15.0). The tokens
                of the slice are all those the worker holds, the texts of the teachers among them.
            */
            bool texts_full = false;
            dialogues_->for_each_drawn(current, allowed, random, [&](std::string& text, const example_mark&) {
                if (cancelled_)
                    throw worker_failure("the subscription ended");
                if (texts_given + static_cast<long long>(text.size()) <= allowed && !texts_full)
                {
                    const long long held = send_text(client, text, &texts_full);
                    if (!texts_full)
                    {
                        texts_given += static_cast<long long>(text.size());
                        fed = held;
                    }
                }
                wipe_secret(text);
                return texts_given < allowed && !texts_full;
            });
        }
        catch (const workspace_error&)
        {
            std::lock_guard<std::mutex> store_lock(store_m_);
            unchecked_ = true;
            dialogues_->forget_keys();
            throw;
        }
    }

    std::vector<std::string> student_corpus::given_files()
    {
        std::lock_guard<std::mutex> lock(m_);
        std::vector<std::string> out;
        for (const auto& g : given_)
            out.push_back(g.first);
        return out;
    }

    std::vector<std::string> student_corpus::corpus_files()
    {
        std::lock_guard<std::mutex> lock(m_);
        return builder_->corpus_files();
    }

    void student_corpus::next_slice()
    {
        // The next slice begins where the last feed stopped, its tokens counted anew; the journal keeps both for a
        // start of the service.
        std::lock_guard<std::mutex> lock(m_);
        if (cancelled_)
            return;
        if (!slice_next_.empty())
            slice_from_ = slice_next_;
        slice_trained_ = 0;
        save_slice();
    }

    void student_corpus::count_trained(double tokens)
    {
        // The tokens a round trained count for the slice the worker holds alone, a corpus that fits the bound counting
        // none.
        if (!(tokens > 0) || !sliced_)
            return;
        std::lock_guard<std::mutex> lock(m_);
        if (cancelled_)
            return;
        slice_trained_ += tokens;
        save_slice();
    }

    bool student_corpus::slice_done()
    {
        if (!sliced_)
            return false;
        std::lock_guard<std::mutex> lock(m_);
        return slice_trained_ >= static_cast<double>(fed_tokens_.load());
    }

    double student_corpus::slice_trained()
    {
        std::lock_guard<std::mutex> lock(m_);
        return slice_trained_;
    }

    void student_corpus::save_slice()
    {
        // The count first, then the first document of the slice, in one value: one write keeps both together.
        try
        {
            j_.put(slice_key(), std::to_string(static_cast<long long>(slice_trained_)) + "\n" + slice_from_);
        }
        catch (const std::exception&)
        {
            // A journal that refuses it leaves the slice and its count for this start of the service alone.
        }
    }

    bool student_corpus::append(worker_client& client)
    {
        std::vector<std::string> files;
        std::map<std::string, std::string> digests;
        {
            std::lock_guard<std::mutex> lock(m_);
            if (cancelled_)
                throw worker_failure("the subscription ended");
            if (!appendable_ || mixes())
                return false;
            // The registry of the session in one reading: the digest of each sealed text against the one given.
            std::map<std::string, std::string> registered;
            for (const file_entry& f : j_.files(session_))
                if (f.complete)
                    registered[f.path] = f.sha256;
            for (const std::string& path : builder_->corpus_files())
            {
                const auto held = given_.find(path);
                const auto now = registered.find(path);
                const auto by = passed_.find(path);
                if (now == registered.end())
                    continue;
                /*
                    A document read again since it was given, or since the feed passed it by, holds another text: the
                    worker is fed anew. A document passed by keeps out of the appends otherwise.
                */
                if ((held != given_.end() && held->second != now->second) ||
                        (by != passed_.end() && by->second != now->second))
                    return false;
                if (held == given_.end() && by == passed_.end())
                {
                    files.push_back(path);
                    digests[path] = now->second;
                }
            }
        }
        bool full = false;
        long long tokens = fed_tokens_;
        for (const std::string& path : files)
        {
            std::vector<std::string> texts;
            {
                std::lock_guard<std::mutex> lock(m_);
                if (cancelled_)
                    throw worker_failure("the subscription ended");
                file_entry entry;
                // A document removed meanwhile changes the revision, which feeds the worker anew.
                if (!j_.find_file(path, entry) || !entry.complete)
                    continue;
                const std::string id = path.substr(path.find_last_of('/') + 1);
                texts = corpus_documents(data_key_, session_, id, ws_.read_file(path, 1LL << 30));
            }
            for (std::string& text : texts)
            {
                if (!full)
                    tokens = send_text(client, text, &full);
                wipe_secret(text);
            }
            std::lock_guard<std::mutex> lock(m_);
            if (full)
            {
                // The worker reached its bound: the documents it holds make the current slice, the next one starting
                // at this document.
                appendable_ = false;
                slice_next_ = path;
                break;
            }
            given_[path] = digests[path];
        }
        if (full)
            sliced_ = true;
        fed_tokens_ = tokens;
        return true;
    }
}
}
