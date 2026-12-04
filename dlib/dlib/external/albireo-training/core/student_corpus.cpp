// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "student_corpus.h"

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
        }
    }

    corpus_builder::counts student_corpus::update(const corpus_builder::walker& walk, int64_t now,
        const corpus_builder::reader& read, const corpus_builder::pseudonymizer& pseudo, const std::string& writer,
        const corpus_builder::readiness& ready)
    {
        std::lock_guard<std::mutex> lock(m_);
        if (cancelled_)
            throw std::runtime_error("the subscription ended: no inventory");
        // A session that gives the computer no document to read takes no inventory.
        if (!builder_->policy().local_documents)
            return corpus_builder::counts();
        // Once cancelled, the walk or the reading stops at once, nothing more read or pseudonymized: the purge
        // erases what the inventory decided.
        const corpus_builder::walker cancellable_walk = [&](const corpus_builder::visitor& visit) {
            walk([&](const file_facts& f, const std::string& why) {
                if (cancelled_)
                    throw inventory_stopped("the subscription ended");
                return visit(f, why);
            });
        };
        const corpus_builder::reader cancellable_read = [&](const file_facts& f) {
            if (cancelled_)
                throw inventory_stopped("the subscription ended");
            return read(f);
        };
        const corpus_builder::pseudonymizer cancellable_pseudo = [&](std::string& text, const std::string& document,
            std::string& by) {
            return !cancelled_ && pseudo && pseudo(text, document, by);
        };
        const corpus_builder::readiness cancellable_ready = [&] { return !cancelled_ && (!ready || ready()); };
        const corpus_builder::counts c = builder_->update(cancellable_walk, now, cancellable_read,
            pseudo ? cancellable_pseudo : corpus_builder::pseudonymizer(), writer, cancellable_ready);
        if (c.added > 0 || c.removed > 0)
            ++revision_;
        return c;
    }

    std::string student_corpus::teacher_tag(const std::string& model) const
    {
        return albireo::training::teacher_tag(tag_key_, model);
    }

    size_t student_corpus::documents()
    {
        std::lock_guard<std::mutex> lock(m_);
        if (builder_->policy().master_data)
            return master_data_ ? master_data_->size() : 0;
        if (dialogues_)
            return static_cast<size_t>(dialogues_->count());
        return builder_->corpus_files().size();
    }

    void student_corpus::set_master_data(std::shared_ptr<const std::vector<std::string>> documents)
    {
        std::lock_guard<std::mutex> lock(m_);
        master_data_ = std::move(documents);
        ++revision_;
    }

    void student_corpus::set_tokenizer(std::shared_ptr<const std::string> serialized)
    {
        std::lock_guard<std::mutex> lock(m_);
        tokenizer_ = std::move(serialized);
        ++revision_;
    }

    void student_corpus::feed(worker_client& client, const std::string& architecture, const std::string& container)
    {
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
                std::lock_guard<std::mutex> lock(m_);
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
            {
                std::lock_guard<std::mutex> lock(m_);
                if (cancelled_)
                    throw worker_failure("the subscription ended");
                share = master_data_;
            }
            if (!share || share->empty())
                throw worker_failure("the share of the data of the master has not come yet");
            send_tokenizer(client, kind, serialized);
            for (const std::string& text : *share)
            {
                if (cancelled_)
                    throw worker_failure("the subscription ended");
                send_text(client, text);
            }
            return;
        }
        /*
            The dialogues this computer wrote for the session, and those written beforehand: the store reads a batch
            at a time, its files written whole before the journal names them, so that a batch the generation writes
            meanwhile is given or not, never in part, and the revision that grows with it feeds the worker again.
        */
        if (dialogues_)
        {
            if (cancelled_)
                throw worker_failure("the subscription ended");
            if (dialogues_->generated() == 0)
                throw worker_failure("the dialogues of this computer are not written yet");
            send_tokenizer(client, kind, serialized);
            dialogues_->for_each([&](std::string& text) {
                if (cancelled_)
                    throw worker_failure("the subscription ended");
                send_text(client, text);
                wipe_secret(text);
                return true;
            });
            return;
        }
        // The list of the documents under the lock, then each document read under it in turn: the requests to the
        // worker, which may wait while it is paused, hold no lock, and an inventory meanwhile changes the revision,
        // which feeds the worker again.
        std::vector<std::string> files;
        {
            std::lock_guard<std::mutex> lock(m_);
            if (cancelled_)
                throw worker_failure("the subscription ended");
            files = builder_->corpus_files();
        }
        if (files.empty())
            throw worker_failure("the corpus of the session holds no document yet");
        send_tokenizer(client, kind, serialized);
        for (const std::string& path : files)
        {
            std::vector<std::string> texts;
            {
                std::lock_guard<std::mutex> lock(m_);
                if (cancelled_)
                    throw worker_failure("the subscription ended");
                // A document an inventory removed meanwhile fails the feed, which the runner takes again on the
                // corpus as it stands: the worker never builds its model on a part of it.
                file_entry entry;
                if (!j_.find_file(path, entry) || !entry.complete)
                    throw worker_failure("the corpus changed during the feed");
                const std::string id = path.substr(path.find_last_of('/') + 1);
                texts = corpus_documents(data_key_, session_, id, ws_.read_file(path, 1LL << 30));
            }
            for (std::string& text : texts)
            {
                send_text(client, text);
                wipe_secret(text);
            }
        }
    }
}
}
