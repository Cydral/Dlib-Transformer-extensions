// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_STUDENT_CORPUS_H_
#define ALBIREO_TRAINING_CORE_STUDENT_CORPUS_H_

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "compute.h"
#include "corpus.h"
#include "distillation.h"
#include "journal.h"
#include "policy.h"
#include "workspace.h"

/*
    The data of the subscription of a student: the policy the computer applies to the session (its
    local policy intersected with the rules of the master), the corpus of the session built from the
    documents of the computer, or the share of the data of the master for a session that brings it,
    and what the worker receives of it. The keys of the corpus (its data key and the key of its
    journal) derive from a secret of the computer and the name of the session, so that nothing more
    is kept for them; the purge of the session erases the files they sealed.
*/

namespace albireo
{
namespace training
{
    class student_corpus
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The corpus of one session on this computer. update() takes one inventory through the
                walker and the reader given (the collector in production). feed() gives the worker the
                tokenizer of the architecture and every document of the corpus, and throws a transient
                worker_failure while the corpus holds no document, so that the runner waits for the
                first inventory. An inventory holds a lock of the object, which a feed takes only to
                list the documents and to read each one, never during its requests to the worker;
                cancel(), which takes no lock, ends the inventory under way at its next document,
                nothing more read or pseudonymized, and refuses every later inventory and feed, so
                that the purge of the session follows; wait_idle() returns once no inventory holds
                the lock. For a session that brings the data of its master (policy().master_data),
                the computer gives no document: update() reads nothing, and feed() gives the share
                set_master_data() received, transient until it comes. For a session whose students
                write their dialogues (policy().generated), update() reads nothing either, and feed()
                gives the dialogues of dialogues(). An architecture of more than 256 tokens takes the
                tokenizer of the session that set_tokenizer() received, the feed transient until it
                comes.
        !*/
    public:
        // secret: 32 bytes of the computer; rules: the rules the description of the session gives.
        student_corpus(journal& j, workspace& ws, const std::string& session, const std::string& secret,
            const local_policy& local, const master_rules& rules);

        corpus_builder::counts update(const corpus_builder::walker& walk, int64_t now,
            const corpus_builder::reader& read, const corpus_builder::pseudonymizer& pseudo,
            const std::string& writer = std::string(), const corpus_builder::readiness& ready =
            corpus_builder::readiness());

        /*
            Throws worker_failure, transient while the corpus is empty or the tokenizer of the session has not
            come. container: the path of the container of a session of adapters, whose tokenizer the worker
            reads (architecture "adapters"); empty for an architecture of the component.
        */
        void feed(worker_client& client, const std::string& architecture, const std::string& container = std::string());

        // The share of the data of the master, which the engine received; the revision grows.
        void set_master_data(std::shared_ptr<const std::vector<std::string>> documents);
        // The tokenizer of the session (a dlib::bpe_tokenizer serialized), which the engine received with the
        // state; the revision grows.
        void set_tokenizer(std::shared_ptr<const std::string> serialized);

        /*
            A distillation whose students write their dialogues (policy().generated): the store of the dialogues
            this computer writes for the session, in the folder "dialogues" of the area of the session, each batch
            sealed by the data key of the corpus under its name (seal_dialogue_batch()), which the purge of the
            session erases; nullptr for another session. feed() gives the worker the dialogues written beforehand
            and those written, transient until a batch is written; dialogues_changed() makes the revision grow,
            which feeds the worker again.
        */
        dialogue_store* dialogues() { return dialogues_.get(); }
        void dialogues_changed() { ++revision_; }
        // The tag of the batches of a teacher in dialogues(), under a key of this corpus (teacher_tag()).
        std::string teacher_tag(const std::string& model) const;

        void cancel() { cancelled_ = true; }
        bool cancelled() const { return cancelled_; }
        void wait_idle() { std::lock_guard<std::mutex> lock(m_); }
        // Grows each time an inventory adds a document to the corpus or removes one from it.
        unsigned long revision() const { return revision_; }

        // Fixed for the life of the object.
        const effective_policy& policy() const { return builder_->policy(); }
        size_t documents();

    private:
        journal& j_;
        workspace& ws_;
        std::string session_;
        std::string data_key_;
        std::unique_ptr<corpus_builder> builder_;
        std::mutex m_;
        std::atomic<bool> cancelled_{false};
        std::atomic<unsigned long> revision_{0};
        std::shared_ptr<const std::vector<std::string>> master_data_;   // under m_
        std::shared_ptr<const std::string> tokenizer_;                   // under m_
        std::unique_ptr<dialogue_store> dialogues_;
        std::string tag_key_;
    };
}
}

#endif // ALBIREO_TRAINING_CORE_STUDENT_CORPUS_H_
