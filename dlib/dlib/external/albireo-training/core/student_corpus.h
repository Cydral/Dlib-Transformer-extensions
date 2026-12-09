// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_STUDENT_CORPUS_H_
#define ALBIREO_TRAINING_CORE_STUDENT_CORPUS_H_

#include <atomic>
#include <memory>
#include <mutex>
#include <set>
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
                walker and the reader given (the collector in production), with the folders of the
                account whose documents it reads when they are given (D20). feed() gives the worker the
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
            corpus_builder::readiness(), const document_folders* folders = nullptr);

        /*
            Throws worker_failure, transient while the corpus is empty or the tokenizer of the session has not
            come. container: the path of the container of a session of adapters, whose tokenizer the worker
            reads (architecture "adapters"); empty for an architecture of the component. examples: the worker
            learns the dialogues of one exchange as examples whose questions the loss leaves out (D30), as it
            always does for a container (send_tokenizer()).
        */
        void feed(worker_client& client, const std::string& architecture, const std::string& container = std::string(),
            bool examples = false);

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
        /*
            A session whose students write their dialogues: the store of the pairs of preference this computer keeps
            for the session (D18), in the folder "preferences" of its area, sealed as the dialogues under the name of
            each batch behind that of its folder, which the purge of the session erases and no feed reads; nullptr for
            another session.
        */
        dialogue_store* preferences() { return preferences_.get(); }
        /*
            A foundation whose students learn the texts of their teachers beside their documents (D18,
            policy().generated_share above 0): feed() gives the worker the documents of the corpus, then the texts of
            dialogues() on the documents it holds, drawn at random within the share of the policy of the bytes it
            gives; the revision grows with the documents as well.
        */
        bool mixes() const { return builder_->policy().generated && builder_->policy().generated_share > 0; }
        /*
            The fingerprints of the dialogues or texts the store holds on the documents the corpus holds (D18), which
            a generation writes never again; empty when a batch cannot be read.
        */
        std::set<std::string> known_examples();
        // The tag of the batches of a teacher in dialogues(), under a key of this corpus (teacher_tag()).
        std::string teacher_tag(const std::string& model) const;
        /*
            A session whose students write examples on their documents as well (policy().generated_documents,
            D30): the texts of the documents of the corpus in the languages given (or of an unknown language), as
            the inventory wrote them, pseudonymized as the policy asks, in another order at each call and
            max_bytes at most, the last one cut at the end of a line. Without texts, whether they are known, read
            nothing. False, texts empty, while an inventory holds the corpus, once the corpus is cancelled, and
            while no inventory ended (mark_inventoried()) and the corpus holds no such document; true at once for
            another session. feed() gives the worker the dialogues alone.
        */
        bool passages(std::vector<std::string>* texts, size_t max_bytes, const std::vector<std::string>& languages,
            std::vector<std::string>* sources = nullptr);
        // An inventory ended before this object, which the record of the host tells.
        void mark_inventoried();
        /*
            The corpus is a dataset an earlier subscription read (D15): feed() gives the worker none of its documents
            before an inventory of this object, or one an earlier start of this subscription took (mark_inventoried()),
            ended, so that a document that left the folders since, or one another account gave, trains nothing.
        */
        void taken_back() { taken_back_ = true; }
        /*
            Writes a batch of the dialogues of a teacher, each written on the document of its key in sources (D30),
            a source passages() gave with the texts, empty for a dialogue on none: false, nothing written, when one
            of them left the corpus or was read again since. An inventory that sees a document leave or change takes
            the dialogues written on it out of the store (dialogue_store::drop_stale()), the revision growing, and
            take_rewrite() then answers true once, so that the generation writes them anew. The first feed or
            inventory after the corpus opens compares the store as well, for the dialogues on a text that an
            inventory stopped by the end of the service replaced.
        */
        bool add_dialogues(const std::vector<std::string>& batch, const std::string& tag,
            const std::vector<std::string>& sources,
            const std::vector<example_mark>& marks = std::vector<example_mark>());
        // As add_dialogues(), for a batch of pairs of preference (D18), which the comparisons drop alike.
        bool add_preferences(const std::vector<std::string>& batch, const std::string& tag,
            const std::vector<std::string>& sources,
            const std::vector<example_mark>& marks = std::vector<example_mark>());
        bool take_rewrite();

        void cancel() { cancelled_ = true; }
        bool cancelled() const { return cancelled_; }
        void wait_idle() { std::lock_guard<std::mutex> lock(m_); }
        /*
            Grows each time an inventory adds a document to the corpus or removes one from it, but in a session
            whose students write their dialogues, where it grows with the dialogues alone, unless it mixes() them.
        */
        unsigned long revision() const { return revision_; }

        // The bytes of the workspace the corpus may hold (corpus_builder::set_share()), 0 for its budget alone
        // (0.10.0).
        void set_share(long long bytes)
        {
            std::lock_guard<std::mutex> lock(m_);
            builder_->set_share(bytes);
        }
        // Fixed for the life of the object, the folders of the account an inventory reads staying apart from it
        // (corpus_builder::set_folders()).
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
        std::atomic<bool> inventoried_{false};   // an inventory ended, set under m_
        std::atomic<bool> taken_back_{false};
        // The keys of the documents of the corpus the dialogues may stand on, and batches dropped since the last
        // take_rewrite(); under store_m_, which an inventory takes after m_.
        std::set<std::string> source_keys();
        std::mutex store_m_;
        std::set<std::string> sources_;
        std::atomic<bool> rewrite_{false};
        // The store waits to be compared with the documents of sources_: since the corpus opened, or since a
        // comparison that did not end; the next feed or inventory compares it (compare_store()).
        bool unchecked_ = false;
        // True when the comparison took dialogues out of the store.
        bool compare_store(bool feeding);
        /*
            The share of the data of the master and the tokenizer of the session, under a lock of their own (0.10.0):
            a runner that receives them never waits for an inventory, which holds m_ for its whole run.
        */
        mutable std::mutex shared_m_;
        std::shared_ptr<const std::vector<std::string>> master_data_;   // under shared_m_
        std::shared_ptr<const std::string> tokenizer_;                   // under shared_m_
        std::unique_ptr<dialogue_store> dialogues_;
        std::unique_ptr<dialogue_store> preferences_;
        std::string tag_key_;
    };
}
}

#endif // ALBIREO_TRAINING_CORE_STUDENT_CORPUS_H_
