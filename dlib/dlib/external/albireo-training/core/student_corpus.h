// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_STUDENT_CORPUS_H_
#define ALBIREO_TRAINING_CORE_STUDENT_CORPUS_H_

#include <atomic>
#include <chrono>
#include <map>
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
                worker_failure while the corpus holds no document, or none that the bound of the worker
                holds (set_token_budget()), or before its first inventory ended, while the corpus holds
                less than a first share of documents (share_step()), no first inventory was cut short
                or failed with documents kept and no earlier start of the service kept documents in it,
                a corpus taken back from an earlier session waiting for its first inventory, so that
                the runner waits for them. The corpus stays open while an inventory runs (0.11.0): one
                inventory at a time, whose changes of each document take the lock a feed takes to list
                the documents and to read each one, never during its requests to the worker. A document
                that leaves the corpus, or that the inventory keeps again from another provenance,
                makes the revision grow, at once for the first of an inventory, then once a minute at
                most while it runs, and at its end, and the worker receives the corpus again at its
                next call; the documents added make the additions grow, each time a share of them came
                while the inventory runs and at its end, and the worker receives them before its next
                round (worker_trainable). cancel(), which takes no lock, ends the inventory under way
                at its next document, nothing more read or pseudonymized, and refuses every later
                inventory and feed, so that the purge of the session follows; wait_idle() returns once
                no inventory runs. For a session that brings the data of its master
                (policy().master_data), the computer gives no document: update() reads nothing, and
                feed() gives the share set_master_data() received, transient until it comes. For a
                session whose students write their dialogues (policy().generated), feed() gives the
                dialogues of dialogues(), and update() reads the documents of the computer only when
                they write on them (policy().generated_documents) or mix them with the dialogues
                (mixes()). An architecture of more than 256 tokens takes the tokenizer of the session
                that set_tokenizer() received, the feed transient until it comes.
        !*/
    public:
        // secret: 32 bytes of the computer; rules: the rules the description of the session gives.
        student_corpus(journal& j, workspace& ws, const std::string& session, const std::string& secret,
            const local_policy& local, const master_rules& rules);

        // progress, when given, is told the counts of the inventory as corpus_builder tells them (0.11.0), but the
        // report before the removals of a listing taken up (corpus_builder::counts::before_removals), kept here.
        corpus_builder::counts update(const corpus_builder::walker& walk, int64_t now,
            const corpus_builder::reader& read, const corpus_builder::pseudonymizer& pseudo,
            const std::string& writer = std::string(), const corpus_builder::readiness& ready =
            corpus_builder::readiness(), const document_folders* folders = nullptr,
            const corpus_builder::progress& progress = corpus_builder::progress());
        // With a resumable walk (corpus_builder::update(), 0.15.0): a digest "" takes no listing again and seals none.
        corpus_builder::counts update(const corpus_builder::resumable_walker& walk, const std::string& digest,
            int64_t now, const corpus_builder::reader& read, const corpus_builder::pseudonymizer& pseudo,
            const std::string& writer = std::string(), const corpus_builder::readiness& ready =
            corpus_builder::readiness(), const document_folders* folders = nullptr,
            const corpus_builder::progress& progress = corpus_builder::progress());

        /*
            Throws worker_failure, transient while the corpus is empty, while every document of it passes the bound of
            the worker, or the tokenizer of the session has not come. container: the path of the container of a session
            of adapters, whose tokenizer the worker reads (architecture "adapters"); empty for an architecture of the
            component. examples: the worker learns the dialogues of one exchange as examples whose questions the loss
            leaves out (D30), as it always does for a container (send_tokenizer()).
        */
        void feed(worker_client& client, const std::string& architecture, const std::string& container = std::string(),
            bool examples = false);

        /*
            The bound of the tokens of the worker (0.15.0), 0 for none, which the service draws from the memory of the
            computer: a feed gives the worker the documents of the corpus in the order of their names, in a cycle, from
            the first document of the current slice until the worker keeps no more (send_text()), so that its memory
            stays bounded whatever the corpus; a feed again, the worker started anew or the corpus changed, gives the
            same slice. A first document that the bound alone cannot hold is passed by, and the appends leave it out
            until it is read again with another text; a corpus whose every document passes the bound fails the feed
            (worker_failure, transient). sliced() tells whether the last feed left documents out, and slice_tokens() the
            tokens it gave then, 0 otherwise. The rounds count the tokens they train (count_trained()) for the slice the
            worker holds alone, a corpus that fits the bound counting none and setting the count back to 0; once the
            count reaches the tokens of the slice (slice_done()), the runner moves to the next slice (next_slice()),
            counted anew. The first document of the current slice and its count stay in the journal of the dataset,
            written at each round, so that a start of the service takes the slice it left with the tokens trained on
            it, and a feed that fails keeps the count of the slice it gives again; a subscription that takes the
            dataset back (D15) takes both, and a round trained again after a failure counts again, which moves the
            slice a little early.
        */
        void set_token_budget(long long tokens) { token_budget_ = tokens > 0 ? tokens : 0; }
        bool sliced() const { return sliced_; }
        long long slice_tokens() const { return sliced_ ? fed_tokens_.load() : 0; }
        /*
            The chunks of the probabilities of the teachers the worker held at the end of the last feed of dialogues,
            of the share of a master or of the dialogues this computer wrote (0.18.0), as it told them (send_text()),
            0 for none, for a feed of documents or before a feed went whole: what the events of the student tell.
        */
        long long fed_chunks() const { return fed_chunks_; }
        void next_slice();
        void count_trained(double tokens);
        bool slice_done();
        double slice_trained();
        // The files of the corpus the worker holds since the last feed and its appends, in the order of their names,
        // and those of the corpus.
        std::vector<std::string> given_files();
        std::vector<std::string> corpus_files();

        /*
            Gives the worker, after its load, the documents an inventory added since the last feed or append, the
            model it built reading its corpus as it grows (0.15.0): true when they went, the slice it holds then
            growing; false when the corpus is not one of documents alone (the dialogues of a session, the data of
            its master), when the last feed left documents out or failed, a feed forgetting the former one from its
            start, or when a document given or passed by was read again with another text since, the runner then
            feeding the worker anew.
            Throws worker_failure as feed() does.
        */
        bool append(worker_client& client);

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
            and those written, transient until a batch is written; dialogues_changed() makes the additions grow,
            which feed the worker again before its next round (0.11.0).
        */
        dialogue_store* dialogues() { return dialogues_.get(); }
        void dialogues_changed() { ++additions_; }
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
            max_bytes at most, the last one cut at the end of a line, those an inventory under way kept so far
            included (0.11.0), whose keys add_dialogues() then takes while the corpus holds them. Without texts,
            whether they are known, read nothing. False, texts empty, once the corpus is cancelled, and while no
            inventory ended (mark_inventoried()) and the corpus holds no such document; true at once for another
            session. feed() gives the worker the dialogues alone.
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
            of them is not among the keys of the store, a document that left the corpus or was read again before
            they were last read. An inventory that sees a document leave or change takes the dialogues written on it
            out of the store at its next share or at its end, and a feed does so first for a document that left
            (dialogue_store::drop_stale()), the revision growing but for a feed, and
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
        void wait_idle() { std::lock_guard<std::mutex> lock(pass_m_); }
        /*
            Grows when a text leaves what the worker receives, so that the worker receives the corpus again at its
            next call: a document an inventory removes from the corpus, sets aside or keeps again from another
            provenance, at once for the first of an inventory, then once a minute at most while it runs, and at its
            end or at a failure once its walk returned; the dialogues written on a document that left; the share of
            the data of the master or the tokenizer that comes. In a session whose students write their dialogues, a
            document that leaves counts when it mixes() them or when the dialogues are written on the documents
            (D30).
        */
        unsigned long revision() const { return revision_; }
        /*
            Grows each time texts are added to what the worker receives (0.11.0): the documents an inventory added,
            each time a share of them came while it runs (share_step()) and at its end, and the dialogues written
            (dialogues_changed()), so that the worker receives them before its next round, the round under way keeping
            its own. In a session whose students write their dialogues, the documents count only when it mixes() them.
        */
        unsigned long additions() const { return additions_; }
        /*
            The sealed bytes of documents an inventory under way adds before the worker receives them (0.11.0): a
            corpus that holds a first share gives the worker documents to train on before its first inventory ended,
            and each later share an inventory adds, a quarter of the corpus at least, makes the additions grow. 16 MiB
            by default; set before any update().
        */
        void set_share_step(long long bytes) { share_step_ = bytes > 0 ? bytes : 1; }
        long long share_step() const { return share_step_; }
        // Whether an inventory runs now.
        bool inventory_running() const { return passing_; }
        // Whether the worker may take the documents of a first inventory that has not ended (0.11.0, feed()).
        bool early() const { return early_; }

        // The bytes of the workspace the corpus may hold (corpus_builder::set_share()), 0 for its budget alone
        // (0.10.0); from any thread.
        void set_share(long long bytes) { builder_->set_share(bytes); }
        // The seconds a document stays unread after its last change (corpus_builder::set_settle(), 0.14.0); set
        // before any update().
        void set_settle(int64_t seconds) { builder_->set_settle(seconds); }
        // The similarity of a near duplicate (corpus_builder::set_near_duplicates(), 0.15.0); set before any update().
        void set_near_duplicates(double similarity) { builder_->set_near_duplicates(similarity); }
        // Fixed for the life of the object, the folders of the account an inventory reads staying apart from it
        // (corpus_builder::set_folders()).
        const effective_policy& policy() const { return builder_->policy(); }
        size_t documents();

    private:
        // The texts of the teachers a feed of documents mixes with them, up to their share of the bytes given; fed
        // becomes the tokens the worker holds.
        void give_teacher_texts(worker_client& client, long long given, long long& fed);

        journal& j_;
        workspace& ws_;
        std::string session_;
        std::string data_key_;
        std::unique_ptr<corpus_builder> builder_;
        // The lock of the changes of the documents and of their readings, and the lock of one inventory at a time
        // (0.11.0), taken before it.
        std::mutex m_;
        std::mutex pass_m_;
        std::atomic<bool> cancelled_{false};
        std::atomic<unsigned long> revision_{0};
        std::atomic<unsigned long> additions_{0};
        std::atomic<bool> inventoried_{false};   // an inventory ended
        std::atomic<bool> taken_back_{false};
        /*
            The inventory under way (0.11.0), on its thread alone but passing_ and early_: what it added, removed and
            replaced when the worker was last told, the bytes the corpus held at its last count, and whether the
            worker may train on the documents before a first inventory ended: the corpus holds a first share of them, a
            first inventory was cut short or failed with documents kept, or the corpus held documents when it opened,
            which an earlier start of the same subscription kept (a corpus taken back waits all the same, feed()).
        */
        std::atomic<bool> passing_{false};
        std::atomic<bool> early_{false};
        /*
            The slices of a corpus beyond the bound of the worker (0.15.0). The bound, which set_token_budget() sets
            before the runner starts and nothing changes after; whether the last feed left documents out and the
            tokens the worker holds, atomics that the runner reads; where the slices start, the files the worker holds
            and those the last feed passed by, under m_.
        */
        long long token_budget_ = 0;
        // The first document of the current slice, "" for the first of the corpus, and the one where the last feed
        // stopped, which begins the next slice; the tokens the rounds trained on the current slice. The first one and
        // the count kept in the journal under slice_key(), in one value (save_slice()).
        std::string slice_from_, slice_next_;
        double slice_trained_ = 0;
        std::string slice_key() const { return "corpus slice\n" + session_; }
        void save_slice();
        std::atomic<bool> sliced_{false};
        std::atomic<long long> fed_tokens_{0}, fed_chunks_{0};
        // The files the worker holds, each with the digest of its sealed text then: a document of the corpus read
        // again since holds another text, which a feed gives again.
        std::map<std::string, std::string> given_;
        // The documents the last feed that succeeded passed by, larger than the bound alone, with the digests of their
        // texts then; empty from the start of a feed until it succeeds.
        std::map<std::string, std::string> passed_;
        bool appendable_ = false;
        long long share_step_ = 16LL << 20;
        long long step_bytes_ = 0;      // added_bytes of the counts when the additions last grew in this inventory
        long long step_corpus_ = 0;     // corpus_bytes then
        long long step_held_ = 0;       // document_bytes at the last count
        size_t step_added_ = 0, step_removed_ = 0, step_replaced_ = 0;
        // A document left since the revision last grew in this inventory, which grows it once a minute at most.
        bool left_ = false, left_told_ = false;
        std::chrono::steady_clock::time_point left_at_;
        /*
            Takes the counts of an inventory under way: a document that left grows the revision, the first of the
            inventory at once and the next ones once a minute at most, and leaves the keys of the store to read again;
            a share of documents added grows the additions, and the keys follow it.
        */
        void step(const corpus_builder::counts& c);
        /*
            The keys of the documents of the store follow the corpus (D30): the dialogues on a document that left or
            was read again go, and the revision grows for them, but for a feed (feeding), which gives the store as the
            keys of now leave it. True when keys left.
        */
        bool refresh_sources(bool feeding = false);
        // The keys of the documents of the corpus the dialogues may stand on, and batches dropped since the last
        // take_rewrite(); under store_m_, which is never taken under m_, and under which passages() and
        // refresh_sources() alone take m_.
        std::set<std::string> source_keys();
        std::mutex store_m_;
        std::set<std::string> sources_;
        // A document left the corpus since the keys were read: the next feed reads them again first (0.11.0).
        std::atomic<bool> sources_stale_{false};
        std::atomic<bool> rewrite_{false};
        // The store waits to be compared with the documents of sources_: since the corpus opened, or since a
        // comparison that did not end; the next feed or inventory compares it (compare_store()).
        bool unchecked_ = false;
        // True when the comparison took dialogues out of the store.
        bool compare_store(bool feeding);
        /*
            The share of the data of the master and the tokenizer of the session, under a lock of their own (0.10.0):
            a runner that receives them never waits for the change of a document.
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
