// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_CORPUS_H_
#define ALBIREO_TRAINING_CORE_CORPUS_H_

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <vector>
#include "inventory.h"
#include "journal.h"
#include "policy.h"
#include "workspace.h"

/*
    The corpus of a student (section 6, steps 2 to 7): the text of each admitted document is
    read, its secrets removed, checked against the criteria of the policy of the corpus, pseudonymized
    when the policy asks for it, and written in the corpus format of dlib (<<<doc>>>) as a file of
    the workspace sealed under the data key of the session. Each document considered gets an
    entry of the journal, sealed under the key of the journal and named by a keyed hash of its
    path, so that a document changed, set aside or removed is followed from one inventory to the
    next and the purge erases everything.
*/

namespace albireo
{
namespace training
{
    struct extraction
    {
        std::string format;   // "docx", "pptx", "xlsx", "pdf", "html", "txt"
        std::string text;     // one paragraph or one line of the document per line
        std::string reason;   // "" when read; "format", "protected", "unreadable" or "empty"
    };

    /*!
        ensures
            - Reads the text of a document of family from its content: Office packages through
              read_ooxml_text(), PDF through read_pdf_text() and layout_pdf_text() with the words
              cut at the end of a line joined again, HTML through read_html_text(), and text,
              Markdown, data and code in UTF-8, UTF-16 or Windows-1252.
            - The content decides the reader: a content that does not match the family gives the
              reason "format"; a password protected or encrypted document gives "protected".
            - Never throws.
    !*/
    extraction extract_text(const std::string& bytes, const std::string& family);

    struct text_verdict
    {
        std::string reason;          // "" kept; "length", "letters", "repetition" or "language"
        std::string language;        // ISO 639-1 code, "" when undetermined
        size_t secrets = 0;          // secrets removed from the text
        long long characters = 0;
        double letter_share = 0;
        double repetition = 0;       // the larger of the repeated lines and word sequences
    };

    /*!
        ensures
            - Removes from text the secrets find_secrets() reports, then checks the text against
              the length, the share of letters, the repetition and the languages of policy.
    !*/
    text_verdict filter_text(std::string& text, const effective_policy& policy);

    // The fingerprint of a text for the detection of duplicates: SHA-256 of its words in lower case.
    std::string text_fingerprint(const std::string& text);

    /*!
        ensures
            - seal_corpus_document() returns "ATC1", a random nonce and the AES-256-GCM seal of the
              document written in the corpus format, with "ATC1\n" + session + "\n" + id as
              associated data.
            - open_corpus_document() returns false when sealed was not sealed so.
    !*/
    std::string seal_corpus_document(const std::string& data_key, const std::string& session,
        const std::string& id, const std::string& text);
    bool open_corpus_document(const std::string& data_key, const std::string& session, const std::string& id,
        const std::string& sealed, std::string& text);

    /*!
        ensures
            - seal_dialogue_batch() returns "ATG1", a random nonce and the AES-256-GCM seal of bytes, a batch
              of the dialogues a student writes for its session (D25), under a key derived from the data key
              of its corpus, with "ATG1\n" + session + "\n" + name as associated data, so that a batch opens
              under its own name alone.
            - open_dialogue_batch() returns false when sealed was not sealed so.
    !*/
    std::string seal_dialogue_batch(const std::string& data_key, const std::string& session,
        const std::string& name, const std::string& bytes);
    bool open_dialogue_batch(const std::string& data_key, const std::string& session, const std::string& name,
        const std::string& sealed, std::string& bytes);

    struct document_entry
    {
        std::string path;
        uint64_t size = 0;
        int64_t modified = 0;
        std::string decision;       // "used" or "excluded"
        std::string reason;         // the reason of an exclusion
        std::string origin;         // "computer", or "import" for the import folder of the user
        std::string language;
        std::string fingerprint;
        long long characters = 0;
        size_t secrets = 0;
        std::string writer;         // what pseudonymized the text (the corpus of Pseudalis), "" for none
        // The MinHash signature of the text the corpus holds (0.15.0), 256 hexadecimal digits, "" for none.
        std::string signature;
        // The document of the corpus a document set aside as a "near_duplicate" resembles (0.15.0), and the
        // fingerprint of the text read of it then, before any pseudonymization: the near duplicate is read again
        // once that document is read again with another text.
        std::string original;
        std::string original_text;
        json to_json() const;
        static document_entry from_json(const json& value);
    };

    /*
        The seconds the service leaves a file unread after its last change (0.14.0, corpus_builder::set_settle()): a
        document that a program writes now is read once its writing settled, at an inventory after this delay, set
        aside meanwhile as "recent", so that no text cut by a writing under way enters a corpus.
    */
    const int64_t settle_seconds = 120;

    /*
        The similarity of a near duplicate in the service (0.15.0, corpus_builder::set_near_duplicates()): a document
        whose text, as the corpus would hold it, shares this share of its sequences of five words with a document of
        the corpus (dlib::text_minhash()) stays out of it with the reason "near_duplicate", and is read again once
        that document left the corpus or was read again with another text.
    */
    const double near_duplicate_similarity = 0.8;

    /*
        The listing of an inventory under way (0.15.0, corpus_builder::update() with a resumable walker): its files are
        sealed into the journal of the session as its walk gives them, walk_part_files at a time, and the count of the
        files it decided once a minute at most, so that an inventory stopped (the service stopped, the computer cut
        off) resumes where it stopped: its walk after the last file it sealed, or its decisions after the last count
        it wrote. A listing older than walk_resume_seconds, of another scope, or that three resumptions left
        unfinished is walked anew.
    */
    const size_t walk_part_files = 4096;
    const int64_t walk_resume_seconds = 86400;

    /*!
        ensures
            - Returns the digest of what a listing depends on: the roots, the exclusions and the bounds of scope, and
              policy as its JSON gives it (the families, the bounds, the import folder and its families), so that a
              listing of another scope or policy is walked anew.
    !*/
    std::string walk_digest(const inventory_scope& scope, const effective_policy& policy);

    class corpus_builder
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The corpus of one session on this computer. update() takes one inventory: a
                document new or changed since the last one is read and decided, one unchanged
                keeps its decision, and one gone or no longer admitted leaves the corpus. A
                document keeps its decision while its size and date stay the same, so that an
                inventory reads only what changed. The corpus holds at most its share of the
                workspace, so that the models and the exchanges keep their room: a document beyond
                it, or beyond the budget of the workspace, is set aside with the reason "budget"
                and read again at the next inventory, as one set aside while Pseudalis was away,
                one changed within settle_seconds ("recent") and one that another program wrote
                while it was read ("changing", 0.14.0).
                A document that another writer pseudonymized is read again too: the fictive values
                of a corpus of Pseudalis made again differ from those of the former one.
                Once set_near_duplicates() gave a similarity (0.15.0), a document whose text
                resembles the text of a document of the corpus at that similarity or more stays out
                of it as a "near_duplicate", read again once that document left or was read again
                with another text (document_entry::original_text); a document of the corpus without
                signature (kept from an earlier release) takes it from its sealed text at its next
                inventory, and leaves the corpus when it resembles another one.
        !*/
    public:
        // Reads the content of an admitted file: the collector in production.
        using reader = std::function<extraction(const file_facts&)>;
        /*
            Pseudonymizes the text of a document in place, the document named by the keyed hash of its
            path (document_id()), and gives in writer what wrote it; false when Pseudalis is absent,
            busy or fails.
        */
        using pseudonymizer = std::function<bool(std::string& text, const std::string& document,
            std::string& writer)>;
        // Whether the pseudonymizer works now: a document to pseudonymize waits unread while it does not.
        using readiness = std::function<bool()>;

        struct counts
        {
            size_t used = 0;          // in the corpus after the inventory, or so far while it runs
            size_t added = 0;         // read and kept by this inventory
            size_t excluded = 0;      // considered and set aside by this inventory
            size_t unchanged = 0;
            size_t removed = 0;       // left the corpus
            // Kept again under the pseudonymization of another provenance, its import folder moved (0.11.0).
            size_t replaced = 0;
            std::map<std::string, size_t> reasons;
            // While the inventory runs (0.11.0): the files its walk gave, those decided so far, unchanged ones
            // included, the sealed bytes it wrote into the corpus and those the corpus holds.
            size_t listed = 0;
            size_t examined = 0;
            long long added_bytes = 0;
            long long corpus_bytes = 0;
            long long document_bytes = 0;   // those of the documents alone, the stores of the session left out
            // The files of the walk set aside now, by reason, those it left unchanged included (0.11.0).
            std::map<std::string, size_t> aside;
            // The files of the listing of a stopped inventory that this one took up, and whether its walk had ended
            // (0.15.0).
            size_t resumed = 0;
            bool resumed_walked = false;
            // Set on the report of a listing taken up whose walk had ended, told before its removals: it says that
            // the walk ended, and nothing else (0.15.0).
            bool before_removals = false;
        };
        /*
            Told the counts of the inventory under way after its walk and after each file it decided (0.11.0), and,
            for a listing taken up whose walk had ended, before its removals (before_removals, 0.15.0).
        */
        using progress = std::function<void(const counts&)>;

        // Visits the files of an inventory: walk_inventory() in process, a collector in production.
        using visitor = std::function<bool(const file_facts&, const std::string& reason)>;
        using walker = std::function<void(const visitor&)>;
        /*
            Where a resumable walk starts (0.15.0): after the file path of the root of rank root of its walk walk
            (file_facts::walk and file_facts::root), listed files listed before it; from the start when path is "".
        */
        struct walk_mark
        {
            unsigned walk = 0;
            size_t root = 0;
            std::string path;
            size_t listed = 0;
            // The files of the walk walk listed before the mark, which its bound of files counts (max_files).
            size_t walk_listed = 0;
        };
        // A walk that lists only the files after from, each with the walk and the rank of the root that reached it.
        using resumable_walker = std::function<void(const walk_mark& from, const visitor& visit)>;

        corpus_builder(journal& j, workspace& ws, const std::string& session, const std::string& data_key,
            const std::string& journal_key, const effective_policy& policy);

        /*!
            ensures
                - Takes one inventory (see above). writer names the current writer of the
                  pseudonymized texts, "" for any: a document of the corpus whose text another
                  writer pseudonymized is read again. While ready answers false, a document to
                  pseudonymize is set aside unread (pseudonymization), and read at a later
                  inventory.
                - A walk that throws ends the inventory before any document is decided, and no
                  document leaves the corpus for not being listed. Once the walk returned, the
                  documents it no longer lists leave the corpus before any reading (0.11.0). A
                  reader that throws inventory_stopped ends the inventory at that document, the
                  documents decided before it keeping their decision, and the exception reaches
                  the caller. stopped, when given, is asked before each document: true ends the
                  inventory there as a reader that throws inventory_stopped does (0.10.0).
                - A document set aside as the duplicate of a document that left the corpus is read
                  again (0.11.0).
                - A file of the corpus that the workspace cannot remove (held by another process)
                  never ends the inventory: its document leaves the corpus, its file still named
                  by the registry, and each later inventory removes the file once it can, as it
                  removes a file of the corpus that no document names.
                - Each change of a document, its former file removed, its new file written and its
                  entry recorded, runs under the lock set_commit_lock() gives (0.11.0): a reader that
                  takes that lock sees every document whole, while the reading of the files, their
                  checks and their pseudonymization run outside it. The progress set_progress() gives
                  is told after the walk and after each file decided, outside that lock.
        !*/
        counts update(const walker& walk, int64_t now, const reader& read, const pseudonymizer& pseudo,
            const std::string& writer = std::string(), const readiness& ready = readiness(),
            const std::function<bool()>& stopped = std::function<bool()>());
        /*!
            ensures
                - Takes one inventory as update() with a walker does, its listing sealed in the journal as it goes
                  (walk_part_files): an inventory stopped and taken again within walk_resume_seconds under the same
                  digest (walk_digest()) asks walk only for the files after the last one it sealed, or decides
                  from the last count of files decided, its walk done. The documents its listing no longer names
                  leave the corpus once the whole listing is in hand, as for update() with a walker.
                - The facts of the files sealed before a stop are those of their walk: a document changed between
                  the stop and the resumption is read again at the next inventory that walks it.
                - An inventory that ends removes its listing; update() with a walker or a scope removes any listing
                  it finds and seals none.
        !*/
        counts update(const resumable_walker& walk, const std::string& digest, int64_t now, const reader& read,
            const pseudonymizer& pseudo, const std::string& writer = std::string(),
            const readiness& ready = readiness(), const std::function<bool()>& stopped = std::function<bool()>());
        counts update(const inventory_scope& scope, int64_t now, const reader& read, const pseudonymizer& pseudo,
            const std::string& writer = std::string(), const readiness& ready = readiness(),
            const std::function<bool()>& stopped = std::function<bool()>());

        // The policy of the corpus, which its construction fixed: the folders of an account stay apart from it.
        const effective_policy& policy() const { return policy_; }
        /*
            The folders of the account whose documents the next update() reads (with_folders(), D20): its import
            folder decides the provenance of a document, and a document whose provenance changed is read again under
            the pseudonymization of its new one. Called under the lock that update() runs under; policy() keeps the
            policy of the construction, which other threads read.
        */
        void set_folders(const document_folders& folders)
        {
            folders_ = folders;
            folders_set_ = true;
        }
        // The bytes of the workspace the corpus may hold, 0 for the budget of the workspace alone; set from any thread.
        void set_share(long long bytes) { share_ = bytes; }
        long long share() const { return share_; }
        // The lock of the changes of the documents, none by default, and the progress of an update (0.11.0); set before
        // any update().
        void set_commit_lock(std::mutex* m) { commit_ = m; }
        // The seconds a document stays unread after its last change, set aside as "recent" meanwhile (0.14.0); 0 by
        // default, settle_seconds in the service. A date more than that many seconds ahead of now never counts.
        void set_settle(int64_t seconds) { settle_ = seconds > 0 ? seconds : 0; }
        /*
            The similarity from which a document read is a near duplicate of a document of the corpus (0.15.0); 0 by
            default, which sets no document aside for it and reads again those an earlier inventory set aside so;
            near_duplicate_similarity in the service.
        */
        void set_near_duplicates(double similarity) { near_ = similarity > 0 ? std::min(similarity, 1.0) : 0; }
        // The files of a part of the listing of a resumable update() (0.15.0), walk_part_files by default.
        void set_walk_part(size_t files) { part_files_ = files > 0 ? files : 1; }
        void set_progress(progress p) { progress_ = std::move(p); }

        // The entries of the documents the session considered, unsealed.
        std::vector<document_entry> entries();

        // The workspace paths of the documents of the corpus.
        std::vector<std::string> corpus_files();
        // Those of the documents of the corpus in one of the languages given, or whose language is unknown.
        std::vector<std::string> corpus_files(const std::vector<std::string>& languages);

        std::string document_id(const std::string& path) const;
        std::string corpus_path(const std::string& id) const;

    private:
        counts run(const resumable_walker& walk, const std::string& digest, int64_t now, const reader& read,
            const pseudonymizer& pseudo, const std::string& writer, const readiness& ready,
            const std::function<bool()>& stopped);
        // The parts of a listing, sealed with the session, the number of the part and the random name of the listing
        // (none for its state, part 0) as associated data, so that no part of another listing opens in its place.
        std::string seal_walk(long long part, const std::string& listing, const std::string& text) const;
        bool open_walk(long long part, const std::string& listing, const std::string& sealed, std::string& text) const;
        std::string seal_entry(const std::string& id, const document_entry& e) const;
        bool open_entry(const std::string& id, const std::string& sealed, document_entry& e) const;
        void record(const std::string& id, const document_entry& e, int64_t now);
        void drop(const std::string& id, bool in_corpus);

        journal& j_;
        workspace& ws_;
        std::string session_;
        std::string data_key_;
        std::string entry_key_;
        std::string id_key_;
        std::string walk_key_;
        // The policy that update() follows: the one of the construction with the folders of the account, once set.
        effective_policy walked_policy() const { return folders_set_ ? with_folders(policy_, folders_) : policy_; }

        effective_policy policy_;
        document_folders folders_;
        bool folders_set_ = false;
        std::atomic<long long> share_{0};
        std::mutex* commit_ = nullptr;
        progress progress_;
        int64_t settle_ = 0;
        double near_ = 0;
        size_t part_files_ = walk_part_files;
    };

    // The documents of a sealed corpus file, as read_document_corpus() gives them.
    std::vector<std::string> corpus_documents(const std::string& data_key, const std::string& session,
        const std::string& id, const std::string& sealed);
}
}

#endif // ALBIREO_TRAINING_CORE_CORPUS_H_
