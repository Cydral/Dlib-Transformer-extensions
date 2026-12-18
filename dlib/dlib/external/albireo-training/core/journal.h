// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_JOURNAL_H_
#define ALBIREO_TRAINING_CORE_JOURNAL_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "../../albireo/common/json.h"

namespace dlib { class database; }

namespace albireo
{
namespace training
{

    struct intent
    {
        long long id = 0;
        std::string kind;       // subscribe, unsubscribe, purge, dissolve, role...
        std::string session;
        json payload;
        long long created = 0;
    };

    struct file_entry
    {
        long long id = 0;
        std::string session;
        std::string path;       // relative to the workspace, '/' separated
        std::string temp;       // the name it is written under before its rename
        long long planned = 0;  // bytes reserved before the writing
        long long size = 0;     // bytes once complete
        std::string sha256;
        bool complete = false;
    };

    struct outgoing
    {
        long long id = 0;
        std::string session;
        std::string kind;
        std::string blob;       // the sealed message, as the relay receives it
        long long created = 0;
    };

    struct document_record
    {
        std::string session;
        std::string id;         // keyed hash of the path, hexadecimal
        std::string entry;      // sealed description: path, size, date, decision and reason
        bool used = false;      // the document is in the corpus of the session
        long long updated = 0;
    };

    // The days an intent done stays in the journal: a short history of the transitions, the table kept short.
    const long long intent_days = 30;

    // An event of the roles the journal keeps (add_events()): its number, its time in seconds since 1970, and its
    // words, which begin with the role that tells them ("master: ", "student: "), the service otherwise.
    struct journal_event
    {
        long long id = 0;
        long long at = 0;
        std::string text;
    };

    // The events the journal keeps at most (0.10.0): the oldest go first.
    const long long events_kept = 10000;

    /*
        The version of the tables of the journal this program writes (PRAGMA user_version of training.db); a
        journal written before the versions counts as version 1. Version 2: the index of the intents done, the
        pages freed by a purge given back to the disk (auto_vacuum incremental). The events of the roles (0.10.0)
        take a table that a journal of version 2 receives when it opens, which a former program leaves alone, and so
        do the listings of the inventories under way (0.15.0).
    */
    const int journal_version = 2;
    // The migrations of the journal kept in the folder migration beside it, the last ones.
    const int migrations_kept = 3;

    /*
        Brings the journal at path to journal_version, and returns the report of the migration: from and to, the
        versions; for a migration, folder, the folder of the migration under migration/ beside the journal, which
        holds export.json, every row of every table of the former journal with its columns (blobs in base64), the
        former file (backup) and report.json; tables, for each table, the rows read, written and refused and the
        columns dropped and added; notes, what could not be kept; partial, whether rows of a table of this version
        could not be read, what remained readable being kept. Each row read goes to the export and at once to the
        new file, which takes the tables of this version, by the names of their columns: a column the new tables
        lack is dropped, a column they add takes its default, a table they lack is dropped, a row they refuse (a
        constraint, the type of a column, a column without default) is counted, a table or a row that cannot be
        read is said, and what remains readable is kept; any other failure to write the new file throws. It takes
        the place of the former file in one rename, once whole: a migration cut short leaves the former file as it
        was, and runs again. One migration of a journal runs at a time, under a lock beside it (<journal>.lock):
        a second one throws at once. The folder of a migration whose program ended before its report goes at the
        next call. The folder, the export, the former file and the reports are written for SYSTEM and the
        administrators alone (mode 0600 and 0700 elsewhere). The last migrations_kept folders stay. Nothing to do
        for a journal of this version or a missing file; a journal of a later version is refused (throws).
    */
    json migrate_journal(const std::string& path);

    /*
        Removes the export and the former file of the migrations of the journal at path made before the time given
        (seconds since 1970), their reports staying: the copies of the rows of a migration outlive no purge, nor
        the days the new version takes to prove itself (migration_copy_days). Returns the files it could not
        remove, which a later call removes.
    */
    size_t retire_migration_copies(const std::string& path, long long before);
    const long long migration_copy_days = 7;

    class journal
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The database of the state of the component (training.db, SQLite):
                    - the intents: a transition writes its intent before its effects and marks it
                      done after them, so that the program, started again after a power loss,
                      replays what an intent left unfinished. The corpora of Pseudalis use them
                      alone (create_corpus, forget_corpus, core/pseudonymize.cpp); the roles keep
                      their transitions in the record of the host and in their checkpoints;
                    - the registry of the files the component produces, each entered before it
                      exists, which the purge walks: the disk itself is never walked;
                    - a table of messages to send (enqueue(), outbox(), acknowledge()), which no
                      role writes: the runners keep what they send in their checkpoints;
                    - named values: the role, the session, the frozen policy and its fingerprint;
                    - the documents a session considered, each under a keyed hash of its path with
                      its description sealed, which the Data tab shows and the purge erases.

                Every function locks the database for its duration. A failure throws the error
                of SQLite.
        !*/
    public:
        explicit journal(const std::string& path);
        ~journal();
        journal(const journal&) = delete;
        journal& operator=(const journal&) = delete;

        long long begin(const std::string& kind, const std::string& session, const json& payload);
        // Marks an intent done; the intents done before intent_days go with it, so that the table stays short.
        void finish(long long id);
        std::vector<intent> pending();
        // Removes the intents done before the time given (seconds since 1970); those pending stay.
        void prune(long long before);
        // The intents the journal holds, done or pending.
        long long intents_held();

        void put(const std::string& name, const std::string& value);
        bool get(const std::string& name, std::string& value);
        void erase(const std::string& name);
        // Removes every named value whose name starts with prefix.
        void erase_prefix(const std::string& prefix);
        // The named values whose name starts with prefix, as (name, value) pairs in the order of their names.
        std::vector<std::pair<std::string, std::string>> values(const std::string& prefix);

        /*
            Enters a file before it exists, with the size and the SHA-256 it is planned to have when known, which
            tell a file a crash left under its final name before its completion; throws when the path is entered
            already. With a budget of 0 bytes or more, the entry is made only when the bytes of the registry with
            the planned ones stay within it, checked under the same lock (0.10.0): -1 otherwise, so that two writings
            at once never pass the budget together.
        */
        long long enter_file(const std::string& session, const std::string& path, const std::string& temp,
            long long planned, const std::string& sha256 = std::string(), long long budget = -1);
        void complete_file(long long id, long long size, const std::string& sha256);
        void forget_file(long long id);
        std::vector<file_entry> files(const std::string& session = std::string());
        // The bytes of the files of one area: the size of a complete file, the planned one of a file being written.
        long long area_bytes(const std::string& session);
        bool find_file(const std::string& path, file_entry& entry);
        // The bytes the registry holds: for each file, the larger of its reservation and its size, kept as the
        // registry changes (0.10.0).
        long long registered_bytes();

        long long enqueue(const std::string& session, const std::string& kind, const std::string& blob);
        std::vector<outgoing> outbox();
        void acknowledge(long long id);

        void put_document(const document_record& d);
        std::vector<document_record> documents(const std::string& session);
        // Whether the corpus of session holds a document in use, read without its entries (0.11.0).
        bool holds_documents(const std::string& session);
        void forget_document(const std::string& session, const std::string& id);
        // Removes the documents of session, the listing of its inventory under way and the slice its corpus feeds.
        void erase_documents(const std::string& session);

        /*
            The listing of the inventory under way of a session (0.15.0), which its corpus seals: part 0 its state,
            the next parts its files in the order of the walk. put_walk() writes parts, and erase_walk() the parts
            from part on, in one transaction each, so that a stop leaves the listing as it was before or after them.
        */
        void put_walk(const std::string& session, const std::vector<std::pair<long long, std::string>>& parts);
        std::vector<std::pair<long long, std::string>> walk_parts(const std::string& session);
        // One part, read alone (false when the listing holds none such), and the count of the parts.
        bool walk_part(const std::string& session, long long part, std::string& data);
        long long walk_part_count(const std::string& session);
        void erase_walk(const std::string& session, long long from_part = 0);

        /*
            The events of the roles (0.10.0), which the window lists page by page. add_events() writes events, each
            a time and its words, in one transaction with the removal of the oldest beyond keep; events() gives count
            events at most, the newest first, among those numbered below before (0: from the newest), of one role
            ("master", "student", "service", or "" for all) and holding words ("" for all), the case of the letters of
            ASCII and of Latin-1 aside, the letters of the five languages of the window; count_events()
            counts the events of such a choice; clear_events() removes them all, their numbers never given again.
        */
        void add_events(const std::vector<std::pair<long long, std::string>>& events, long long keep);
        std::vector<journal_event> events(long long before, size_t count, const std::string& role,
            const std::string& words);
        long long count_events(const std::string& role, const std::string& words);
        void clear_events();

        // Runs f in one transaction: either every change of f is kept, or none; a transaction f runs is part of it.
        void transaction(const std::function<void()>& f);

        // Gives the pages that purges freed back to the disk.
        void compact();

        const std::string& path() const { return path_; }
        // What migrate_journal() reported when this object opened the journal.
        const json& migration() const { return migration_; }

    private:
        std::string path_;
        json migration_;
        std::unique_ptr<dlib::database> db_;
        std::recursive_mutex m_;
        int transaction_depth_ = 0;     // under m_: the transactions open within one another
        long long registered_total_ = -1;   // under m_: registered_bytes() as kept, -1 to read it again (0.10.0)
        long long held_by(long long id);
    };

}
}

#endif // ALBIREO_TRAINING_CORE_JOURNAL_H_
