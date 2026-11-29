// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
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

    class journal
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The database of the state of the component (training.db, SQLite):
                    - the intents: a transition writes its intent before its effects and marks it
                      done after them, so that the program, started again after a power loss,
                      replays what an intent left unfinished; every step of a transition can be
                      replayed and reaches the same state;
                    - the registry of the files the component produces, each entered before it
                      exists, which the purge walks: the disk itself is never walked;
                    - the messages to send, kept until the relay acknowledges them, a purge
                      included, so that an unsubscription or a dissolution reaches its recipients;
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
        void finish(long long id);
        std::vector<intent> pending();

        void put(const std::string& name, const std::string& value);
        bool get(const std::string& name, std::string& value);
        void erase(const std::string& name);
        // Removes every named value whose name starts with prefix.
        void erase_prefix(const std::string& prefix);
        // The named values whose name starts with prefix, as (name, value) pairs in the order of their names.
        std::vector<std::pair<std::string, std::string>> values(const std::string& prefix);

        // Enters a file before it exists; throws when the path is entered already.
        long long enter_file(const std::string& session, const std::string& path, const std::string& temp,
            long long planned);
        void complete_file(long long id, long long size, const std::string& sha256);
        void forget_file(long long id);
        std::vector<file_entry> files(const std::string& session = std::string());
        bool find_file(const std::string& path, file_entry& entry);
        // The bytes the registry holds: for each file, the larger of its reservation and its size.
        long long registered_bytes();

        long long enqueue(const std::string& session, const std::string& kind, const std::string& blob);
        std::vector<outgoing> outbox();
        void acknowledge(long long id);

        // Runs f in one transaction: either every change of f is kept, or none.
        void put_document(const document_record& d);
        bool find_document(const std::string& session, const std::string& id, document_record& d);
        std::vector<document_record> documents(const std::string& session);
        void forget_document(const std::string& session, const std::string& id);
        void erase_documents(const std::string& session);

        void transaction(const std::function<void()>& f);

        const std::string& path() const { return path_; }

    private:
        std::string path_;
        std::unique_ptr<dlib::database> db_;
        std::recursive_mutex m_;
    };

}
}

#endif // ALBIREO_TRAINING_CORE_JOURNAL_H_
