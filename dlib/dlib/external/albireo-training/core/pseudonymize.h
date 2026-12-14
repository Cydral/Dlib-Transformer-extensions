// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_PSEUDONYMIZE_H_
#define ALBIREO_TRAINING_CORE_PSEUDONYMIZE_H_

#include <chrono>
#include <cstddef>
#include <string>
#include <vector>

#include "../../albireo/host/pseudonyms.h"
#include "corpus.h"
#include "journal.h"
#include "policy.h"

/*
    The pseudonymization of the corpus by the fictive values of Pseudalis, version 1.1.0 or later
    (section 6, step 4): each personal value of a text takes a plausible fictive value of the same
    type, language and form, drawn under the key of a training corpus that Pseudalis makes for the
    session and keeps protected by DPAPI. A value so takes the same fictive value in every document
    of the session, and nothing, in Pseudalis or here, gives the original back: no table, no
    substitute and no value is kept. The deletion of the corpus with the purge of the session
    destroys its key.

    Pseudalis is found and checked as Albireo finds it (albireo::pseudalis_client): the data folder
    that its installer recorded, its local authority, its folders, authority and settings owned by
    SYSTEM or the administrators, and the certificate of its server checked against that authority
    on 127.0.0.1. The corpora answer to the administration token of the data folder (admin.token),
    which must be owned so too, from a program of this computer, under the Windows account that made
    them: the service, which alone reads the token and alone talks to Pseudalis. The confined
    processes never reach it.
*/

namespace albireo
{
namespace training
{

    struct fictive_settings
    {
        std::vector<std::string> languages;   // among fr, en, de, es and it, each once: the first gives the
                                              // country of a place, a telephone or an address that tells none
        long long date_shift_days = 180;      // bound of the shift of the dates of a document, 7 to 3650
        bool keep_city = true;                // the cities of 50,000 inhabitants or more kept with their
                                              // postal code, every other place replaced
        json to_json() const;
    };

    /*!
        ensures
            - Returns the settings of the corpus of a session under policy: the languages that the
              policy allows and Pseudalis writes (the five when the policy names none), primary
              first when it is one of them, then in the order of the policy; "en" alone when none
              is left. The bound of the shift and the cities come from the policy.
    !*/
    fictive_settings fictive_settings_for(const effective_policy& policy, const std::string& primary);

    // The language of the computer, ISO 639-1 in lower case, "" when unknown.
    std::string computer_language();

    class pseudalis_corpora
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The training corpora of Pseudalis (/v1/corpus), reached as described above.
                Each result names its failure by a code:
                    not_installed, no_authority, unprotected   Pseudalis not found or not trusted,
                                                               as albireo::pseudalis_client says
                    no_token        its administration token missing, too short or not owned by
                                    SYSTEM or the administrators
                    outdated        no corpus interface: a version of Pseudalis before 1.1.0
                    busy            Pseudalis busy with files beyond the wait given
                    unknown         a corpus Pseudalis does not know
                    deleted         a corpus whose key is gone
                    caller          a corpus made by another Windows account
                    refused         a request Pseudalis refused (its settings, its texts, its size)
                    cancelled       the request stopped by its cancellation or the stop of the service
                    failed          anything else: no answer, an answer out of its schema
                The administration token is read for each request and sent to the server checked
                above alone; the copies the component holds are erased after the request.
        !*/
    public:
        struct text
        {
            std::string ref;        // sent back with its result
            std::string text;       // replaced by its writing with fictive values
            std::string document;   // the document whose dates move together
        };

        struct result
        {
            bool ok = false;
            int status = 0;         // the HTTP status, 0 when no answer came
            bool sent = false;      // a request may have reached Pseudalis
            std::string code;       // "" when ok
            std::string error;
        };

        // busy_wait_seconds: how long a request waits for Pseudalis busy with files.
        explicit pseudalis_corpora(int busy_wait_seconds = 120);

        /*!
            ensures
                - Makes a corpus with settings and gives its identifier in id (32 hexadecimal digits).
        !*/
        result create(const fictive_settings& settings, std::string& id, cancellable* cancel = nullptr);

        /*!
            requires
                - 1 <= texts.size() <= 256, and the texts hold 4 MiB at most
            ensures
                - Writes texts with the fictive values of corpus id, in one batch: each text takes
                  its writing in place, in the order given.
                - Leaves texts as they were on failure.
        !*/
        result write(const std::string& id, std::vector<text>& texts, cancellable* cancel = nullptr);

        /*!
            ensures
                - Deletes corpus id, whose key Pseudalis overwrites and removes.
                - ok also when Pseudalis knows the corpus no more (code "unknown"): nothing is left.
        !*/
        result remove(const std::string& id, cancellable* cancel = nullptr);

        struct corpus_entry
        {
            std::string id;
            std::string caller;
            bool deleted = false;
        };

        // The corpora Pseudalis holds, with their callers (GET /v1/corpora).
        result list(std::vector<corpus_entry>& corpora, cancellable* cancel = nullptr);

        // {"found", "code", "reason"}: whether Pseudalis is found, trusted and holds its token.
        json status();

        /*!
            Reserved for the tests. No setting and no route reaches it.
            ensures
                - Sends the requests to origin ("http://127.0.0.1:port"), where a test server
                  answers as Pseudalis, with token as the administration token; an empty origin
                  gives them back to Pseudalis.
        !*/
        static void endpoint_for_tests(const std::string& origin, const std::string& token);

    private:
        struct endpoint
        {
            std::string origin;
            std::string ca;
            std::string token_path;
        };
        bool locate(endpoint& e, std::string& code, std::string& error);
        result send(const std::string& method, const std::string& path, const json* body, cancellable* cancel,
            json& answer);

        int busy_wait_seconds_;
    };

    class fictive_pseudonymizer
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The pseudonymization of the corpus of one session by the fictive values of
                Pseudalis. The corpus of Pseudalis of the session is made with the first text
                under settings, and its identifier kept in the journal (pseudalis.corpus.<session>),
                so that every document of the session, in this inventory or a later one, draws its
                values under one key. A text goes in pieces of piece_bytes or so (pieces()), cut
                between two records or two sentences, a piece per request with the identifier of its
                document, so that the dates of a document move together and no request waits too
                long for its answer.

                A corpus that Pseudalis no longer knows (deleted, made by another account, its key
                gone) is made again: writer() changes, and the corpus builder reads again the
                documents the former corpus wrote, so that a value keeps one fictive value in the
                whole corpus. A Pseudalis absent, too old, busy or failing leaves the text as it
                was: the corpus builder then sets the document aside and reads it again later, and
                the documents that follow are set aside unread for pause_seconds (readiness()), so
                that an inventory neither waits for Pseudalis nor reads its documents for nothing.

                Each creation of a corpus runs under an intent of the journal (create_corpus), done
                once the journal names the corpus, so that a corpus Pseudalis made without the
                journal hearing of it (a request cut, a service stopped) is found and deleted by
                replay_corpus_deletions(). A session whose corpus forget_corpus() deleted makes no
                corpus any more.
        !*/
    public:
        fictive_pseudonymizer(pseudalis_corpora& corpora, journal& j, const std::string& session,
            const fictive_settings& settings, cancellable* cancel = nullptr, size_t piece_bytes = size_t(256) << 10);

        // What the corpus builder calls, and what it asks before it reads a document to pseudonymize.
        corpus_builder::pseudonymizer function();
        corpus_builder::readiness readiness();

        // Whether a text may go to Pseudalis now: false while the pause after a failure lasts.
        bool ready() const { return !paused_ || std::chrono::steady_clock::now() >= paused_until_; }

        // The writer of the corpus of the session ("pseudalis:" and the identifier of its corpus), "" before its
        // first text.
        std::string writer();

        // The code of the last failure (pseudalis_corpora, or "purged" for a session forget_corpus() purged), ""
        // after a success.
        const std::string& last_code() const { return last_code_; }

        // How long the documents are set aside at once after Pseudalis failed (900 s by default, 0 for never); a
        // pause under way ends.
        void set_pause_seconds(int seconds)
        {
            pause_seconds_ = seconds;
            paused_ = false;
        }

        /*!
            ensures
                - Returns the pieces of text, which joined give text back. A cut falls at the end of a
                  paragraph, else of a line that closes a sentence or a clause, of a record of a table
                  (a line with a tab, a semicolon or a bar) on which no value goes on to the next line,
                  of such a line (no number, name in capitals, name after an initial, a civility or a
                  particle, address after the abbreviation or a word of a street goes on), of any record,
                  of any line; within piece_bytes, else within four times as much,
                  the rest of the text whole when it fits. Without a line feed there, a cut falls after
                  an element of data on one line ("}," or "]," outside a string), at a space between two
                  words of lower case letters, at a space not between two digits, and at the end of a
                  character only when four times piece_bytes hold none of them.
        !*/
        static std::vector<std::string> pieces(const std::string& text, size_t piece_bytes);

    private:
        // The end of each piece of pieces().
        static std::vector<size_t> piece_ends(const std::string& text, size_t piece_bytes);
        bool pseudonymize(std::string& text, const std::string& document, std::string& writer);
        bool corpus(std::string& id, bool again);

        pseudalis_corpora& corpora_;
        journal& j_;
        std::string session_;
        fictive_settings settings_;
        cancellable* cancel_;
        size_t piece_bytes_;
        std::string last_code_;
        int pause_seconds_ = 900;
        bool paused_ = false;
        std::chrono::steady_clock::time_point paused_until_;
    };

    /*!
        ensures
            - Deletes the corpus of Pseudalis of session under an intent of the journal
              (forget_corpus) that stays pending while Pseudalis cannot delete it, so that
              replay_corpus_deletions() takes it up again; the name of the corpus leaves the
              journal at once, and a mark of the purge takes its place, so that no text of the
              session reaches a corpus any more and no pseudonymizer of the session makes one.
            - Returns true once the corpus is deleted, or when the session has none; false while a
              deletion waits for Pseudalis or a creation of the session runs or lost its answer.
    !*/
    bool forget_corpus(journal& j, pseudalis_corpora& corpora, const std::string& session,
        cancellable* cancel = nullptr);

    /*!
        ensures
            - Allows again a corpus to session, which the student joins again once the work of its
              former subscription has stopped: forget_corpus() forbade it.
    !*/
    void allow_corpus(journal& j, const std::string& session);

    /*!
        ensures
            - Takes up the deletions left pending, and the creations of corpora left pending for
              orphan_seconds or more: the corpora of the caller albireo-training that the journal
              names nowhere are then deleted. One journal of the component per Windows account
              holds the corpora of that account: the corpora of another journal under the same
              account would be deleted.
            - Returns the number of intents still pending.
    !*/
    size_t replay_corpus_deletions(journal& j, pseudalis_corpora& corpora, cancellable* cancel = nullptr,
        long long orphan_seconds = 600);

    /*!
        ensures
            - For the uninstallation: deletes the corpus of every session the journal names
              (forget_corpus()), then every corpus of the caller albireo-training that Pseudalis
              still holds.
            - Returns the number of corpora left, whose deletion waits for Pseudalis.
    !*/
    size_t forget_every_corpus(journal& j, pseudalis_corpora& corpora, cancellable* cancel = nullptr);

}
}

#endif // ALBIREO_TRAINING_CORE_PSEUDONYMIZE_H_
