// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_STUDENT_GENERATION_H_
#define ALBIREO_TRAINING_CORE_STUDENT_GENERATION_H_

#include <algorithm>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "distillation.h"
#include "policy.h"
#include "student_corpus.h"

/*
    The dialogues a student writes for a distillation whose teachers its master lists (D25). The master
    carries neither teacher nor dialogue: it sends each member, sealed for it, the models of Albireo it may
    write with and their weights, or the one it assigned the member, and the member writes, with the generative
    models of the Albireo of its own computer, the dialogues its description asks of each teacher it receives:
    the questions of identity and of principles of the Cygnus models and the topics of the list of the component
    (core/distillation.h), never a document of the computer, so that its updates tell nothing of the computer and
    go as on the data of a master, exact, with their losses and their curvature. The dialogues stay on the
    computer, sealed in the area of the session, which its purge erases.
*/

namespace albireo
{
namespace training
{
    /*
        The generative models of the Albireo of this computer as teachers (training_host gives those of the service):
        prepare() checks that Albireo answers and that its catalog holds the model, under a license the policy does not
        refuse (refused_license()) and within the room of the volume of its models, downloads it when Albireo does not
        hold it yet and makes it the model that answers once the protection lets the computer compute, while stop()
        stays false; ask() puts one question to the model prepared (teacher_function), stop() ending its attempts;
        release() gives Albireo back the model it served before, and is called after each prepare(), whatever it
        returned. One generation at a time runs on a computer, that of its master included.
    */
    struct teacher_services
    {
        struct preparation
        {
            std::string reason;          // empty when the teacher answers, else one of teacher_unavailable_reasons()
            std::string detail;          // what failed, naming no model, for the events of this computer
            std::string name, publisher, license;   // of the entry of the catalog, for the window of this computer
        };
        std::function<preparation(const std::string& model, const local_policy& policy,
            const std::function<bool()>& stop)> prepare;
        std::function<teacher_answer(const std::string& model, const std::string& instructions,
            const std::string& question, long long max_tokens, double temperature, unsigned long seed,
            const std::function<bool()>& stop)> ask;
        /*
            Optional (0.17.0): the probabilities the model prepared gives an answer after its instructions and the
            turns before it (teacher_scoring), stop() ending its attempts; error "unavailable" when Albireo gives
            none. Empty: no probabilities.
        */
        std::function<teacher_scores(const std::string& model, const std::string& instructions,
            const std::vector<dialogue_turn>& turns, const std::string& answer,
            const std::function<bool()>& stop)> score;
        std::function<void()> release;
        /*
            Optional: allowed() tells whether the protection of the computer lets it compute now, a generation
            asking nothing while it does not; present() whether the computer holds an Albireo, a computer without
            one joining no such session; forget() tells that the subscription of this computer ended, the teachers
            it had Albireo download then leaving it. Empty: always allowed, present, nothing to remove.
        */
        std::function<bool()> allowed, present;
        std::function<void()> forget;
    };

    class student_generation
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The generation of the dialogues of one subscription, on a thread of its own. It follows the
                teacher the engine gives (set_teacher()), and writes with each teacher it receives the
                dialogues of settings, in its languages, into the store of the corpus (dialogues()), by batches
                named by the tag of the teacher; the dialogues written beforehand of those languages are
                written once. The revision of the corpus grows at the first batch, then each time the dialogues
                held grow by a quarter, and when a teacher ends, so that the worker is fed again that often
                only. A teacher that changes stops the generation under way at its next question, and clears
                what the former one was, the state of the generation naming the teacher it tells of
                (snapshot()). A teacher that cannot serve is tried again after ten minutes when Albireo does
                not answer, another generation holds it or the generation failed, twice longer each time up to
                six hours, an attempt that wrote dialogues bringing the wait back to ten minutes; it is tried
                again once the teacher changes, or after an hour, when the policy, the license, the catalog or
                the room refuses it. An error the generation could not handle, which an event tells, ends it
                for ten minutes, or until the teacher changes. The events name the teacher of the session,
                never its model. The generation asks nothing while the protection of the computer does not let
                it compute, puts again the question a pause cut short, and gives the teacher back to Albireo
                when the pause lasts two minutes, preparing it again afterwards. It writes within the room of
                the workspace that room() gives, beyond what the checkpoints of the engine need, and stops on
                "space" when a teacher would not fit.
        !*/
    public:
        // The texts of the documents of the computer and the keys of their documents, or without texts whether they
        // are known (student_corpus::passages()).
        typedef std::function<bool(std::vector<std::string>* texts, std::vector<std::string>* sources)>
            passage_reader;

        /*
            requires
                - corpus->dialogues() is not null (a session whose students write their dialogues), and
                  settings come from the description of the session.
            ensures
                - policy() gives the local policy the subscription keeps, event() receives what the log of the
                  computer keeps, clock() the time in seconds since 1970, and room() the bytes the dialogues may
                  still take in the workspace (empty: no bound).
                - When settings.documents (D30), passages() gives the texts of the documents of the computer the
                  examples are written on and the keys of their documents, as the corpus gives them
                  (student_corpus::passages()), or without texts tells whether they are known, false while
                  they are not; the generation of a teacher asks a minute at a time until they are, prepares
                  the teacher, then reads them, and gives the teacher back for a minute when they cannot be
                  read then. Each batch goes through student_corpus::add_dialogues() with the keys of the
                  documents its dialogues stand on: a batch refused there ends the writing of the teacher,
                  which starts again on the documents as they are, and documents_changed() has a teacher whose
                  writing ended write again what the corpus dropped.
        */
        student_generation(const teacher_services& services, std::shared_ptr<student_corpus> corpus,
            const std::string& session, const distillation_settings& settings, std::function<local_policy()> policy,
            std::function<void(const std::string&)> event, std::function<long long()> clock,
            std::function<long long()> room = std::function<long long()>(),
            passage_reader passages = passage_reader());
        ~student_generation();
        student_generation(const student_generation&) = delete;
        student_generation& operator=(const student_generation&) = delete;

        void start();
        // Ends the thread once the question under way is answered, the teacher released.
        void stop();
        /*
            The model of the teacher the engine gives, empty before the master tells. A new one clears the name, the
            publisher and the license of the former one in snapshot(), whose state goes on telling of the teacher it
            names (state::teacher) until the generation takes the new one.
        */
        void set_teacher(const std::string& model);
        // The corpus dropped dialogues written on documents that left it or changed (D30): the teacher writes again.
        void documents_changed();
        /*
            The documents of the corpus after an inventory (0.10.0): base, how many it held at the first inventory
            of the subscription, and used, how many it holds now. A session whose students write on their documents
            (settings.documents) has its count of dialogues grow with the documents added, used / base times the
            count of the session, eight times at most and within the room of the workspace: the teacher writes on
            the new documents as well.
        */
        void set_documents(long long base, long long used);

        struct state
        {
            std::string teacher;                    // the model the state tells of, empty before the first one
            std::string state;                      // "", "generating", "ready" or "unavailable"
            std::string reason;                     // of an unavailable teacher (teacher_unavailable_reasons())
            long long dialogues = 0;                // written by the teachers for the session, all teachers
            long long target = 0;                   // to write with the teacher of the moment
            std::string name, publisher, license;   // of the teacher, as the catalog of this Albireo gives them
        };
        state snapshot() const;

        /*
            What a dialogue takes in the workspace at most, by the bound of an answer: its question, with its passage
            when the students write on their documents (D30), and its answer; a text of a foundation, after its
            passage, takes the length of the passage when its bound is shorter, and a pair of preference kept beside a
            dialogue (D18) takes as much again. The probabilities of the teacher (0.17.0) take eight bytes of base64 a
            token of its answers, those of the two answers of a conversation within the bound of one, and their marks.
        */
        static long long dialogue_bytes(const distillation_settings& settings)
        {
            const long long bound = settings.texts ? std::max(settings.max_answer_tokens, settings.passage_chars / 2) :
                settings.max_answer_tokens;
            // The room a teacher writes an answer in (0.9.0): twice its bound, but in a session of adapters.
            const long long answer = settings.bounded_answers ? bound : std::min<long long>(8192, 2 * bound);
            const long long one = 4 * answer + 4096 + (settings.documents ? settings.passage_chars : 0);
            const long long scores = settings.probabilities ? 8 * answer + 32 : 0;
            return (settings.preferences ? 2 * one + 4 * answer : one) + scores;
        }

    private:
        void run();
        /*
            Waits seconds at most (forever when negative), or until the teacher changes, the documents change after
            since, a revision of documents_changed() (the one at the call by default), or the object stops; false
            when it stops.
        */
        bool pause(long long seconds, const std::string& model);
        bool pause(long long seconds, const std::string& model, unsigned long since);
        /*
            Waits while the protection does not let the computer compute; held tells whether the teacher is
            prepared, and goes back to Albireo after two minutes of waiting (held turns false). False when the
            teacher changes or the object stops meanwhile.
        */
        bool wait_allowed(const std::string& model, bool& held);
        void set_state(const std::string& state, const std::string& reason);
        void refresh(bool ended);

        teacher_services services_;
        std::shared_ptr<student_corpus> corpus_;
        std::string session_;
        distillation_settings settings_;
        std::function<local_policy()> policy_;
        std::function<void(const std::string&)> event_;
        std::function<long long()> clock_;
        std::function<long long()> room_;
        passage_reader passages_;
        unsigned long documents_revision_ = 0;  // under m_, grown by documents_changed()
        long long documents_base_ = 0, documents_used_ = 0;   // under m_ (set_documents())
        // The count of dialogues to write with each teacher (set_documents()); the caller holds m_.
        long long target_locked() const;
        long long backoff_ = 600;           // the next wait of a teacher that failed, thread alone
        bool held_ = false;                 // a teacher prepared and not released yet, thread alone
        std::thread thread_;
        mutable std::mutex m_;
        std::condition_variable cv_;
        bool stop_ = false;
        std::string teacher_;               // under m_
        state state_;                       // under m_
        long long fed_ = 0;                 // the dialogues held when the revision last grew, thread alone
    };
}
}

#endif // ALBIREO_TRAINING_CORE_STUDENT_GENERATION_H_
