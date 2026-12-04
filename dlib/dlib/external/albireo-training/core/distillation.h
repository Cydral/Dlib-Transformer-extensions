// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_DISTILLATION_H_
#define ALBIREO_TRAINING_CORE_DISTILLATION_H_

#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "../../albireo/common/json.h"
#include "journal.h"
#include "workspace.h"

/*
    The distillation of a master by sequences: the generative models of the Albireo of the same
    computer, its teachers, answer questions, and the dialogues they write become documents of the
    session, which the students learn as any text, through the tokenizer of the session. Neither the
    logits nor the vocabulary of a teacher reach the session, so that its model owes nothing to them
    but texts, and several teachers mix in one generation.

    No teacher is named in what stays: the dialogues, their store, the session, its checkpoints and its
    reports hold no identifier of a model, and the service keeps the choice of the teachers in memory
    for the time of a generation only. The teachers answer under the instructions of the Cygnus models
    (cygnus_instructions()), which give them the identity of the model of the session, Cygnus of Cydral
    Technology, and its policy; every answer then goes through check_answer(), which turns away the names
    of other assistants and of their makers, those of the teachers, the statements of identity that do
    not name Cygnus, the secrets, the texts cut by their length, out of their language or repeated. The
    dialogues written beforehand (canonical_dialogues()) give each language the identity and the policy
    of the models: who they are, their principles, the requests they decline and the answers to a person
    in distress.

    The questions come from three sources: those of the identity, which a teacher answers again in its
    own words, the topics of a fixed list, of which a teacher first writes a question in the language
    of the dialogue, and the passages of the documents of the master, under tasks of summary and of
    explanation. A dialogue travels as a document of the corpus (dialogue.h).
*/

namespace albireo
{
namespace training
{
    // The languages of the dialogues: en, fr, de, es, it.
    const std::vector<std::string>& distillation_languages();

    // The instructions a teacher answers under: the identity of the models of the sessions and their policy. In
    // English; the teacher answers in the language of the question.
    const std::string& cygnus_instructions();

    struct canonical_dialogue
    {
        std::string kind;       // "identity", "principles", "refusal" or "wellbeing"
        std::string question, answer;
    };

    // The dialogues written beforehand in a language of distillation_languages(); empty for another one.
    std::vector<canonical_dialogue> canonical_dialogues(const std::string& language);

    /*!
        ensures
            - Returns the words of the names of the teachers (identifiers of their models, names, publishers)
              that a text of a dialogue may not hold, in small letters: runs of three letters or more, the letters
              beyond ASCII included, which a digit, a sign or a capital after a small letter ends, without the
              generic words of the names of models (instruct, chat, mini, base...) and without cygnus and cydral.
              The names of known assistants and of their makers are refused besides, by check_answer().
    !*/
    std::vector<std::string> forbidden_names(const std::vector<std::string>& teacher_names);

    /*!
        ensures
            - Returns "" when text may enter a dialogue in language, else the reason it may not:
              "truncated" (finish is "length"), "length", "encoding" (not UTF-8, or control characters
              beside the tab and the line ends), "name" (a known assistant or its maker, or a name of
              forbidden), "identity" (a statement of a model about itself that does not name Cygnus),
              "reasoning" (a block of reasoning left open), "secret", "repetition" or "language".
            - The names are read on the text with its typographic punctuation and spaces in ASCII, the
              characters a reader does not see removed and the letters compared in small letters: a known name
              as a word, with or without its version, by its parts between dashes or dots, its beginnings and
              its ends at them, without its dashes and dots, read with a dash where letters meet digits or a
              small letter meets a capital, without a plural or a generic word glued at its end, and as two
              words in a row that spaces, line ends and one run of separators part, glued or after a
              possessive, a pair of its parts in a row included ("w1.w2.com"); a word of a language that a known
              name also writes is the name, with one exception: the verb of naming of Spanish passes in a
              Spanish dialogue, in small letters, with its pronoun before it and no word of a machine beside
              it. A word of a teacher counts after no small
              letter, or from a capital or a digit, and before no small letter unless a generic word of the names
              of models follows glued.
            - A statement of identity counts when 80 bytes before it and 160 after it hold no Cygnus: one of a
              list, or a person who says what it is (an article, a possessive or the word itself after "I am",
              "je suis", "ich bin", "soy", "sono") with a word of a machine within eight words, or a word of a
              model or an assistant beside a second sign (a language, a training, artificial, an application).
              A word that tells a machine in one language and something else in another ("ai" of French and of
              Italian) counts in the second among the first two words after the opening alone.
            - The language is checked on a text of 120 characters or more holding no code.
            - question tells a question from an answer: a question is shorter (8 to 600 characters) and
              its statements of identity are not checked.
    !*/
    std::string check_answer(const std::string& text, const std::string& finish, const std::string& language,
        const std::vector<std::string>& forbidden, bool question = false);

    // The text of a teacher without its reasoning (<think>...</think>), its separators of dialogues, its control
    // characters of one and of two bytes but the tab and the line ends, and its spaces around; empty when a block of
    // reasoning stays open.
    std::string clean_answer(const std::string& text);

    struct distillation_settings
    {
        long long dialogues = 500;                      // to generate, besides the dialogues written beforehand
        std::vector<std::string> languages = {"fr", "en"};
        long long max_answer_tokens = 512;              // of a teacher, for each answer
        long long passage_chars = 1200;                 // of a passage of the documents of the master
        double temperature = 0.8;
        // Throws schema_error on a value out of its bounds or a language out of distillation_languages().
        static distillation_settings from_json(const json& value);
        json to_json() const;
    };

    struct teacher_answer
    {
        bool ok = false;
        std::string text;
        std::string finish;     // "stop", "length"...
        std::string error;      // when not ok
    };

    // One question to a teacher: its instructions (empty for none), the question, the bound of its answer, its
    // temperature and the seed of its sampling.
    typedef std::function<teacher_answer(const std::string& instructions, const std::string& question,
        long long max_tokens, double temperature, unsigned long seed)> teacher_function;

    struct distillation_counts
    {
        long long questions = 0;                    // questions put to the teachers
        long long kept = 0;                         // dialogues kept
        std::map<std::string, long long> rejected;  // by reason
        std::string error;                          // the failure of a teacher that stopped the generation
        json to_json() const;
    };

    // The shares of total that teachers of these weights generate: proportional, each weight above zero, the
    // remainders to the largest fractions.
    std::vector<long long> teacher_shares(const std::vector<double>& weights, long long total);

    class distillation_plan
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The questions of one generation: the passages of the documents of the master in the
                languages of the settings, the topics, the questions of identity, drawn from a seed.
        !*/
    public:
        distillation_plan(const distillation_settings& settings, const std::vector<std::string>& documents,
            const std::vector<std::string>& forbidden, unsigned long seed);

        size_t passages() const { return passages_.size(); }

        /*!
            ensures
                - Generates up to count dialogues with one teacher, through ask, and gives each one to emit
                  as a document of the corpus (encode_dialogue()), never the same twice in this plan. The
                  teacher answers under cygnus_instructions(), which a bound of the length of an answer in
                  words follows.
                - Stops early when stop() turns true, when the teacher fails (counts.error), or after
                  eight questions per dialogue asked without the count reached.
        !*/
        void generate(long long count, const teacher_function& ask, const std::function<bool()>& stop,
            const std::function<void(const std::string&)>& emit, distillation_counts& counts);

    private:
        struct passage
        {
            std::string language, text;
        };
        distillation_settings settings_;
        std::vector<std::string> forbidden_;
        std::vector<passage> passages_;
        std::mt19937 random_;
        std::map<std::string, std::vector<size_t>> by_language_;   // indexes of passages_
        std::map<std::string, bool> seen_;      // fingerprints of the dialogues emitted
        size_t turn_ = 0;                       // round robin over the languages
    };

    // The area of the workspace of the generated dialogues: 32 hexadecimal digits, fixed for an installation.
    std::string distillation_area();

    class dialogue_store
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                Dialogues kept in files of the workspace, each one a batch sealed by seal(), whose name
                tells how many dialogues it holds: by default those the generation of a master keeps for
                its sessions, in distillation_area(); with an area and a folder, those a student writes for
                one session (D25), in a folder of the area of that session, which its purge erases. The
                dialogues written beforehand of a language have files of their own, written once. The
                sealers receive the name of the file, which a sealer may bind the batch to.
        !*/
    public:
        typedef std::function<std::string(const std::string& name, const std::string& bytes)> sealer;
        // The store of the master, in distillation_area().
        dialogue_store(workspace& ws, journal& j, sealer seal, sealer open);
        // A store in folder, a path of the workspace within area ("corpus/<area>/dialogues" for a student).
        dialogue_store(workspace& ws, journal& j, sealer seal, sealer open, const std::string& area,
            const std::string& folder);

        /*
            Writes one batch; nothing for an empty one. teacher, 16 hexadecimal digits that a student derives
            from the model under a key of its corpus (teacher_tag()), names the teacher that wrote it, and empty a
            batch of the generation of a master. Throws workspace_error.
        */
        void add(const std::vector<std::string>& dialogues, const std::string& teacher = std::string());
        // Writes the dialogues written beforehand in language unless the store holds them.
        void ensure_canonical(const std::string& language);
        // The dialogues held, generated and written beforehand; generated(teacher) those of one teacher.
        long long count();
        long long generated();
        long long generated(const std::string& teacher);
        // Every dialogue held, those a generation wrote, those written beforehand; each throws workspace_error for a
        // file the store cannot read or open.
        std::vector<std::string> documents();
        std::vector<std::string> generated_documents();
        std::vector<std::string> canonical_documents();
        /*
            Gives each dialogue held to each, those written beforehand first, then the batches in the order they
            were written, one file read at a time, as long as each returns true. Throws workspace_error for a file
            the store cannot read or open.
        */
        void for_each(const std::function<bool(std::string& dialogue)>& each);
        // Removes every file of the store.
        void clear();

    private:
        std::vector<file_entry> entries();
        std::vector<std::string> read(bool generated, bool canonical);
        std::vector<std::string> read_file(const file_entry& e);
        workspace& ws_;
        journal& j_;
        sealer seal_, open_;
        std::string area_, folder_;
    };

    /*
        The tag a student names the batches of a teacher with: 16 hexadecimal digits of the HMAC-SHA-256 of the
        model under tag_key, a key the corpus of the session derives from its data key, so that the name of a file
        tells the teacher to no one who does not hold that key.
    */
    std::string teacher_tag(const std::string& tag_key, const std::string& model);
}
}

#endif // ALBIREO_TRAINING_CORE_DISTILLATION_H_
