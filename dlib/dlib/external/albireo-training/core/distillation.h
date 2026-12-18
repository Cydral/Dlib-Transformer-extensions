// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_DISTILLATION_H_
#define ALBIREO_TRAINING_CORE_DISTILLATION_H_

#include <functional>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "../../albireo/common/json.h"
#include "dialogue.h"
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

    /*
        The tasks a teacher performs on a passage of documents (D30): summary (a summary, the main ideas),
        explanation, questions (questions on the passage and their answers), translation (into another language of
        the generation) and tool_calls (a request about the passage and the call of a tool of tool_list() that
        serves it); and those of the synthetic data (D18): paraphrase (the passage translated into a pivot language
        and back), continuation (the rest of a passage written from its beginning, the real rest serving as the
        reference of the checks), expansion (prose written from the notes, the items of a list or the rows of a
        table of a passage), instructions (extracting, classifying, rewriting in plain words, listing, comparing)
        and conversation (a question on the passage, its answer, a question that follows up and its answer).
    */
    const std::vector<std::string>& distillation_tasks();
    // The tasks that write texts for a foundation (D18), among distillation_tasks().
    const std::vector<std::string>& distillation_text_tasks();
    // The tools of the task tool_calls, with their arguments, all strings: the same for every generation.
    struct tool_description
    {
        const char* name;
        const char* purpose;
        std::vector<std::string> arguments;
    };
    const std::vector<tool_description>& tool_list();

    struct distillation_settings
    {
        long long dialogues = 500;                      // to generate, besides the dialogues written beforehand
        std::vector<std::string> languages = {"fr", "en"};
        long long max_answer_tokens = 512;              // of a teacher, for each answer
        long long passage_chars = 1200;                 // of a passage, in bytes of UTF-8
        double temperature = 0.8;
        // The tasks on passages, among distillation_tasks(); the first three by default.
        std::vector<std::string> tasks = {"summary", "explanation", "questions"};
        // A session whose students write their dialogues: they write examples on segments of their own
        // documents as well (D30).
        bool documents = false;
        // The answers a teacher writes to each question, 1 to 4, among which the teacher then chooses as a judge
        // (D18); 1 asks no judge. A conversation takes one answer to each of its questions.
        long long samples = 1;
        // With two samples or more, the pairs of the answer chosen and of one set aside are kept apart from what
        // a session learns, for a session that learns preferences (D18); never with texts.
        bool preferences = false;
        /*
            A foundation (D18): the tasks, among distillation_text_tasks(), write texts on passages of documents
            instead of dialogues, which take share of the bytes a student learns at most, from 0.05 to 0.5;
            documents goes with it.
        */
        bool texts = false;
        double share = 0.25;
        /*
            Whether an answer keeps within max_answer_tokens, for a session of adapters, whose examples take 1024
            tokens at most (D30); a teacher writes otherwise within twice that bound (0.9.0). The student sets it from
            its session; it travels in no description.
        */
        bool bounded_answers = false;
        /*
            A distillation on the probabilities of the teachers (0.17.0): each teacher also gives the probabilities of
            the answers of the dialogues it writes, which travel with them (encode_teacher_scores()), and the students
            learn the chunks of text both tokenizers write alike from them as well. The texts of a foundation carry
            none.
        */
        bool probabilities = false;
        /*
            Throws schema_error on a value out of its bounds, a language out of distillation_languages(), a task
            out of distillation_tasks() or given twice, and tasks that a translation alone makes with a single
            language, which would write nothing on a passage; on texts without documents, or with a task out of
            distillation_text_tasks(), on preferences without two samples or with texts, and on probabilities with
            texts (0.17.0).
        */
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

    /*
        The probabilities a teacher gives a text (0.17.0): the bytes each of its tokens writes, which together write
        the text, and the natural log of the probability of each token after those before it; or, when not ok, why
        none came: "unavailable" for an Albireo that gives no probabilities, "stopped", or what failed.
    */
    struct teacher_scores
    {
        bool ok = false;
        std::vector<int> bytes;
        std::vector<float> log_probs;
        std::string error;
    };

    // The probabilities a teacher gives an answer after its instructions (empty for none) and the turns before it.
    typedef std::function<teacher_scores(const std::string& instructions, const std::vector<dialogue_turn>& turns,
        const std::string& answer)> teacher_scoring;

    /*!
        ensures
            - Returns "" when scores fit text: as many bytes as text holds, each token one byte at least, finite log
              probabilities of 0 at most. Returns why not otherwise.
    !*/
    std::string check_scores(const teacher_scores& scores, const std::string& text);

    struct distillation_counts
    {
        long long questions = 0;                    // questions put to the teachers
        long long kept = 0;                         // dialogues or texts kept
        std::map<std::string, long long> rejected;  // by reason
        // The dialogues or texts kept by task (D18): a task of distillation_tasks(), "identity" or "topic".
        std::map<std::string, long long> tasks;
        long long preferences = 0;                  // pairs of preference kept (D18)
        /*
            The answers the teachers gave their probabilities for (0.17.0), and those they did not, by reason:
            "unavailable" (Albireo gives none, older than 1.1.8), "scores" (scores that do not fit the answer), or
            "error"; a dialogue without its scores is kept all the same.
        */
        long long scored = 0;
        std::map<std::string, long long> unscored;
        std::string error;                          // the failure of a teacher that stopped the generation
        json to_json() const;
    };

    /*
        Where an example of a store comes from (D18): its task, a task of distillation_tasks(), or "identity" or
        "topic" for a question of the component, and the language it is written in; the dialogues written beforehand
        have files of their own and no mark. The tag of its teacher names its batch, and the key of its document,
        when it stands on one, goes with it (dialogue_store::add()).
    */
    struct example_mark
    {
        std::string task, language;
    };

    // The shares of total that teachers of these weights generate: proportional, each weight above zero, the
    // remainders to the largest fractions.
    std::vector<long long> teacher_shares(const std::vector<double>& weights, long long total);

    class distillation_plan
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The questions of one generation: the passages of the documents of the master, or of a
                student that writes on its own (D30), in the languages of the settings, the topics, the
                questions of identity, drawn from a seed. The passages are whole paragraphs or sentences of
                the documents, their furniture, their repeats and the text worth no question left out
                (0.9.0). The texts of the passages are wiped with the object, and so are the copies the
                plan keeps of them while it cuts them and writes each dialogue; the checks of an answer
                make copies of their own, freed without it.
        !*/
    public:
        // known: the fingerprints (text_fingerprint()) of the dialogues or texts a store holds already, which the plan
        // writes never again (D18).
        distillation_plan(const distillation_settings& settings, const std::vector<std::string>& documents,
            const std::vector<std::string>& forbidden, unsigned long seed,
            const std::set<std::string>& known = std::set<std::string>());
        ~distillation_plan();
        distillation_plan(const distillation_plan&) = delete;
        distillation_plan& operator=(const distillation_plan&) = delete;

        size_t passages() const { return passages_.size(); }
        /*
            What the plan left out of the documents (0.9.0), by reason: "furniture" (lines around the text, as numbers
            of pages, running heads and tables of contents), "short", "quality" (text not worth a question), "language",
            "duplicate", "name" (a model or a maker of one) and "beyond" (past 20 000 passages).
        */
        const std::map<std::string, long long>& set_aside() const { return set_aside_; }
        // The rank, among the documents of the plan, of the passage of the dialogue emit received last; -1 for a
        // dialogue on no passage.
        long last_origin() const { return last_origin_; }
        // The task and the language of the dialogue or text emit received last (D18).
        const example_mark& last_mark() const { return last_mark_; }

        /*!
            ensures
                - Generates up to count dialogues with one teacher, through ask, and gives each one to emit
                  as a document of the corpus (encode_dialogue()), never one of known nor the same twice in
                  this plan. The teacher answers under cygnus_instructions(), which a bound of the length of
                  an answer in words follows. With settings.texts, the plan writes texts instead, for a
                  foundation, on passages alone: a translation after its source, a paraphrase, the beginning
                  of a passage and its continuation, or prose written from notes.
                - Stops early when stop() turns true, when the teacher fails (counts.error), or after
                  eight questions per dialogue asked without the count reached.
                - On a passage, the tasks of the settings alone: an answer that holds more than twelve words
                  in a row of its passage, read in small letters with its typographic punctuation in ASCII,
                  is refused ("copy"), as is a request written on it ("question_copy"); a translation goes
                  into another language of the settings, its answer checked in that language; a call of a
                  tool is a JSON object naming a tool of tool_list() with each of its arguments, a string,
                  and nothing else ("tool"), each argument passing the checks of an answer on its text
                  (encoding, names, secrets, reasoning), and the dialogue then carries the tools in its
                  question and the call between <tool_call> and </tool_call>.
                - The answers on a passage stay close to it (D18): an answer of twelve words of four letters
                  or more keeps a share of them from its passage, a quarter for a summary, questions or a
                  paraphrase, a fifth for instructions, a seventh for an explanation or a conversation
                  ("grounding"); a translation or a paraphrase keeps every number of its source
                  ("numbers"); prose written from notes keeps half the words of the notes, and a continuation
                  a tenth of its words from the passage, without copying its real continuation ("copy").
                - With settings.samples above 1, each question of one answer takes that many, and the teacher,
                  as a judge, chooses among those that pass the checks ("judge" when its choice cannot be
                  read), reading the first two and those that the bytes of two answers at the bound of a text
                  leave room for; with settings.preferences, the pair of the answer chosen and of one set aside
                  goes to preference (encode_preference()) when it is given.
                - With settings.probabilities and score given (0.17.0), the teacher scores each answer of a
                  dialogue it keeps, after the turns before it, under the instructions of the Cygnus models (half
                  of them for a conversation) whichever way the answer was written, and the answer carries its
                  scores (dialogue_turn::scores); a call of a tool,
                  which the component writes again, carries none. Scores that fail, or that do not fit the
                  answer (check_scores()), leave the dialogue without them (counts.unscored); once score
                  answers "unavailable", the plan asks it no more. The fingerprint of a dialogue reads its
                  turns without their scores.
        !*/
        void generate(long long count, const teacher_function& ask, const std::function<bool()>& stop,
            const std::function<void(const std::string&)>& emit, distillation_counts& counts,
            const std::function<void(const std::string&)>& preference = std::function<void(const std::string&)>(),
            const teacher_scoring& score = teacher_scoring());

    private:
        struct passage
        {
            std::string language, text;
            size_t origin;      // the rank of its document
        };
        distillation_settings settings_;
        std::vector<std::string> forbidden_;
        std::vector<passage> passages_;
        std::mt19937 random_;
        std::map<std::string, std::vector<size_t>> by_language_;   // indexes of passages_
        std::set<std::string> seen_;            // fingerprints of the dialogues emitted, and of those known
        size_t turn_ = 0;                       // round robin over the languages
        std::map<std::string, long long> set_aside_;
        long last_origin_ = -1;
        example_mark last_mark_;
        bool scoring_unavailable_ = false;      // the teacher gives no probabilities: asked no more (0.17.0)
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
                sealers receive the name of the file, which a sealer may bind the batch to. A batch keeps
                the task and the language of each dialogue (example_mark, D18), and a store of pairs keeps
                pairs of preference (encode_preference()) in batches of a form of their own, which a store of
                dialogues never opens, so that no pair reaches what a session learns.
        !*/
    public:
        typedef std::function<std::string(const std::string& name, const std::string& bytes)> sealer;
        // The store of the master, in distillation_area().
        dialogue_store(workspace& ws, journal& j, sealer seal, sealer open);
        // A store in folder, a path of the workspace within area ("corpus/<area>/dialogues" for a student); pairs: a
        // store of pairs of preference (D18).
        dialogue_store(workspace& ws, journal& j, sealer seal, sealer open, const std::string& area,
            const std::string& folder, bool pairs = false);

        /*
            Writes one batch; nothing for an empty one. teacher, 16 hexadecimal digits that a student derives
            from the model under a key of its corpus (teacher_tag()), names the teacher that wrote it, and empty a
            batch of the generation of a master. sources: for each dialogue, the key of the document of a student
            it was written on (D30), empty for a dialogue on none, which the batch keeps sealed with it; or no key
            at all. marks: the task and the language of each dialogue (D18), or none. Throws workspace_error, and
            std::invalid_argument when sources or marks is neither empty nor as long as dialogues, or when a mark
            holds a task or a language out of its form (16 letters, digits or underscores at most).
        */
        void add(const std::vector<std::string>& dialogues, const std::string& teacher = std::string(),
            const std::vector<std::string>& sources = std::vector<std::string>(),
            const std::vector<example_mark>& marks = std::vector<example_mark>());
        /*
            Takes out of the store the dialogues written on a document whose key current no longer holds, and
            returns how many (D30): a batch that keeps others is written again without them, under its sequence.
            The keys of a batch are read once and kept with the object, so that a call opens only the batches that
            lose dialogues and those it never read. A batch that cannot be read or opened, or whose rewriting the
            workspace has no room for, goes whole. A dialogue counts once its batch left the store: complete, when
            given, turns false when the workspace could not remove a file, which a later call removes, a rewrite it
            left beside its batch standing when its documents are all current.
        */
        long long drop_stale(const std::set<std::string>& current, bool* complete = nullptr);
        // Writes the dialogues written beforehand in language unless the store holds them.
        void ensure_canonical(const std::string& language);
        /*
            The dialogues held, generated and written beforehand; generated(teacher) those of one teacher. Of the
            batches of one sequence, the one that holds the fewest counts alone, as for_each_current() reads it.
        */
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
        /*
            As for_each(), the dialogues written on a document whose key current no longer holds left out (D30), and
            of the batches of one sequence the one that holds the fewest read alone: a batch that drop_stale() wrote
            again, and whose former batch the workspace could not remove, gives its dialogues once.
        */
        void for_each_current(const std::set<std::string>& current,
            const std::function<bool(std::string& dialogue)>& each);
        // Forgets the keys of the batches read so far: the next drop_stale() opens every batch again.
        void forget_keys() { keys_.clear(); }
        /*
            The fingerprints (text_fingerprint()) of the dialogues a generation wrote that for_each_current() gives
            with current (D18), which a plan writes never again, each read without the scores of its answers
            (without_scores(), 0.17.0); throws workspace_error as for_each_current().
        */
        std::set<std::string> fingerprints(const std::set<std::string>& current);
        // The bytes of the sealed batches a generation wrote, as their files take them, which tells the size of
        // what the store gives without opening it (D18).
        long long bytes();
        /*
            Gives each dialogue a generation wrote, of the documents current holds or of none, with its mark (D18),
            as for_each_current() reads them, without those written beforehand; a batch written before the marks
            gives its dialogues an empty mark.
        */
        void for_each_marked(const std::set<std::string>& current,
            const std::function<bool(std::string& dialogue, const example_mark& mark)>& each);
        /*
            As for_each_marked(), the batches drawn at random until their sealed bytes reach bytes (0.2.0): a feed
            that takes a share of the store opens about that share of its batches alone.
        */
        void for_each_drawn(const std::set<std::string>& current, long long bytes, std::mt19937_64& random,
            const std::function<bool(std::string& dialogue, const example_mark& mark)>& each);
        // Removes every file of the store.
        void clear();

    private:
        // The complete files of the folder of the store, or all of them, those a write left incomplete included.
        std::vector<file_entry> entries(bool incomplete = false);
        std::vector<std::string> read(bool generated, bool canonical);
        std::vector<std::string> read_file(const file_entry& e);
        // Opens a batch: its dialogues, with sources the key of the document of each, empty for none, and with marks
        // the mark of each, empty for a batch written before the marks.
        void open_batch(const file_entry& e, std::vector<std::string>& batch, std::vector<std::string>* sources,
            std::vector<example_mark>* marks = nullptr);
        // The dialogues of the files generated (or written beforehand) whose names start with prefix.
        long long counted(bool generated, const std::string& prefix);
        void write_batch(const std::string& teacher, long long sequence, const std::vector<std::string>& dialogues,
            const std::vector<std::string>& sources, const std::vector<example_mark>& marks);
        // The batches of each sequence, the one that holds the fewest dialogues alone, in the order they were
        // written, after those written beforehand when canonical is true.
        std::vector<file_entry> current_files(bool canonical);
        workspace& ws_;
        journal& j_;
        sealer seal_, open_;
        std::string area_, folder_;
        bool pairs_ = false;
        std::map<std::string, std::set<std::string>> keys_;    // the keys of the documents of each batch, by path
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
