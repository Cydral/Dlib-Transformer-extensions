// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_ADAPTERS_H_
#define ALBIREO_TRAINING_CORE_ADAPTERS_H_

#include <memory>
#include <string>
#include <vector>

#include "model.h"

/*
    The fine-tuning of a model by low-rank adapters. A session takes up a container of the catalogue
    of Albireo, which it leaves as it is, and trains the matrices that each adapted projection adds
    to its weight: of a model of millions of parameters, a round then carries a few tens of thousands
    of floats, and a student holds the weights of the container quantized in memory as its engine
    stores them.

    The container itself never travels. A master names it by the digest of its bytes, its name and
    its size, and a student takes the session only once it finds the same container on its own
    computer, which the service looks for in the models of Albireo: a master reads no file of a
    student, and a student takes no file from a master. The tokens of the corpus are those of the
    tokenizer of the container, which every host reads from its own copy, so that the model trains
    on the tokens it was built on and no tokenizer of a session is published for it.

    The export of a master writes, beside the parameters of the adapters, a copy of the container
    with every adapter merged into the weight it adapts, which Albireo imports as any other model:
    a later session of adapters starts from that model as a container of its own.
*/

namespace albireo
{
namespace training
{
    struct adapter_settings
    {
        std::string method = "lora";    // "lora", or "dora", which also trains the norm of each column
        long rank = 16;                 // columns of A and of B, 1 to 256
        double alpha = 0;               // scale of the adapters, alpha / rank; 0 for the rank, a scale of one
        bool feed_forward = false;      // also adapts the projections of the feed-forward blocks
        long max_width = 0;             // leaves out a projection wider than this; 0 for all of them
        /*
            The exact aggregation: the rounds train B (and the norms of DoRA) then A in turn, the other
            factor the same for every student, so that the combination of the updates the master takes
            moves the products BA by the same combination of the products of the students, without the
            cross terms of a round that trains both factors; for DoRA this holds of the product within
            the norm of the columns, the norms and the magnitudes staying nonlinear. A round sends one
            factor of each adapter.
        */
        bool alternate = true;
    };

    // What names the container of a session, so that a student recognizes its own copy.
    struct base_model
    {
        std::string name;               // of the container ("general.name"), for the window
        std::string digest;             // 64 hexadecimal digits, SHA-256 of the bytes of the file
        long long bytes = 0;
        long vocabulary = 0;
    };

    /*!
        ensures
            - Returns what names the container at path.
            - Throws std::invalid_argument when the file is not a container, when the engine of
              Albireo cannot run the model it holds, or when that model is not a dense decoder, the
              only form adapters train.
    !*/
    base_model read_base_model(const std::string& path);

    // Whether the container at path is the one named, its digest and its size both.
    bool base_model_matches(const std::string& path, const base_model& named);

    // The time the file at path was last written, in the finest unit of the system (100 ns on Windows, 1 ns
    // elsewhere), or -1 when it cannot be read, which tells nothing: with its size, what tells that a container
    // checked whole is still the one checked.
    long long base_model_written(const std::string& path);

    // A bound of the bytes the merged copy of the container at path takes under settings (write_merged_model),
    // every projection the plan may adapt counted as merged; throws std::invalid_argument when the file is not a
    // container or settings are out of their bounds.
    unsigned long long merged_model_bound(const std::string& path, const adapter_settings& settings);

    class container_hold
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The container of a model held against writers while it is read, from its check to
                its merge: on Windows, a handle that shares reading alone, so that the bytes merged
                are those checked; nothing elsewhere. The constructor throws std::runtime_error when
                the file is being written or cannot be opened.
        !*/
    public:
        explicit container_hold(const std::string& path);
        ~container_hold();
        container_hold(const container_hold&) = delete;
        container_hold& operator=(const container_hold&) = delete;

    private:
        void* handle_ = nullptr;
    };

    /*!
        ensures
            - Gives the layout of the adapters of the container at path under settings, and the
              parameters they start from, drawn from seed: the matrices A hold small values, the
              matrices B zeros, so that the model starts the session exactly as its container holds it.
            - Throws std::invalid_argument as read_base_model does, for settings out of their bounds,
              and when the plan adapts no projection of the model.
    !*/
    void initial_adapters(const std::string& path, const adapter_settings& settings, unsigned long seed,
        dlib::parameter_layout& layout, std::vector<float>& parameters);

    /*!
        ensures
            - Returns a trainable of the adapters of the container at path over the windows of
              documents, sequences of token identifiers of the tokenizer of that container packed end
              to end, and of examples, one window each whose prompt the loss leaves out, the head of the
              prompt cut when an example exceeds its window (D30: options.window tokens, or 1024 when it
              is 0, where the windows of documents take 256), each ending at its last position scored,
              an answer that window cannot hold with one token of its question learned as a document of
              its own, a share of them (options.held_out) kept for the evaluations of the rounds.
            - The parameters of the trainable are the adapters alone, in the layout of
              initial_adapters; the weights of the container stay as they are.
            - Throws std::invalid_argument as initial_adapters does, for a token out of the
              vocabulary of the model, and for a corpus too short to give one window to train on and
              one to evaluate.
    !*/
    std::unique_ptr<trainable> make_adapter_trainable(const std::string& path, const adapter_settings& settings,
        const std::vector<std::vector<int>>& documents, const training_options& options,
        const std::vector<supervised_tokens>& examples = std::vector<supervised_tokens>());

    // The same trainable on the documents and the examples of corpus, which it copies into its windows (0.15.0).
    std::unique_ptr<trainable> make_adapter_trainable(const std::string& path, const adapter_settings& settings,
        const token_corpus& corpus, const training_options& options);

    /*!
        ensures
            - Writes at path_out a copy of the container at base_path whose adapted weights carry the
              adapters of parameters, in the precision of the container when it stores them as
              floating-point numbers, in Q8_0 when it stores them quantized.
            - Throws std::invalid_argument as initial_adapters does, and when parameters does not hold
              the adapters of the container under settings.
    !*/
    void write_merged_model(const std::string& base_path, const adapter_settings& settings,
        const std::vector<float>& parameters, const std::string& path_out);

    class base_tokenizer
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The tokenizer of a container, held open: the worker of a session of adapters splits
                every document of its corpus with it, so that the tokens are those the model was
                built on. The constructor throws std::invalid_argument when the file is not a
                container the engine runs or holds no tokenizer it reads.
        !*/
    public:
        explicit base_tokenizer(const std::string& path);
        ~base_tokenizer();
        /*
            The marks of the template are the marks of control, of the start, of the end and of the padding of the
            tokenizer, and the pieces its users defined that the chat template writes, never the marks of a call of
            a tool: a text that quotes one is read without it, so that it never turns into a mark of the template,
            and its other special pieces are read as the model reads them.
        */
        // The tokens of a document, without the marks of the template it quotes.
        std::vector<int> tokens_of(const std::string& text) const;
        /*
            The supervised example of a dialogue of one question and its answer (D30): the first turn as the chat
            template the tokenizer of the container declares renders it at inference (dlib::encode_turn()), and the
            answer then the end of the sequence, each without the marks of the template it quotes; false when either
            part gives no token.
        */
        bool example_of(const std::string& question, const std::string& answer, supervised_tokens& out) const;
        /*
            The supervised example of a conversation (D18): texts alternate questions and answers from a question and
            end with an answer; the turns before the last answer as the chat template renders the conversation
            (dlib::encode_conversation()), the earlier answers with their ends, and the last answer then the end of
            the sequence, each text without the marks of the template it quotes; false when either part gives no
            token. Two texts give the example of one question.
        */
        bool example_of(const std::vector<std::string>& texts, supervised_tokens& out) const;
        long vocabulary() const;

    private:
        base_tokenizer(const base_tokenizer&);
        base_tokenizer& operator=(const base_tokenizer&);
        struct impl;
        std::unique_ptr<impl> p_;
    };
}
}

#endif // ALBIREO_TRAINING_CORE_ADAPTERS_H_
