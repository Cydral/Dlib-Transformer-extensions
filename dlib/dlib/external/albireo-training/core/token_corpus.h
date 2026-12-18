// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_TOKEN_CORPUS_H_
#define ALBIREO_TRAINING_CORE_TOKEN_CORPUS_H_

#include <cstddef>
#include <cstdint>
#include <vector>
#include <dlib/matrix.h>

/*
    The tokens a worker holds for the session it computes (0.15.0): the documents packed end to end in one stream,
    the supervised examples in another, each token in 16 bits when the vocabulary of the session allows it, in 32
    otherwise, and one bit per token of the examples for whether the loss scores it. A model reads its windows from
    these streams as it builds each batch: no window is copied, so that a corpus takes two bytes a token where the
    windows of dlib took twelve to twenty.

    A text may come with the chunks its teacher scored (0.17.0): runs of its tokens that write the same text as tokens
    of the teacher, each with the log probability the teacher gives that text. The stream then keeps, for the last
    token of each chunk, the length of the chunk and that log probability, five bytes a token once a stream holds a
    chunk, and the windows give the chunks they hold whole.
*/

namespace albireo
{
namespace training
{
    // A chunk of a text a corpus receives: its tokens [begin, end), and the log probability its teacher gives it.
    struct text_chunk
    {
        size_t begin = 0;
        size_t end = 0;
        float log_prob = 0;
    };

    // A chunk of a window: the positions [begin, end) whose targets write it, and its log probability.
    struct window_chunk
    {
        long begin = 0;
        long end = 0;
        float log_prob = 0;
    };

    // The longest chunk a corpus keeps, in tokens.
    const size_t max_chunk_tokens = 255;

    class token_corpus
    {
    public:
        /*!
            ensures
                - The tokens of the session, below vocabulary, which decides their width: 16 bits up to 65536 tokens,
                  32 beyond. A vocabulary of 0 takes 32 bits.
        !*/
        explicit token_corpus(long vocabulary = 0);

        long vocabulary() const { return vocabulary_; }

        /*!
            ensures
                - Appends the tokens of a document to the stream of the documents, after those of the document
                  before it. Throws std::invalid_argument for a token out of the vocabulary, the corpus unchanged.
                - Keeps the chunks given (0.17.0), as tokens of the document: those that lie outside it, overlap
                  the one before them, take more than max_chunk_tokens tokens or carry a log probability that is
                  not finite or above 0 are left out.
                - Makes every allocation before its first change (0.18.0): a std::bad_alloc leaves the texts, the
                  tokens and the chunks of the corpus as they were, the capacity of a stream aside.
        !*/
        void add_document(const std::vector<int>& tokens, const std::vector<text_chunk>& chunks =
            std::vector<text_chunk>());

        /*!
            ensures
                - Appends an example to the stream of the examples: its prompt, which the loss leaves out, then its
                  response, which it scores. Throws std::invalid_argument for a token out of the vocabulary.
                - Keeps the chunks given as tokens of the response, as add_document() does (0.17.0), and makes
                  every allocation before its first change as well (0.18.0).
        !*/
        void add_example(const std::vector<int>& prompt, const std::vector<int>& response,
            const std::vector<text_chunk>& chunks = std::vector<text_chunk>());

        // The chunks the corpus keeps, in both streams (0.17.0).
        size_t chunks() const { return chunk_count_; }
        /*
            The chunk that ends with token at of a stream: its length in tokens, 0 for none, and its log probability
            (0.17.0).
        */
        size_t chunk_length(bool examples, size_t at) const;
        float chunk_log_prob(bool examples, size_t at) const;

        /*!
            ensures
                - The two streams reserve no more than tokens together, each counted for its capacity (0.18.0),
                  unless a text itself needs more: the bound of the tokens of the worker then bounds the memory of
                  the streams a session fills. A stream that grows beside a stream that holds tokens takes half of
                  the room left free at most, a stream alone doubling up to the whole room, and the other stream
                  gives back the room it reserved beyond its tokens when a text needs it. 0, the default, sets no
                  bound.
                - A token of a stream that keeps chunks counts for the bytes it takes with them: 1 + 5 / b tokens, b
                  the bytes of a token, 2 or 4 (0.17.0). The arrays of the chunks grow with their stream, within its
                  room.
        !*/
        void set_capacity_bound(long long tokens);

        /*!
            ensures
                - Returns the tokens of the corpus as its bound counts them once more tokens join the stream of the
                  examples (examples) or of the documents, chunked telling whether they bring chunks: what a bound
                  of the tokens a worker keeps compares (0.17.0).
        !*/
        long long bound_tokens(bool examples, size_t more, bool chunked) const;

        /*!
            ensures
                - Returns the tokens the two streams reserve as the bound counts them (0.18.0): their capacities, a
                  token of a stream that keeps chunks counting 1 + 5 / b, which stay within the bound unless a text
                  itself needs more.
        !*/
        long long reserved_tokens() const;

        size_t document_tokens() const { return wide_ ? documents_wide_.size() : documents_.size(); }
        size_t example_tokens() const { return wide_ ? examples_wide_.size() : examples_.size(); }
        size_t documents() const { return document_count_; }
        size_t examples() const { return example_count_; }
        // The tokens of both streams.
        long long tokens() const { return static_cast<long long>(document_tokens() + example_tokens()); }
        // The bytes the streams hold.
        size_t bytes() const;

        // Token at of the stream of the documents, and of the stream of the examples.
        int document_token(size_t at) const { return wide_ ? documents_wide_[at] : documents_[at]; }
        int example_token(size_t at) const { return wide_ ? examples_wide_[at] : examples_[at]; }
        // Whether the loss scores the token at of the stream of the examples: those of a response.
        bool example_scored(size_t at) const { return scored_[at]; }

        /*!
            ensures
                - The documents as their own token sequences, for a model that builds its windows itself (the
                  adapters of a container): a copy of the stream of the documents, cut where each one ends.
        !*/
        std::vector<std::vector<int>> document_sequences() const;

        /*!
            requires
                - k < examples()
            ensures
                - Gives the prompt and the response of example k, copied out of the stream of the examples.
        !*/
        void example_sequences(size_t k, std::vector<int>& prompt, std::vector<int>& response) const;

        // Forgets every token, the vocabulary and the bound kept.
        void clear();

    private:
        long vocabulary_;
        bool wide_;
        std::vector<uint16_t> documents_, examples_;
        std::vector<int32_t> documents_wide_, examples_wide_;
        std::vector<bool> scored_;
        std::vector<size_t> document_ends_;
        // Where each example begins and where its response begins, in the stream of the examples.
        std::vector<size_t> example_starts_, response_starts_;
        size_t document_count_ = 0, example_count_ = 0;
        /*
            The chunks of each stream (0.17.0), empty until the stream holds one, then as long as the stream: the
            length of the chunk each token ends, 0 for none, and its log probability.
        */
        std::vector<uint8_t> document_chunk_lengths_, example_chunk_lengths_;
        std::vector<float> document_chunk_log_probs_, example_chunk_log_probs_;
        size_t chunk_count_ = 0;
        /*
            The room of the arrays of the chunks of a stream once it holds needed tokens, chunked_text telling whether
            the text being added brings chunks (0.18.0), before the text joins the stream; then the chunks of a text
            of count tokens whose first token lies at first in its stream, once it is added, without an allocation.
        */
        void reserve_chunks(bool examples, size_t needed, bool chunked_text);
        void keep_chunks(bool examples, size_t first, size_t count, const std::vector<text_chunk>& chunks);
        // The capacity of the arrays of the chunks of a stream that keeps none, given back (0.18.0).
        void release_empty_chunks(bool examples);
        size_t capacity_bound_ = 0;
        // What a token of a stream counts for against the bound: 1, or 1 + 5 / b once the stream keeps chunks.
        double weight(bool chunked) const;
        /*
            The tokens the bound leaves a stream beside the capacity of the other one (0.18.0), chunked telling whether
            the stream keeps chunks once the text being added joins it; unbounded without a bound.
        */
        size_t room(bool examples, bool chunked) const;
        /*
            The capacity of the tokens of a stream, and a copy of the stream with another capacity in its place, the
            arrays of its chunks with it, or without a capacity of their own when they hold none.
        */
        size_t capacity_of(bool examples) const;
        void fit_capacity(bool examples, size_t capacity);
        // The room for needed tokens in a stream, chunked telling whether it keeps chunks once the text joins it.
        void grow(bool examples, size_t needed, bool chunked);
    };

    /*
        A window of a stream of a token_corpus, of the length of the windows of its model, which the model reads
        when it builds a batch: start is its first token, examples whether it lies in the stream of the examples,
        and end the length of its stream that it reads at most, so that a window kept for the evaluation reads the
        same tokens however the stream grows (unbounded by default).
    */
    struct token_window
    {
        size_t start = 0;
        bool examples = false;
        size_t end = static_cast<size_t>(-1);
    };

    /*!
        ensures
            - Appends to windows the windows of the stream of the documents from position from on, window tokens
              apart, as dlib::build_causal_lm_dataset() cuts a packed stream: a window while it has a token to
              predict, the last one reaching the end of the stream. Returns the start of the window after the last
              one appended, from which the windows of tokens appended later begin.
    !*/
    size_t document_windows(const token_corpus& c, long window, size_t from, std::vector<token_window>& windows);

    /*!
        ensures
            - Appends to windows the windows of the stream of the examples from position from on, window tokens
              apart, those that score no token left out, and returns the start after the last window considered.
    !*/
    size_t example_windows(const token_corpus& c, long window, size_t from, std::vector<token_window>& windows);

    /*!
        ensures
            - Writes the inputs and the labels of w: x the tokens of the window, 0 past the end of its stream or w.end;
              y the token each position predicts, or ignored where the stream or w.end ends, or where an example does
              not score it.
            - With chunks (0.17.0), writes the chunks the window holds whole, in order: a chunk of the tokens [k, l)
              of the stream takes the positions [k - w.start - 1, l - w.start - 1), each of them scored.
    !*/
    void read_window(const token_corpus& c, const token_window& w, long window, unsigned long ignored,
        dlib::matrix<int, 0, 1>& x, dlib::matrix<unsigned long, 0, 1>& y, std::vector<window_chunk>* chunks = nullptr);
}
}

#endif // ALBIREO_TRAINING_CORE_TOKEN_CORPUS_H_
