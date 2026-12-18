// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#undef DLIB_DNn_NGRAM_EMBEDDINGS_ABSTRACT_H_
#ifdef DLIB_DNn_NGRAM_EMBEDDINGS_ABSTRACT_H_

#include <cstdint>
#include <vector>

#include "core_abstract.h"

namespace dlib
{

// ----------------------------------------------------------------------------------------

    namespace impl
    {
        void ngram_hash_tables (
            uint64_t vocab_bound,
            long ngram,
            long heads_per_ngram,
            uint64_t table_base,
            long layer_index,
            uint64_t seed,
            std::vector<uint64_t>& multipliers,
            std::vector<uint64_t>& sizes,
            std::vector<uint64_t>& offsets
        );
        /*!
            requires
                - vocab_bound > 0, ngram >= 2, heads_per_ngram > 0, table_base > 1, layer_index >= 0
            ensures
                - Gives the hash of the per-layer embeddings of the layer of rank layer_index among
                  the layers that have them, as the reference implementation of the qwen4 family
                  draws it: the ngram odd multipliers of the tokens of an n-gram, each at most
                  (2^63 - 1) / vocab_bound so that the product of a token below vocab_bound never
                  wraps, and, for each of the (ngram-1)*heads_per_ngram heads, the number of rows
                  of the table it reads (sizes: the primes that follow table_base - 1, one after
                  the other, those of the heads of the earlier layers first) and the first of
                  them (offsets).
                - With vocab_bound == 248320, ngram == 3, heads_per_ngram == 8, table_base ==
                  10000000, layer_index == 0 and seed == 1234, these are the multipliers, sizes
                  and offsets of Qwen4-35B-A3B.
        !*/
    }

// ----------------------------------------------------------------------------------------

    template <
        long STREAMS_,
        long NGRAM_,
        long HEADS_PER_NGRAM_,
        long HEAD_DIM_,
        long KERNEL_,
        template <typename> class TOKENS_TAG
        >
    class ngram_embeddings_
    {
        /*!
            REQUIREMENTS ON TEMPLATE ARGUMENTS
                - STREAMS_ > 0, NGRAM_ >= 2, HEADS_PER_NGRAM_ > 0, HEAD_DIM_ > 0, KERNEL_ > 0
                - TOKENS_TAG is a tag layer whose output holds the token identifiers of the
                  steps, one per step: a tag on the input layer of a language model.

            WHAT THIS OBJECT REPRESENTS
                The per-layer embeddings (PLE) of the qwen4 family: the n-grams of the tokens
                added to the streams of the residual stream of a decoder whose blocks read it
                through hyper-connections (hyper_connections.h).  Its input holds, for each step,
                the STREAMS_ streams of E values each (shape (batch, 1, steps, STREAMS_*E)).

                For each step, the n-grams of 2 to NGRAM_ tokens that end at its token are hashed
                into HEADS_PER_NGRAM_ heads per size (HEADS == (NGRAM_-1)*HEADS_PER_NGRAM_
                heads), each reading one row of HEAD_DIM_ values of a table, the rows of the heads
                concatenated (WIDTH == HEADS*HEAD_DIM_ values).  The tokens before an end of text
                (eos_id), and those before the start of a sequence, count as ends of text.  The
                hash of an n-gram of tokens t0 (the token of the step), t1, t2... is
                (t0*m0 xor t1*m1 xor ...) modulo the rows of the head, plus the first row of the
                head (impl::ngram_hash_tables()).

                The concatenated rows give a key for each stream and a value the streams share;
                each stream weighs the value by the sigmoid of the signed square root of the
                product of its key with the stream (both normalized, the product divided by the
                root of E), and the weighted values, normalized, go through a causal depthwise
                convolution of KERNEL_ taps NGRAM_ steps apart, then SiLU.  The layer outputs its
                input plus the weighted values plus the output of the convolution:
                    out = x + g + silu(conv(norm(g)))
                The norms are RMS norms over each stream, whose weights are kept as their
                differences from 1.

                The parameters hold, in this order: the table (rows x HEAD_DIM_), the projection of
                the keys (WIDTH x STREAMS_*E), the projection of the value (WIDTH x E), the
                weights of the norms of the keys, of the streams and of the weighted values
                (STREAMS_*E each, as differences from 1), and the taps of the convolution
                (STREAMS_*E x KERNEL_, the tap of the step last).

                In the prefill and incremental modes of network_context, the layer keeps the last
                NGRAM_-1 tokens and the last (KERNEL_-1)*NGRAM_ inputs of the convolution of each
                sequence for the next call, so that a sequence read in pieces gives what it gives
                whole.  The steps that the padding of the network context marks at the start of a
                sequence read as ends of text and add nothing.
        !*/

    public:
        static constexpr long STREAMS = STREAMS_;
        static constexpr long NGRAM = NGRAM_;
        static constexpr long HEADS_PER_NGRAM = HEADS_PER_NGRAM_;
        static constexpr long HEAD_DIM = HEAD_DIM_;
        static constexpr long KERNEL = KERNEL_;
        static constexpr long HEADS = (NGRAM_ - 1) * HEADS_PER_NGRAM_;
        static constexpr long WIDTH = HEADS * HEAD_DIM_;

        explicit ngram_embeddings_ (
            long vocab_bound = 65536,
            long eos_id = -1,
            unsigned long long table_base = 1009,
            long layer_index = 0,
            unsigned long long seed = 1234,
            double eps = 1e-6
        );
        /*!
            requires
                - vocab_bound > eos_id, 1 < table_base <= 2^24, 0 <= layer_index <= 4096: the
                  bounds deserialize() takes, which keep the drawing of the tables of a layer
                  read from a stream within those of the largest network
            ensures
                - vocab_bound is larger than every token identifier the layer reads; eos_id is the
                  end of text that cuts the n-grams, -1 for none (the tokens before the start of a
                  sequence then read as token 0); table_base, layer_index and seed give the hash
                  (impl::ngram_hash_tables()); eps is the epsilon of the norms.
                - #get_learning_rate_multiplier() == 1
                - #get_weight_decay_multiplier() == 0
        !*/

        long get_vocab_bound() const;
        long get_eos_id() const;
        unsigned long long get_table_base() const;
        long get_layer_index() const;
        unsigned long long get_seed() const;
        double get_eps() const;
        long table_rows() const;
        /*!
            ensures
                - Returns the rows of the table, the sum of the rows of the heads.  The layer reads
                  the rows of its table as single precision values: setup() requires at most 2^24.
        !*/
        const std::vector<uint64_t>& get_multipliers() const;
        const std::vector<uint64_t>& get_head_sizes() const;
        const std::vector<uint64_t>& get_head_offsets() const;

        double get_learning_rate_multiplier() const;
        double get_weight_decay_multiplier() const;
        void set_learning_rate_multiplier(double val);
        void set_weight_decay_multiplier(double val);

        void reset_state();
        /*!
            ensures
                - Forgets the tokens and the inputs of the convolution kept for the next call.
        !*/

        template <typename SUBNET> void setup (const SUBNET& sub);
        template <typename SUBNET> void forward(const SUBNET& sub, resizable_tensor& output);
        template <typename SUBNET> void backward(const tensor& gradient_input, SUBNET& sub, tensor& params_grad);
        dpoint map_input_to_output(dpoint p) const;
        dpoint map_output_to_input(dpoint p) const;
        void clean();
        const tensor& get_layer_params() const;
        tensor& get_layer_params();
        /*!
            These functions are implemented as described in the EXAMPLE_COMPUTATIONAL_LAYER_
            interface.  The token identifiers receive no gradient.
        !*/
    };

    template <
        long STREAMS,
        long NGRAM,
        long HEADS_PER_NGRAM,
        long HEAD_DIM,
        long KERNEL,
        template <typename> class TOKENS_TAG,
        typename SUBNET
        >
    using ngram_embeddings = add_layer<ngram_embeddings_<STREAMS, NGRAM, HEADS_PER_NGRAM, HEAD_DIM, KERNEL,
        TOKENS_TAG>, SUBNET>;

// ----------------------------------------------------------------------------------------

}

#endif // DLIB_DNn_NGRAM_EMBEDDINGS_ABSTRACT_H_
