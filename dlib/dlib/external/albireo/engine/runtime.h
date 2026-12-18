// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_ENGINE_RUNTIME_H_
#define ALBIREO_ENGINE_RUNTIME_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "model_config.h"

namespace albireo
{

    struct forward_batch
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The tokens one forward pass computes, possibly from several sequences:
                the next token of every sequence being generated, and a chunk of the
                prompt of a sequence being read.  Every product of the pass then runs once
                over all of them, which is what batching buys: the weights are read once
                for the whole batch instead of once per sequence.

                segments lists, for each sequence present, the range of tokens that belong
                to it.  The tokens of a segment are consecutive positions that extend the
                sequence: the first one sits at the current length of the sequence.

                logit_rows lists the tokens whose next-token distribution is needed: the
                last token of each segment that ends a prompt or continues a generation,
                and the tokens inside a segment of a text being scored, whose rows give
                the probability of the token after each.  With hidden_only, the pass stops
                at their normalized hidden states, which is what an embedding model
                returns.

                positions, when it is not empty, holds the rotary positions of the tokens,
                position_components values per token: time, row and column.  When it is
                empty, every component of a token is the slot it takes in its sequence.
                The models with multimodal rotary positions (model_config::rope_sections)
                give the tokens of an image the rows and columns of its grid, so that their
                positions run apart from their slots; the slots stay consecutive, and the
                attention lets a token see the slots up to its own.  The other models
                rotate by the time component.

                embedding_rows lists the tokens whose input comes from an encoder instead
                of the embedding table: the token at row embedding_rows[i] of the batch
                reads config().input_width() floats from embeddings, starting at
                i * config().input_width(), its embedding followed by the slices that a
                model with DeepStack adds to its hidden state after its first layers.
        !*/
        struct segment
        {
            int sequence = -1;
            long start = 0;
            long count = 0;
            /*
                Whether a lone token is one of a prompt being read, the others being generated:
                a runtime that keeps states of its sequences saves them along the prompts, and
                a pass that reads one token of a prompt goes on with it (cpu_runtime).
            */
            bool prompt = false;
        };

        static const long position_components = 3;

        std::vector<int> tokens;
        std::vector<segment> segments;
        std::vector<long> logit_rows;
        bool hidden_only = false;
        std::vector<long> positions;
        std::vector<long> embedding_rows;
        std::vector<float> embeddings;

        void clear()
        {
            tokens.clear();
            segments.clear();
            logit_rows.clear();
            hidden_only = false;
            positions.clear();
            embedding_rows.clear();
            embeddings.clear();
        }
    };

    class model_runtime
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The forward pass of one loaded model and the storage of the keys and values
                of its sequences.  The scheduler drives it through this interface, so that
                the processor runtime, with its quantized kernels, and the tensor runtime,
                with the devices of dlib, are interchangeable.

                Sequences are numbered by the runtime.  A sequence keeps its positions
                between calls until it is truncated or released, which is how the
                scheduler reuses the beginning of a conversation from one request to the
                next.
        !*/
    public:
        virtual ~model_runtime() {}

        virtual const model_config& config() const = 0;

        // Sequences.
        virtual int create_sequence() = 0;
        virtual void release_sequence(int seq) = 0;
        virtual long sequence_length(int seq) const = 0;
        virtual void truncate_sequence(int seq, long length) = 0;
        // Makes room for the given total length; false when memory is exhausted.
        virtual bool reserve_sequence(int seq, long length) = 0;
        // Makes dst hold the first length positions of src, whatever it held before;
        // false when memory is exhausted.  This is how several requests start from the
        // same cached prefix, such as a long system prompt, without computing it again.
        virtual bool copy_sequence(int src, int dst, long length) = 0;
        /*
            The longest length, at most length, that truncate_sequence() and copy_sequence() take
            for seq.  A runtime whose layers keep a recurrent state cannot give back the tokens a
            sequence read: it returns the last length at or before length at which it saved the
            state, 0 when it saved none, and the scheduler reads again the tokens that follow.
        */
        virtual long restorable_length(int seq, long length) const { (void)seq; return length; }

        // Runs the batch, appends its keys and values to the sequences and writes, for each
        // entry of logit_rows, a row of config().vocab logits into logits, unless the batch
        // asks for the hidden states only.
        virtual void forward(const forward_batch& batch, std::vector<float>& logits) = 0;

        // The hidden states after the final normalization of the logit_rows of the last
        // forward, config().d_model floats each.
        virtual const std::vector<float>& hidden() const = 0;

        // Memory held for keys and values, in bytes, and the most it may hold.
        virtual size_t kv_bytes_used() const = 0;
        virtual size_t kv_bytes_budget() const = 0;
        virtual size_t kv_bytes_per_token() const = 0;

        // Returns to the system the memory of the keys and values no sequence holds.
        virtual void trim_memory() = 0;

        // Whether the model has requests in progress or waiting (see matmul_offload).
        virtual void set_busy(bool busy) = 0;

        // Bytes of weights the runtime keeps resident (mapped files count for their size).
        virtual size_t weight_bytes() const = 0;

        virtual std::string description() const = 0;
    };

}

#endif // ALBIREO_ENGINE_RUNTIME_H_
