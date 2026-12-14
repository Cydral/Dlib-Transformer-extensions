// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#undef DLIB_DNN_DIFFERENTIAL_ATTENTION_ABSTRACT_H_
#ifdef DLIB_DNN_DIFFERENTIAL_ATTENTION_ABSTRACT_H_

#include "layers_abstract.h"

namespace dlib
{

// ----------------------------------------------------------------------------------------

    template <
        long EMBEDDING_DIM,
        long NUM_HEADS,
        long NUM_KV_HEADS,
        long HEAD_DIM,
        long TPA_RANK
        >
    class differential_attention_
    {
        /*!
            REQUIREMENTS ON TEMPLATE ARGUMENTS
                - EMBEDDING_DIM > 0, HEAD_DIM > 0, TPA_RANK > 0
                - NUM_KV_HEADS > 0 and NUM_HEADS is a multiple of NUM_KV_HEADS
                - NUM_HEADS / NUM_KV_HEADS >= 2

            WHAT THIS OBJECT REPRESENTS
                This is an implementation of the EXAMPLE_COMPUTATIONAL_LAYER_ interface
                defined in layers_abstract.h: the attention of the hybrid decoders of the
                olala family, trainable, as one layer that carries its logic for training
                and for inference.  Its input and its output have the shape (batch, 1,
                tokens, EMBEDDING_DIM).  It joins three published mechanisms and two of
                that family:
                    - tensor product attention (Zhang et al.): the key, and the value, of
                      each of the NUM_KV_HEADS heads of a token is the mean of TPA_RANK
                      products of a factor of the head and a row of HEAD_DIM values, both
                      projections of the token (tt::tensor_products());
                    - a token shift: each key and each value leans on the one of the
                      previous token, before its own shift, in a share sigmoid(x W_shift) of
                      its head (tt::token_shift()); the first token of a sequence, after the
                      padding of network_context, has no previous one;
                    - normalized queries and keys (an RMS norm of each head, with a gamma of
                      HEAD_DIM values each), no position encoding, and queries that grow
                      with the logarithm of the positions they see, each head by a factor of
                      its own (tt::scale_head_rows()), the positions bounded by get_window()
                      when it is positive;
                    - scores scaled by get_attention_scale(), bounded by
                      cap*tanh(score/cap) when get_softcap() == cap > 0, masked by causality
                      and by the padding of network_context, then a softmax;
                    - differential attention (Ye et al.): the heads go by groups of
                      NUM_HEADS/NUM_KV_HEADS heads that read the same key and value head,
                      the last head of each group reading the noise that every other head of
                      the group gives up in the share sigmoid(x W_noise) of its token
                      (tt::differential_heads());
                    - a gate of each remaining value, silu(x W_gate + get_gate_bias()), then
                      the output projection.
                The prefill and incremental modes of network_context read one sequence: the
                prefill keeps its normalized keys, its values and the key and value of its
                last token before their shift, and each incremental call reads one token
                against them, so that a sequence read in pieces gives what it gives whole.
                The caches grow as needed: they do not slide.

                The parameters hold, in this order: W_q (EMBEDDING_DIM x NUM_HEADS*HEAD_DIM),
                the factors of the keys (EMBEDDING_DIM x NUM_KV_HEADS*TPA_RANK, then
                EMBEDDING_DIM x TPA_RANK*HEAD_DIM), those of the values (same shapes), the
                projections of the shifts of the keys and of the values and of the shares of
                the noise (EMBEDDING_DIM x NUM_KV_HEADS each), W_gate (EMBEDDING_DIM x OUT),
                W_o (OUT x EMBEDDING_DIM), the gammas of the queries and of the keys
                (HEAD_DIM each) and the factors of the heads (NUM_HEADS), OUT being
                NUM_KV_HEADS*(NUM_HEADS/NUM_KV_HEADS - 1)*HEAD_DIM.  The *_offset()
                functions give their places.  setup() draws the matrices by Glorot's
                uniform law and sets the gammas and the factors of the heads to 1.
        !*/

    public:

        differential_attention_(
        );
        /*!
            ensures
                - #get_eps() == 1e-6
                - #get_attention_scale() == 1/sqrt(HEAD_DIM)
                - #get_softcap() == 0
                - #get_window() == 0
                - #get_gate_bias() == 0
                - #get_learning_rate_multiplier() == 1
                - #get_weight_decay_multiplier() == 1
        !*/

        double get_eps() const;
        void set_eps(double val);
        float get_attention_scale() const;
        void set_attention_scale(float val);
        float get_softcap() const;
        void set_softcap(float val);
        long get_window() const;
        void set_window(long val);
        float get_gate_bias() const;
        void set_gate_bias(float val);
        /*!
            requires
                - set_eps(): val > 0; set_softcap(): val >= 0; set_window(): val >= 0
            ensures
                - The constants of the layer described above, serialized with it.
        !*/

        static constexpr size_t wq_offset();
        static constexpr size_t wa_k_offset();
        static constexpr size_t wb_k_offset();
        static constexpr size_t wa_v_offset();
        static constexpr size_t wb_v_offset();
        static constexpr size_t shift_k_offset();
        static constexpr size_t shift_v_offset();
        static constexpr size_t noise_offset();
        static constexpr size_t gate_offset();
        static constexpr size_t wo_offset();
        static constexpr size_t gamma_q_offset();
        static constexpr size_t gamma_k_offset();
        static constexpr size_t scaler_offset();
        static constexpr size_t parameter_count();

        void reset_kv_cache();
        long get_kv_cache_filled_len() const;
        /*!
            ensures
                - The caches of the prefill and incremental modes: forgotten, or the number
                  of positions they hold.
        !*/

        void clean(
        );
        /*!
            ensures
                - Releases what only lives between a forward pass and its backward pass,
                  and the caches.
        !*/

        double get_learning_rate_multiplier() const;
        double get_weight_decay_multiplier() const;
        void set_learning_rate_multiplier(double val);
        void set_weight_decay_multiplier(double val);

        template <typename SUBNET> void setup (const SUBNET& sub);
        template <typename SUBNET> void forward(const SUBNET& sub, resizable_tensor& output);
        template <typename SUBNET> void backward(const tensor& gradient_input, SUBNET& sub, tensor& params_grad);
        dpoint map_input_to_output(dpoint p) const;
        dpoint map_output_to_input(dpoint p) const;
        const tensor& get_layer_params() const;
        tensor& get_layer_params();
        /*!
            These functions are implemented as described in the EXAMPLE_COMPUTATIONAL_LAYER_
            interface.  backward() must follow the forward() of its batch, out of the
            incremental mode.
        !*/
    };

    template <long EMBEDDING_DIM, long NUM_HEADS, long NUM_KV_HEADS, long HEAD_DIM, long TPA_RANK, typename SUBNET>
    using differential_attention = add_layer<differential_attention_<EMBEDDING_DIM, NUM_HEADS, NUM_KV_HEADS, HEAD_DIM,
        TPA_RANK>, SUBNET>;

// ----------------------------------------------------------------------------------------

}

#endif // DLIB_DNN_DIFFERENTIAL_ATTENTION_ABSTRACT_H_
