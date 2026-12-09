// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#undef DLIB_DNN_LINEAR_ATTENTION_ABSTRACT_H_
#ifdef DLIB_DNN_LINEAR_ATTENTION_ABSTRACT_H_

#include "layers_abstract.h"

namespace dlib
{

// ----------------------------------------------------------------------------------------

    template <long KERNEL, long DILATION = 1, bool SILU = false>
    class causal_conv1d_
    {
        /*!
            REQUIREMENTS ON TEMPLATE ARGUMENTS
                - KERNEL > 0
                - DILATION > 0

            WHAT THIS OBJECT REPRESENTS
                This is an implementation of the EXAMPLE_COMPUTATIONAL_LAYER_ interface
                defined in layers_abstract.h.  It is the depthwise causal convolution
                of the short convolutions of the linear attention layers: each channel
                of a sequence of shape (batch, 1, steps, channels) is convolved with
                its own KERNEL taps, DILATION steps apart, over the current step and
                the steps before it (tt::causal_conv1d()).  With SILU, the output goes
                through silu(x) = x*sigmoid(x).

                In the prefill and incremental modes of the network context, the layer
                keeps the last (KERNEL-1)*DILATION steps of each sequence and reads
                them before the next steps: a sequence fed in pieces gives what it
                gives whole.  The prefill mode, a change of the batch size and a
                request of network_context::request_kv_cache_clear() start from zeros.

                The parameters hold the taps of each channel, channel after channel,
                drawn at setup uniformly in [-1/sqrt(KERNEL), 1/sqrt(KERNEL)].
        !*/

    public:
        causal_conv1d_(
        );
        /*!
            ensures
                - #get_learning_rate_multiplier() == 1
                - #get_weight_decay_multiplier() == 1
        !*/

        long get_channels() const;
        /*!
            ensures
                - returns the number of channels of the input, known once setup() has run.
        !*/

        long history_length() const;
        /*!
            ensures
                - returns (KERNEL-1)*DILATION, the steps the layer keeps between calls.
        !*/

        void reset_state();
        /*!
            ensures
                - forgets the steps kept for the next call.
        !*/

        const tensor& get_history() const;
        /*!
            ensures
                - returns the steps kept for the next call, of shape (batch, 1,
                  history_length(), channels), or an empty tensor.
        !*/

        double get_learning_rate_multiplier() const;
        double get_weight_decay_multiplier() const;
        void set_learning_rate_multiplier(double val);
        void set_weight_decay_multiplier(double val);

        template <typename SUBNET> void setup (const SUBNET& sub);
        template <typename SUBNET> void forward(const SUBNET& sub, resizable_tensor& output);
        template <typename SUBNET> void backward(const tensor& gradient_input, SUBNET& sub, tensor& params_grad);
        void clean();
        dpoint map_input_to_output(dpoint p) const;
        dpoint map_output_to_input(dpoint p) const;
        const tensor& get_layer_params() const;
        tensor& get_layer_params();
        /*!
            These functions are implemented as described in the EXAMPLE_COMPUTATIONAL_LAYER_
            interface.  The steps kept by the prefill and incremental modes are constants of
            the backward pass.
        !*/
    };

    template <long KERNEL, long DILATION, bool SILU, typename SUBNET>
    using causal_conv1d = add_layer<causal_conv1d_<KERNEL, DILATION, SILU>, SUBNET>;

// ----------------------------------------------------------------------------------------

    enum class delta_output_gate
    {
        sigmoid,
        silu
    };

    template <long EMBEDDING_DIM, long KEY_HEADS, long KEY_DIM, long VALUE_HEADS, long VALUE_DIM,
        long CONV_KERNEL = 4, delta_output_gate GATE = delta_output_gate::sigmoid>
    class gated_deltanet_
    {
        /*!
            REQUIREMENTS ON TEMPLATE ARGUMENTS
                - All the dimensions are positive.
                - VALUE_HEADS % KEY_HEADS == 0

            WHAT THIS OBJECT REPRESENTS
                This is an implementation of the EXAMPLE_COMPUTATIONAL_LAYER_ interface
                defined in layers_abstract.h.  It is the gated delta network of the
                hybrid decoders of the qwen3-next and qwen4 families (Yang, Kautz and
                Hatamizadeh, "Gated Delta Networks: Improving Mamba2 with Delta Rule",
                2024), a linear attention whose state forgets through a gate and
                writes through the delta rule.  For an input x of shape (batch, 1,
                tokens, EMBEDDING_DIM):
                    - qkv = silu(causal convolution of x*W_qkv, CONV_KERNEL taps): the
                      queries and keys of KEY_HEADS heads of KEY_DIM values, then the
                      values of VALUE_HEADS heads of VALUE_DIM values;
                    - [a, b] = x*W_ab, then g = -exp(A_log)*softplus(a + dt_bias) and
                      beta = sigmoid(b) for each value head (tt::delta_rule_gates());
                    - o = the recurrence of tt::gated_delta_rule() over qkv, the queries
                      and keys normalized to unit length and the queries scaled by
                      1/sqrt(KEY_DIM);
                    - each head of o normalized by its root mean square (get_eps() added
                      to the mean of the squares), multiplied by the weights of the
                      normalization and by sigmoid(x*W_z), or silu(x*W_z) with
                      delta_output_gate::silu;
                    - the output is that, of VALUE_HEADS*VALUE_DIM values, times W_o.
                The output has the shape of the input.

                The prefill and incremental modes of the network context keep the state
                of the recurrence and the last steps of the convolution of each
                sequence, from which the next call starts: a sequence fed in pieces gives
                what it gives whole.  The prefill mode, a change of the batch size and a
                request of network_context::request_kv_cache_clear() start from zeros.
                The steps the padding of the network context marks at the start of a
                sequence enter as zeros, which leave the state at zero.

                The forward pass of the training mode keeps the state of the recurrence
                every get_checkpoint_interval() tokens; the backward pass computes the
                tokens between two of them again.  The backward pass follows a forward
                pass in the training mode.

                The parameters hold, in this order: W_qkv (EMBEDDING_DIM x
                CONV_CHANNELS), W_z (EMBEDDING_DIM x VALUE_WIDTH), W_ab (EMBEDDING_DIM x
                2*VALUE_HEADS, the inputs of the decays then the logits of the
                strengths), the taps of the convolution (CONV_CHANNELS x CONV_KERNEL),
                A_log (VALUE_HEADS), dt_bias (VALUE_HEADS), the weights of the
                normalization less 1 (VALUE_DIM), and W_o (VALUE_WIDTH x EMBEDDING_DIM).
                The weights of the normalization are kept as their differences from 1,
                which weight decay draws toward 0; the other parameters take the weight
                decay of the layer as they are.
        !*/

    public:
        static constexpr long CONV_CHANNELS = 2*KEY_HEADS*KEY_DIM + VALUE_HEADS*VALUE_DIM;
        static constexpr long VALUE_WIDTH = VALUE_HEADS*VALUE_DIM;

        gated_deltanet_(
        );
        /*!
            ensures
                - #get_eps() == 1e-6
                - #get_checkpoint_interval() == 32
                - #get_learning_rate_multiplier() == 1
                - #get_weight_decay_multiplier() == 1
        !*/

        double get_eps() const;
        void set_eps(double e);
        /*!
            requires
                - e > 0
            ensures
                - the epsilon of the normalization of the heads.
        !*/

        long get_checkpoint_interval() const;
        void set_checkpoint_interval(long n);
        /*!
            requires
                - n > 0
            ensures
                - the tokens between two states kept by the forward pass of the training.
                  The memory of these states grows with tokens/n, that of the backward pass
                  with n.
        !*/

        void reset_state();
        const tensor& get_state() const;
        const tensor& get_conv_history() const;
        /*!
            ensures
                - reset_state() forgets what the prefill and incremental modes keep: the
                  state of the recurrence, of shape (batch, VALUE_HEADS, KEY_DIM,
                  VALUE_DIM), and the last steps of the convolution, of shape (batch, 1,
                  CONV_KERNEL-1, CONV_CHANNELS).
        !*/

        alias_tensor_instance qkv_weights();
        alias_tensor_instance gate_weights();
        alias_tensor_instance decay_weights();
        alias_tensor_instance conv_weights();
        alias_tensor_instance decay_rates();
        alias_tensor_instance step_biases();
        alias_tensor_instance norm_weights();
        alias_tensor_instance output_weights();
        /*!
            requires
                - setup() has run.
            ensures
                - return W_qkv, W_z, W_ab, the taps of the convolution, A_log, dt_bias, the
                  weights of the normalization less 1 and W_o, as views of the parameters,
                  for the loaders of trained weights.
        !*/

        double get_learning_rate_multiplier() const;
        double get_weight_decay_multiplier() const;
        void set_learning_rate_multiplier(double val);
        void set_weight_decay_multiplier(double val);

        template <typename SUBNET> void setup (const SUBNET& sub);
        template <typename SUBNET> void forward(const SUBNET& sub, resizable_tensor& output);
        template <typename SUBNET> void backward(const tensor& gradient_input, SUBNET& sub, tensor& params_grad);
        void clean();
        dpoint map_input_to_output(dpoint p) const;
        dpoint map_output_to_input(dpoint p) const;
        const tensor& get_layer_params() const;
        tensor& get_layer_params();
        /*!
            These functions are implemented as described in the EXAMPLE_COMPUTATIONAL_LAYER_
            interface.
        !*/
    };

    template <long EMBEDDING_DIM, long KEY_HEADS, long KEY_DIM, long VALUE_HEADS, long VALUE_DIM, typename SUBNET>
    using gated_deltanet = add_layer<gated_deltanet_<EMBEDDING_DIM, KEY_HEADS, KEY_DIM, VALUE_HEADS, VALUE_DIM>,
        SUBNET>;

// ----------------------------------------------------------------------------------------

}

#endif // DLIB_DNN_LINEAR_ATTENTION_ABSTRACT_H_
