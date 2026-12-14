// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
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


// ----------------------------------------------------------------------------------------

    template <
        long EMBEDDING_DIM_,
        long HEADS_,
        long CHANNELS_,
        long STATE_,
        long RANK_,
        long ROTATED_
        >
    class mamba3_
    {
        /*!
            REQUIREMENTS ON TEMPLATE ARGUMENTS
                - EMBEDDING_DIM_ > 0, HEADS_ > 0, CHANNELS_ > 0, RANK_ > 0
                - STATE_ >= 2 and STATE_ is even
                - 0 <= ROTATED_ <= STATE_ / 2

            WHAT THIS OBJECT REPRESENTS
                This is an implementation of the EXAMPLE_COMPUTATIONAL_LAYER_ interface
                defined above: the Mamba-3 mixer of the hybrid decoders of the olala family
                (Gu and Dao's state space layers in their third version, with several inputs
                and outputs, the trapezoid rule and rotated states), as one layer that
                carries all its logic for training and for inference, between its two
                projections. Its input and its output have the shape (batch, 1, tokens,
                EMBEDDING_DIM_).

                For each token, an input projection gives, for each of the HEADS_ heads, a
                gate and an input for each of its CHANNELS_ channels, a step, a decay and a
                trapezoid weight (INPUTS values), and a second projection gives the RANK_
                input rows and RANK_ output rows of STATE_ values the heads share, then
                ROTATED_ turns (DYNAMICS values). Each channel keeps a state of STATE_
                values, updated token after token as tt::mamba3_step() describes:
                    s = alpha s + sum over r of (gamma x mx[r] k[r] + beta x' mx[r] k'[r])
                with alpha = exp(A dt) < 1, so that the state is a summary of bounded size of
                everything read so far, whatever the number of tokens; the output of each
                channel, gated, then goes through the output projection.

                The recurrence of every sequence of a batch goes through one call of
                tt::mamba3_step(), on the device when there is one, with the kernels of
                avx2_kernels.h on a processor that runs them. In the training mode of
                network_context, that call keeps the state of each sequence every
                get_checkpoint_interval() tokens, and backward() computes the exact
                gradients of the parameters and of the input by backpropagation through
                time with tt::mamba3_step_gradient(), each run of tokens between two
                checkpoints computed again from the first. In the prefill and incremental
                modes the layer keeps the state of each sequence (get_state(), in the
                layout of tt::mamba3_step()) between calls, so that a sequence read in
                pieces gives what it gives whole.

                The steps that the padding of network_context marks at the start of a
                sequence enter as zeros: they leave the states at zero and the angles where
                they are, and add nothing to the output.

                The parameters hold, in this order: the input projection (EMBEDDING_DIM_ x
                INPUTS), the projection of the dynamics (EMBEDDING_DIM_ x DYNAMICS), the
                output projection (HEADS_*CHANNELS_ x EMBEDDING_DIM_), then the constants of
                the layer in the layout tt::mamba3_step() reads: the weights of the
                normalization of the input rows then of the output rows (2 x STATE_), the
                biases of the rows of each head (HEADS_ x 2 RANK_ x STATE_), the biases of
                the steps then the direct weights of the heads (2 x HEADS_), the factors of
                the inputs then of the gates (HEADS_ x 2 RANK_ x CHANNELS_) and the factors of
                the outputs (HEADS_ x RANK_ x CHANNELS_). setup() draws the projections
                uniformly, the steps between 0.001 and 0.1 behind the softplus, and sets the
                weights of the normalizations, the biases of the rows, the direct weights and
                the factors of the inputs and of the gates to 1, the factors of the outputs
                to 1/RANK_.
        !*/

    public:
        static constexpr long INPUTS = HEADS_ * (2 * CHANNELS_ + 3);
        static constexpr long DYNAMICS = 2 * RANK_ * STATE_ + ROTATED_;
        static constexpr long OUTPUTS = HEADS_ * CHANNELS_;
        // The values a sequence keeps, as tt::mamba3_step() lays them out.
        static constexpr long STATE_SIZE = HEADS_ * ROTATED_ + HEADS_ * CHANNELS_ * STATE_ +
            HEADS_ * RANK_ * STATE_ + HEADS_ * CHANNELS_;

        explicit mamba3_(
            double eps = 1e-5,
            long checkpoint_interval = 32
        );
        /*!
            requires
                - eps > 0, checkpoint_interval > 0
            ensures
                - eps is the epsilon of the normalization of the rows; checkpoint_interval
                  the number of tokens between two kept states in training.
                - #get_learning_rate_multiplier() == 1
                - #get_weight_decay_multiplier() == 1
        !*/

        double get_eps() const;
        long get_checkpoint_interval() const;
        double get_learning_rate_multiplier() const;
        double get_weight_decay_multiplier() const;
        void set_learning_rate_multiplier(double val);
        void set_weight_decay_multiplier(double val);

        void reset_state();
        const tensor& get_state() const;
        /*!
            ensures
                - The state the prefill and incremental modes keep, one row of STATE_SIZE
                  values per sequence; reset_state() forgets it.
        !*/

        alias_tensor_instance input_weights();
        alias_tensor_instance dynamics_weights();
        alias_tensor_instance output_weights();
        alias_tensor_instance norm_weights();
        alias_tensor_instance row_biases();
        alias_tensor_instance head_constants();
        alias_tensor_instance channel_factors();
        alias_tensor_instance output_factors();
        /*!
            requires
                - setup() has run
            ensures
                - The blocks of the parameters, for the loaders of trained weights, the
                  constants in the layout tt::mamba3_step() reads.
        !*/

        template <typename SUBNET> void setup (const SUBNET& sub);
        template <typename SUBNET> void forward(const SUBNET& sub, resizable_tensor& output);
        template <typename SUBNET> void backward(const tensor& gradient_input, SUBNET& sub, tensor& params_grad);
        dpoint map_input_to_output(dpoint p) const;
        dpoint map_output_to_input(dpoint p) const;
        const tensor& get_layer_params() const;
        tensor& get_layer_params();
        void clean();
        /*!
            These functions are implemented as described in the EXAMPLE_COMPUTATIONAL_LAYER_
            interface. backward() requires that the last forward() ran in the training mode
            of network_context.
        !*/
    };

    template <long EMBEDDING_DIM, long HEADS, long CHANNELS, long STATE, long RANK, long ROTATED, typename SUBNET>
    using mamba3 = add_layer<mamba3_<EMBEDDING_DIM, HEADS, CHANNELS, STATE, RANK, ROTATED>, SUBNET>;

// ----------------------------------------------------------------------------------------

}

#endif // DLIB_DNN_LINEAR_ATTENTION_ABSTRACT_H_
