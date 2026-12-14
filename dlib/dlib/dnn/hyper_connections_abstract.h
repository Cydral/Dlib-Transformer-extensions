// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#undef DLIB_DNN_HYPER_CONNECTIONS_ABSTRACT_H_
#ifdef DLIB_DNN_HYPER_CONNECTIONS_ABSTRACT_H_

#include "layers_abstract.h"

namespace dlib
{
    /*!
        Hyper-connections (Zhu et al., "Hyper-Connections", 2024) replace the residual stream of a
        decoder by STREAMS streams of the width of the embedding, as the qwen4 family has them:
            - hyper_expand copies the embedding of each token into each stream;
            - before each block, hyper_norm normalizes each stream of a token by its root mean
              square, hyper_mix weighs each value of each stream from the normalized streams through
              two projections of rank RANK, and gives the block the mean of the weighted streams;
            - after it, hyper_inject adds the output of the block to each stream, with a weight per
              stream from the normalized streams;
            - hyper_merge mixes the streams into the embedding of each token after the last block.
        The tensors have the shape (batch, 1, tokens, width): width is the embedding for the blocks
        and STREAMS times the embedding for the streams, stream after stream.  hyper_block puts a
        block behind them, as a template of one argument of the form template <typename SUBNET>
        using block = ...; hyper_block<4, 256, block, SUBNET> mixes 4 streams through a rank of 256.
    !*/

// ----------------------------------------------------------------------------------------

    template <long STREAMS>
    class hyper_expand_
    {
        /*!
            REQUIREMENTS ON TEMPLATE ARGUMENTS
                - STREAMS > 0

            WHAT THIS OBJECT REPRESENTS
                This is an implementation of the EXAMPLE_COMPUTATIONAL_LAYER_ interface defined in
                layers_abstract.h.  An input of shape (batch, 1, tokens, D) gives an output of shape
                (batch, 1, tokens, STREAMS*D) holding STREAMS copies of each row; the backward pass
                adds the gradients of the copies.  It has no parameters.
        !*/
    };

    template <long STREAMS, typename SUBNET>
    using hyper_expand = add_layer<hyper_expand_<STREAMS>, SUBNET>;

// ----------------------------------------------------------------------------------------

    template <long STREAMS>
    class hyper_norm_
    {
        /*!
            REQUIREMENTS ON TEMPLATE ARGUMENTS
                - STREAMS > 0

            WHAT THIS OBJECT REPRESENTS
                This is an implementation of the EXAMPLE_COMPUTATIONAL_LAYER_ interface defined in
                layers_abstract.h.  For an input of shape (batch, 1, tokens, STREAMS*D), each stream
                of D values of each token is divided by its root mean square, get_eps() added to the
                mean of the squares, then multiplied value by value by 1 plus the parameter of its
                place: the parameters, STREAMS*D of them, start at 0.  Its weight decay multiplier
                is 0 by default.
        !*/

    public:
        explicit hyper_norm_(double eps = 1e-6);
        double get_eps() const;
        double get_learning_rate_multiplier() const;
        double get_weight_decay_multiplier() const;
        void set_learning_rate_multiplier(double val);
        void set_weight_decay_multiplier(double val);
    };

    template <long STREAMS, typename SUBNET>
    using hyper_norm = add_layer<hyper_norm_<STREAMS>, SUBNET>;

// ----------------------------------------------------------------------------------------

    template <long STREAMS, long RANK>
    class hyper_mix_
    {
        /*!
            REQUIREMENTS ON TEMPLATE ARGUMENTS
                - STREAMS > 0
                - RANK > 0

            WHAT THIS OBJECT REPRESENTS
                This is an implementation of the EXAMPLE_COMPUTATIONAL_LAYER_ interface defined in
                layers_abstract.h.  For an input xn of shape (batch, 1, tokens, W), W == STREAMS*D,
                usually the output of hyper_norm:
                    weights = sigmoid(silu(xn*W_down/STREAMS)*W_up)
                    output = tt::hyper_mix() of xn weighted by weights, of shape (batch, 1, tokens, D)
                with W_down of W x RANK values and W_up of RANK x W values, in this order in the
                parameters, drawn at setup uniformly within 1/sqrt of their number of inputs.
        !*/

    public:
        alias_tensor_instance down_weights();
        alias_tensor_instance up_weights();
        /*!
            requires
                - setup() has run.
            ensures
                - return W_down and W_up as views of the parameters.
        !*/

        double get_learning_rate_multiplier() const;
        double get_weight_decay_multiplier() const;
        void set_learning_rate_multiplier(double val);
        void set_weight_decay_multiplier(double val);
    };

    template <long STREAMS, long RANK, typename SUBNET>
    using hyper_mix = add_layer<hyper_mix_<STREAMS, RANK>, SUBNET>;

// ----------------------------------------------------------------------------------------

    template <template <typename> class NORM_TAG, template <typename> class STREAM_TAG>
    class hyper_inject_
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                This is an implementation of the EXAMPLE_COMPUTATIONAL_LAYER_ interface defined in
                layers_abstract.h.  Its input y, of shape (batch, 1, tokens, D), is the output of a
                block; layer<STREAM_TAG>(sub) holds the streams x the block was given, of shape
                (batch, 1, tokens, S*D), and layer<NORM_TAG>(sub) the streams normalized xn, of the
                same shape.  With W_inject of S*D x S values, its parameters:
                    inject = 2*sigmoid(xn*W_inject/S)
                    output = tt::hyper_inject() of x, y and inject: y added to each stream with the
                             weight of the stream
                The output has the shape of x.  The backward pass adds the gradients of x and xn to
                the layers the tags name.
        !*/

    public:
        long get_streams() const;
        alias_tensor_instance inject_weights();
        double get_learning_rate_multiplier() const;
        double get_weight_decay_multiplier() const;
        void set_learning_rate_multiplier(double val);
        void set_weight_decay_multiplier(double val);
    };

    template <template <typename> class NORM_TAG, template <typename> class STREAM_TAG, typename SUBNET>
    using hyper_inject = add_layer<hyper_inject_<NORM_TAG, STREAM_TAG>, SUBNET>;

// ----------------------------------------------------------------------------------------

    template <typename SUBNET> using hyper_stream_tag = add_tag_layer<4401, SUBNET>;
    template <typename SUBNET> using hyper_norm_tag = add_tag_layer<4402, SUBNET>;

    template <long STREAMS, long RANK, template <typename> class BLOCK, typename SUBNET>
    using hyper_block = hyper_inject<hyper_norm_tag, hyper_stream_tag,
        BLOCK<hyper_mix<STREAMS, RANK, hyper_norm_tag<hyper_norm<STREAMS, hyper_stream_tag<SUBNET>>>>>>;
    /*!
        A block behind hyper-connections: the block receives the mix of the normalized streams of SUBNET
        and its output goes to each stream.  The block may not hold the two tags of the hyper-connections
        between its input and its output.
    !*/

    template <long STREAMS, long RANK, typename SUBNET>
    using hyper_merge = hyper_mix<STREAMS, RANK, hyper_norm<STREAMS, SUBNET>>;
    /*!
        The streams of SUBNET mixed into the embedding of each token, after the last block.
    !*/

// ----------------------------------------------------------------------------------------

}

#endif // DLIB_DNN_HYPER_CONNECTIONS_ABSTRACT_H_
