// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#undef DLIB_DNN_EXPERTS_ABSTRACT_H_
#ifdef DLIB_DNN_EXPERTS_ABSTRACT_H_

#include "layers_abstract.h"

namespace dlib
{

// ----------------------------------------------------------------------------------------

    enum class expert_gating
    {
        sigmoid,
        softmax
    };
    /*!
        WHAT THIS ENUM REPRESENTS
            How the router of a mixture scores the experts of a row:
              - sigmoid: each expert by the sigmoid of its logit (the hybrid decoders of the
                         olala family);
              - softmax: the experts together by the softmax of their logits (the qwen4
                         family).
    !*/

    enum class expert_activation
    {
        squared_relu,
        swiglu
    };
    /*!
        WHAT THIS ENUM REPRESENTS
            The unit of an expert between its matrices:
              - squared_relu: max(x W_up, 0)^2, then W_down;
              - swiglu:       silu(x W_gate) * (x W_up), then W_down.
    !*/

// ----------------------------------------------------------------------------------------

    template <
        long EMBEDDING_DIM,
        long NUM_EXPERTS,
        long TOP_K,
        long EXPERT_HIDDEN,
        long LATENT_DIM,
        expert_gating GATING,
        expert_activation ACTIVATION
        >
    class routed_experts_
    {
        /*!
            REQUIREMENTS ON TEMPLATE ARGUMENTS
                - EMBEDDING_DIM > 0, EXPERT_HIDDEN > 0, LATENT_DIM >= 0
                - 0 < NUM_EXPERTS <= 1024
                - 0 < TOP_K <= NUM_EXPERTS and TOP_K <= 64

            WHAT THIS OBJECT REPRESENTS
                This is an implementation of the EXAMPLE_COMPUTATIONAL_LAYER_ interface
                defined in layers_abstract.h: a mixture of experts whose router chooses the
                experts of each row, a token of a sequence, where moe_ chooses them for a
                whole sample.  Its input and its output have the same shape, any shape whose
                nc() is EMBEDDING_DIM: each group of EMBEDDING_DIM values is a row, routed on
                its own.

                For a row x:
                    - the router gives the logits x W_router of the NUM_EXPERTS experts, and
                      their scores by GATING (tt::sigmoid() or tt::softmax());
                    - the TOP_K experts of the largest scores, once the selection bias of each
                      expert is added (get_selection_bias(), zero unless set), are chosen by
                      tt::expert_select(), each with its score as weight, divided by the sum of
                      the scores of the chosen experts when get_normalize() is true, times
                      get_weights_scale();
                    - with LATENT_DIM > 0 the experts read x W_down, a projection to a latent
                      space of LATENT_DIM values, and their weighted sum goes back through
                      W_up; otherwise they read x and their weighted sum is the output;
                    - an expert computes ACTIVATION between its first matrices and W_down.
                The experts of the hybrid decoders of the olala family are latent_experts,
                those of the qwen4 family token_experts.  The shared expert of these families
                reads the row beside the routed experts: a network adds it with the layers of
                the library, as hybrid_transformer::latent_moe and hybrid_transformer::token_moe do.

                The forward pass sorts the choices by expert on the host, the one place it
                waits for the device: it reads the TOP_K integer choices of each row, then
                writes the indices of the sorted rows, which reach the device on their first
                use there.  The products of each expert run on its rows alone, gathered and
                scattered back by tt::gather_rows(), tt::mix_rows() and their gradients; an
                expert no row chose costs nothing and receives a gradient of zero.

                The load of the experts is balanced, in training, by either of two means, or
                both:
                    - a loss whose weight is get_balance_loss_weight(), the weight times
                      NUM_EXPERTS times the sum over the experts of their share of the
                      choices and their mean score, whose gradient reaches the router
                      (tt::expert_select_gradient()); get_balance_loss() gives its value;
                    - the selection bias, moved at the end of each backward pass by
                      get_bias_update_rate(), up for the experts chosen less than the mean,
                      down for the others, which changes the choices and not the weights; a
                      forward pass alone, as in inference, leaves it as it is.
                The selection bias is a state of the layer, serialized with it, outside its
                parameters: the solver does not move it.
        !*/

    public:

        routed_experts_(
        );
        /*!
            ensures
                - #get_normalize() == true
                - #get_weights_scale() == 1
                - #get_balance_loss_weight() == 0
                - #get_bias_update_rate() == 0
                - #get_learning_rate_multiplier() == 1
                - #get_weight_decay_multiplier() == 1
        !*/

        bool get_normalize() const;
        void set_normalize(bool val);
        float get_weights_scale() const;
        void set_weights_scale(float val);
        /*!
            ensures
                - The weights of the chosen experts of a row are their scores, divided by
                  the sum of these scores when get_normalize(), times get_weights_scale().
        !*/

        double get_balance_loss_weight() const;
        void set_balance_loss_weight(double val);
        double get_bias_update_rate() const;
        void set_bias_update_rate(double val);
        /*!
            requires
                - val >= 0
            ensures
                - The two means of balancing the load of the experts described above; 0
                  turns a means off.
        !*/

        const tensor& get_selection_bias() const;
        tensor& get_selection_bias();
        /*!
            ensures
                - The bias added to the score of each expert for its choice, NUM_EXPERTS
                  values; the non-const form creates it, at zero, when the layer has none
                  yet.  A loader of trained weights writes it there.
        !*/

        const std::vector<float>& get_load() const;
        /*!
            ensures
                - The share of the choices each expert received in the last forward pass.
        !*/

        double get_balance_loss() const;
        /*!
            ensures
                - The value of the loss that balances the experts over the last forward
                  pass, 0 when its weight is 0.
        !*/

        static constexpr size_t router_offset();
        static constexpr size_t latent_down_offset();
        static constexpr size_t latent_up_offset();
        static constexpr size_t expert_up_offset(long e);
        static constexpr size_t expert_gate_offset(long e);
        static constexpr size_t expert_down_offset(long e);
        static constexpr size_t parameter_count();
        /*!
            ensures
                - The places of the matrices in the parameters, each a row-major matrix of
                  its rows and columns: W_router (EMBEDDING_DIM x NUM_EXPERTS), W_down
                  (EMBEDDING_DIM x LATENT_DIM) and W_up (LATENT_DIM x EMBEDDING_DIM) when
                  LATENT_DIM > 0, then for each expert e its W_up (D x EXPERT_HIDDEN), its
                  W_gate (D x EXPERT_HIDDEN) with swiglu, and its W_down (EXPERT_HIDDEN x
                  D), D being LATENT_DIM when it is positive and EMBEDDING_DIM otherwise.
        !*/

        void clean(
        );
        /*!
            ensures
                - Releases what only lives between a forward pass and its backward pass.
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
            interface.  backward() must follow the forward() of its batch.
        !*/
    };

    template <long EMBEDDING_DIM, long NUM_EXPERTS, long TOP_K, long EXPERT_HIDDEN, long LATENT_DIM,
        expert_gating GATING, expert_activation ACTIVATION, typename SUBNET>
    using routed_experts = add_layer<routed_experts_<EMBEDDING_DIM, NUM_EXPERTS, TOP_K, EXPERT_HIDDEN, LATENT_DIM,
        GATING, ACTIVATION>, SUBNET>;

    template <long EMBEDDING_DIM, long NUM_EXPERTS, long TOP_K, long EXPERT_HIDDEN, long LATENT_DIM, typename SUBNET>
    using latent_experts = routed_experts<EMBEDDING_DIM, NUM_EXPERTS, TOP_K, EXPERT_HIDDEN, LATENT_DIM,
        expert_gating::sigmoid, expert_activation::squared_relu, SUBNET>;

    template <long EMBEDDING_DIM, long NUM_EXPERTS, long TOP_K, long EXPERT_HIDDEN, typename SUBNET>
    using token_experts = routed_experts<EMBEDDING_DIM, NUM_EXPERTS, TOP_K, EXPERT_HIDDEN, 0,
        expert_gating::softmax, expert_activation::swiglu, SUBNET>;

// ----------------------------------------------------------------------------------------

}

#endif // DLIB_DNN_EXPERTS_ABSTRACT_H_
