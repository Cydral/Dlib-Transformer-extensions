// Copyright (C) 2022  Davis E. King (davis@dlib.net)
// License: Boost Software License   See LICENSE.txt for the full license.
#undef DLIB_DNn_VISITORS_ABSTRACT_H_
#ifdef DLIB_DNn_VISITORS_ABSTRACT_H_

#include "input.h"
#include "layers.h"
#include "transformer.h"
#include "loss.h"

namespace dlib
{

// ----------------------------------------------------------------------------------------

    template <typename net_type>
    void set_all_bn_running_stats_window_sizes (
        const net_type& net,
        unsigned long new_window_size
    );
    /*!
        requires
            - new_window_size > 0
            - net_type is an object of type add_layer, add_loss_layer, add_skip_layer, or
              add_tag_layer.
        ensures
            - Sets the get_running_stats_window_size() field of all bn_ layers in net to
              new_window_size.
    !*/

// ----------------------------------------------------------------------------------------

    template <typename net_type>
    void disable_duplicative_biases (
        const net_type& net
    );
    /*!
        requires
            - net_type is an object of type add_layer, add_loss_layer, add_skip_layer, or
              add_tag_layer.
        ensures
            - Disables bias for all bn_, layer_norm_ and rms_norms_ inputs.
            - Sets the get_bias_learning_rate_multiplier() and get_bias_weight_decay_multiplier()
              to zero of all bn_, layer_norm_  and rms_norm_ inputs.
    !*/

// ----------------------------------------------------------------------------------------

    template <typename net_type>
    void fuse_layers (
        net_type& net
    );
    /*!
        requires
            - net_type is an object of type add_layer, add_loss_layer, add_skip_layer, or
              add_tag_layer.
            - net has been properly allocated, that is: count_parameters(net) > 0.
        ensures
            - Disables all the affine_ layers that have a convolution as an input.
            - Updates the convolution weights beneath the affine_ layers to produce the same
              output as with the affine_ layers enabled.
            - Disables all the relu_ layers that have a convolution as input.
            - Disables all the relu_ layers that have an affine_ layer as input, with a
              convolution as input.
            - Updates the convolution to apply a relu activation function, to produce the same
              output as with the relu_ layer enabled.
    !*/

// ----------------------------------------------------------------------------------------

    template <typename net_type>
    void net_to_xml (
        const net_type& net,
        std::ostream& out
    );
    /*!
        requires
            - net_type is an object of type add_layer, add_loss_layer, add_skip_layer, or
              add_tag_layer.
            - All layers in the net must provide to_xml() functions.
        ensures
            - Prints the given neural network object as an XML document to the given output
              stream.
    !*/

    template <typename net_type>
    void net_to_xml (
        const net_type& net,
        const std::string& filename
    );
    /*!
        requires
            - net_type is an object of type add_layer, add_loss_layer, add_skip_layer, or
              add_tag_layer.
            - All layers in the net must provide to_xml() functions.
        ensures
            - This function is just like the above net_to_xml(), except it writes to a file
              rather than an ostream.
    !*/

// ----------------------------------------------------------------------------------------

    template <typename net_type>
    dpoint input_tensor_to_output_tensor(
        const net_type& net,
        dpoint p 
    );
    /*!
        requires
            - net_type is an object of type add_layer, add_skip_layer, or add_tag_layer.
            - All layers in the net must provide map_input_to_output() functions.
        ensures
            - Given a dpoint (i.e. a row,column coordinate) in the input tensor given to
              net, this function returns the corresponding dpoint in the output tensor
              net.get_output().  This kind of mapping is useful when working with fully
              convolutional networks as you will often want to know what parts of the
              output feature maps correspond to what parts of the input.
            - If the network contains skip layers then any layers skipped over by the skip
              layer are ignored for the purpose of computing this coordinate mapping.  That
              is, if you walk the network from the output layer to the input layer, where
              each time you encounter a skip layer you jump to the layer indicated by the
              skip layer, you will visit exactly the layers in the network involved in the
              input_tensor_to_output_tensor() calculation. This behavior is useful since it
              allows you to compute some auxiliary DNN as a separate branch of computation
              that is separate from the main network's job of running some kind of fully
              convolutional network over an image.  For instance, you might want to have a
              branch in your network that computes some global image level
              summarization/feature.
    !*/

// ----------------------------------------------------------------------------------------

    template <typename net_type>
    dpoint output_tensor_to_input_tensor(
        const net_type& net,
        dpoint p  
    );
    /*!
        requires
            - net_type is an object of type add_layer, add_skip_layer, or add_tag_layer.
            - All layers in the net must provide map_output_to_input() functions.
        ensures
            - This function provides the reverse mapping of input_tensor_to_output_tensor().
              That is, given a dpoint in net.get_output(), what is the corresponding dpoint
              in the input tensor?
    !*/

// ----------------------------------------------------------------------------------------

    struct parameter_counts
    {
        size_t total;
        size_t active;
        operator size_t() const { return total; }
    };
    /*!
        WHAT THIS OBJECT REPRESENTS
            This structure holds parameter counts for a neural network:
            - total: all parameters in the network.
            - active: parameters used during forward pass (for sparse architectures like MoE).

            The implicit conversion to size_t returns total for backward compatibility.
    !*/

    template <typename net_type>
    parameter_counts count_parameters(
        const net_type& net
    );
    /*!
        requires
            - net_type is an object of type add_layer, add_loss_layer, add_skip_layer, or
              add_tag_layer.
        ensures
            - Returns the number of parameters in the network as a parameter_counts structure.
            - Counts parameters exposed by get_layer_params() on each layer.
            - If a layer implements internal_parameters(), adds it to total count.
            - If a layer implements active_parameters(), adds it to active count;
              otherwise uses internal_parameters() for both.
            - Can be implicitly converted to size_t (returns total) for backward compatibility.
    !*/

// ----------------------------------------------------------------------------------------

    template <typename net_type>
    void ensure_network_initialized(
        net_type& net,
        long seq_len = 10
    );
    /*!
        requires
            - net_type is a neural network object whose input layer accepts
              input<matrix<int,0,1>> (i.e. a transformer token-based network).
            - seq_len > 0
        ensures
            - Forces a dummy forward pass through net using a zero-filled token
              sequence of length seq_len, causing all layer to allocate their
              parameter tensors.
            - After this call, get_layer_params(), internal_parameters(), and
              active_parameters() return valid results on every layer in net.
            - The network state is otherwise unchanged; no training step occurs.
    !*/

    template <typename net_type>
    parameter_counts count_network_parameters(
        net_type& net,
        long seq_len = 10
    );
    /*!
        requires
            - net_type is a neural network object whose input layer accepts
              input<matrix<int,0,1>>.
            - seq_len > 0
        ensures
            - Calls ensure_network_initialized(net, seq_len) to guarantee all
              parameter tensors are allocated, then returns count_parameters(net).
            - This is a convenience function combining initialization and counting
              into a single call, safe to use on freshly constructed networks.
    !*/

// ----------------------------------------------------------------------------------------

    template <typename net_type, typename visitor>
    void visit_learnable_parameters (
        net_type& net,
        visitor v
    );
    /*!
        requires
            - net_type is an object of type add_layer, add_loss_layer, add_skip_layer, or
              add_tag_layer.
            - v is a function object with a signature equivalent to void(tensor& params).
        ensures
            - Calls v on the parameter tensor of every computational layer of net, as
              visit_layer_parameters() does, and also on every parameter tensor of the
              networks a layer holds: the two modules of hrm_, the transition network of
              adaptive_computation_time_, the gate and the experts of moe_ and the encoder of
              modality fusion, at any depth.
            - The order is the same for every network of a given type, so two such networks
              visited one after the other yield matching tensors at matching positions.
            - Tensors that are empty, a layer not set up yet or an expert never routed, are
              visited as well, which keeps the positions fixed.
            - A layer that reports internal_parameters() without offering any of the
              accessors above fails to compile, since its parameters would be skipped.
            - A table a layer trains by its own sparse updates outside its parameter tensor,
              the puzzle table of puzzle_embeddings_ for instance, is not visited.
    !*/

// ----------------------------------------------------------------------------------------

    class parameter_average
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                An exponential moving average of the learnable parameters of a network, the
                tensors visit_learnable_parameters() reaches. After each update the average
                becomes decay times itself plus (1 - decay) times the current parameters,
                which averages them over about 1/(1 - decay) updates.

                A network trained on a small set can overfit and turn unstable late in
                training. Measuring the average of its recent parameters smooths what is
                measured and kept, and the tiny recursive model reports that a decay of 0.999
                prevents the sharp collapse its reference showed on such sets.

                The averaged values live in this object and are exchanged with the network's
                own for the time of a measurement, so the network keeps a single set of
                parameters and its solvers stay untouched.
        !*/

    public:

        parameter_average (
        );
        /*!
            ensures
                - #get_decay() == 0.999
                - #empty() == true
        !*/

        explicit parameter_average (
            double decay
        );
        /*!
            requires
                - 0 <= decay < 1
            ensures
                - #get_decay() == decay
                - #empty() == true
        !*/

        double get_decay (
        ) const;

        void set_decay (
            double decay
        );
        /*!
            requires
                - 0 <= decay < 1
            ensures
                - #get_decay() == decay
        !*/

        bool empty (
        ) const;
        /*!
            ensures
                - returns true if no network has been recorded yet.
        !*/

        void clear (
        );
        /*!
            ensures
                - #empty() == true
        !*/

        template <typename net_type>
        void update (
            net_type& net
        );
        /*!
            ensures
                - if empty(), the average starts at the current parameters of net.
                - otherwise every averaged tensor becomes get_decay() times itself plus
                  (1 - get_decay()) times the matching parameters of net. A parameter tensor
                  that was empty when the average started and is allocated now starts at its
                  current values.
                - net is not modified.
            throws
                - dlib::error if the average was started on a network with other parameter
                  tensors.
        !*/

        template <typename net_type>
        void swap (
            net_type& net
        );
        /*!
            ensures
                - exchanges the averaged values with the parameters of net, so that net holds
                  the average and this object the parameters net held. Calling it a second
                  time restores both.
            throws
                - dlib::error if the average was started on a network with other parameter
                  tensors.
        !*/
    };

    void serialize(const parameter_average& item, std::ostream& out);
    void deserialize(parameter_average& item, std::istream& in);
    /*!
        provides serialization support, the decay and the averaged tensors included.
    !*/

// ----------------------------------------------------------------------------------------
// The learnable parameters of a network as one vector
// ----------------------------------------------------------------------------------------

    class visitor_parameter_layout
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                A visitor for visit_learnable_parameters() that appends a block to a
                parameter_layout for every non-empty tensor it visits, as many rows as the
                tensor has samples.
        !*/
    public:
        explicit visitor_parameter_layout (parameter_layout& layout);
        void operator() (tensor& t);
    };

    class visitor_get_parameters
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                A visitor that appends the values of every non-empty tensor it visits to a
                vector.
        !*/
    public:
        explicit visitor_get_parameters (std::vector<float>& values);
        void operator() (tensor& t);
    };

    class visitor_set_parameters
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                A visitor that writes consecutive values of a vector into every non-empty
                tensor it visits, and counts the values it used.
        !*/
    public:
        explicit visitor_set_parameters (const std::vector<float>& values);
        void operator() (tensor& t);
        size_t position () const;
    };

    template <typename net_type>
    parameter_layout get_parameter_layout (
        net_type& net
    );
    /*!
        requires
            - net_type is an object of type add_layer, add_loss_layer, add_skip_layer, or
              add_tag_layer.
            - the parameters of net are allocated, by a forward pass or a deserialization.
        ensures
            - returns the layout of the vector get_parameter_vector() builds: one block per
              non-empty tensor visit_learnable_parameters() reaches, in its order.
    !*/

    template <typename net_type>
    void get_parameter_vector (
        net_type& net,
        std::vector<float>& values
    );
    /*!
        requires
            - net_type is an object of type add_layer, add_loss_layer, add_skip_layer, or
              add_tag_layer.
        ensures
            - #values holds every learnable parameter of net, tensor after tensor, in the
              order of get_parameter_layout(net). Two networks of the same type and of the
              same allocation yield vectors that match position by position.
    !*/

    template <typename net_type>
    void set_parameter_vector (
        net_type& net,
        const std::vector<float>& values
    );
    /*!
        requires
            - net_type is an object of type add_layer, add_loss_layer, add_skip_layer, or
              add_tag_layer.
        ensures
            - writes values back into the learnable parameters of net, the inverse of
              get_parameter_vector().
        throws
            - dlib::error if values does not hold exactly as many values as net.
    !*/

    template <typename net_type>
    void accumulate_squared_gradients (
        net_type& net,
        std::vector<float>& accumulator,
        float weight = 1
    );
    /*!
        requires
            - net_type is an object of type add_layer, add_loss_layer, add_skip_layer, or
              add_tag_layer.
            - the parameter gradients of net were just computed, by
              compute_parameter_gradients() for instance, and not yet applied.
        ensures
            - adds weight times the square of every parameter gradient to accumulator, at
              the position of the parameter in get_parameter_vector(); accumulator is first
              set to zeros of that size when it has another size.
            - Averaged over steps, the accumulator estimates the diagonal of the empirical
              Fisher information that curvature_summary condenses.
            - The networks a layer holds (the modules of hrm_, the gate and the experts of
              moe_, an encoder) count with their gradients, in the order of their parameters;
              moe_ sets to zero the gradients of the experts a batch does not route.
        throws
            - dlib::error when a parameter tensor of net is reached by no gradient.
    !*/

// ----------------------------------------------------------------------------------------

// Low-rank adaptation across a network
// ----------------------------------------------------------------------------------------

    template <typename net_type>
    size_t configure_network_adapters(
        net_type& net,
        const adapter_plan& plan
    );
    /*!
        requires
            - net has been initialized, that is its parameter tensors are allocated
        ensures
            - Applies the plan to every layer that supports adaptation, leaving every other
              layer untouched, and returns how many layers ended up carrying an adapter.
            - Each layer reads the fields of the plan it understands, so the same plan can
              cover attention projections and feed-forward ones at once, and a layer left
              out of scope by the plan keeps its parameter blob unchanged.
            - Support is detected by expression rather than by layer type, so a layer that
              becomes adaptable joins in by declaring the same members, without any change
              here.
            - A rank of zero removes the adapters and returns each layer to its original
              parameter layout.
            - Must be called once the weights are in place: DoRA initializes its magnitudes
              from the column norms of the base, so an adapter configured on an untrained
              network would carry the norms of the random initialization instead.
    !*/

    template <typename net_type>
    size_t merge_network_adapters(
        net_type& net
    );
    /*!
        ensures
            - Folds every active adapter into the weights it adapts, deactivates it, and
              returns how many layers were merged.
            - Needed between two stages of a sequential fine-tuning, where resuming on
              saved adapters alone would leave the base exactly where the previous stage
              left it, and needed again to export an adapted model at no inference cost.
    !*/

    struct trainable_counts
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                What an optimizer step can actually move in a network.

            FIELDS
                total          - every parameter of the network
                trainable      - those a step can move
                adapter        - those belonging to low-rank adapters
                adapted_layers - how many layers carry an active adapter

            METHODS
                trainable_fraction() - trainable over total
                describe()           - human-readable summary
        !*/
    };

    template <typename net_type>
    trainable_counts count_trainable_parameters(
        const net_type& net
    );
    /*!
        ensures
            - Returns the trainable breakdown of net, counting for each computational layer
              its adapter parameters when it carries an active adapter, its whole parameter
              blob when its learning-rate multiplier is non-zero, and nothing otherwise.
            - An adapted layer keeps a non-zero multiplier, since that is what lets its
              adapter blocks move; its frozen regions have their gradient zeroed in the
              layer's own backward, which is why they do not count as trainable here.
            - A parameter-efficient method is worth its name only if a small fraction of
              the network moves, and nothing in a training log says whether the freezing
              took. Reading this before a run costs nothing; discovering an hour later that
              the whole model was trainable costs the run.
    !*/

    template <typename net_type>
    void freeze_all_but_adapters(
        net_type& net
    );
    /*!
        ensures
            - Sets the learning-rate and weight-decay multipliers of every computational
              layer to zero, except those carrying an active adapter, which keep theirs.
            - The multiplier applies to a whole layer, so it cannot separate an adapter
              from the frozen weights sharing its parameter blob; that separation is the
              layer's own responsibility and happens in its backward.
    !*/

// ----------------------------------------------------------------------------------------

    template <typename layer_type>
    void set_learning_rate(
        layer_type& layer,
        double lr
    );
    /*!
        requires
            - lr >= 0
        ensures
            - If layer implements set_learning_rate(), calls it with lr.
            - Otherwise, does nothing.
            - This is used to propagate learning rates to layers with internal subnetworks.
    !*/

    template <typename layer_type>
    double get_learning_rate(
        const layer_type& layer
    );
    /*!
        ensures
            - If layer implements get_learning_rate(), returns its value.
            - Otherwise, returns -1.0.
    !*/

    template <typename net_type>
    void set_all_learning_rates(
        net_type& net,
        double lr
    );
    /*!
        requires
            - lr >= 0
            - net_type is an object of type add_layer, add_loss_layer, add_skip_layer, or
              add_tag_layer.
        ensures
            - Calls set_learning_rate(layer, lr) on each computational layer in net.
            - This propagates the learning rate to layers with internal subnetworks
              (e.g., ACT, MoE) that manage their own parameter updates.
    !*/

    template <size_t begin, size_t end, typename net_type>
    void set_learning_rates_range(
        net_type& net,
        double lr
    );
    /*!
        requires
            - lr >= 0
            - begin <= end <= net_type::num_layers
            - net_type is an object of type add_layer, add_loss_layer, add_skip_layer, or
              add_tag_layer.
        ensures
            - Calls set_learning_rate(layer, lr) on computational layers in the range
              [begin, end) of net.
    !*/

// ----------------------------------------------------------------------------------------

    template<typename net_type>
    void set_all_learning_rate_multipliers(
        net_type& net,
        double learning_rate_multiplier
    );
    /*!
        requires
            - net_type is an object of type add_layer, add_loss_layer, add_skip_layer, or
              add_tag_layer.
            - learning_rate_multiplier >= 0
        ensures
            - Sets all learning_rate_multipliers and bias_learning_rate_multipliers in net
              to learning_rate_multiplier.
    !*/

// ----------------------------------------------------------------------------------------

    template <size_t begin, size_t end, typename net_type>
    void set_learning_rate_multipliers_range(
        net_type& net,
        double learning_rate_multiplier
    );
    /*!
        requires
            - net_type is an object of type add_layer, add_loss_layer, add_skip_layer, or
              add_tag_layer.
            - learning_rate_multiplier >= 0
            - begin <= end <= net_type::num_layers
        ensures
            - Loops over the layers in the range [begin,end) in net and calls
              set_learning_rate_multiplier on them with the value of
              learning_rate_multiplier.
    !*/

// ----------------------------------------------------------------------------------------

    template <typename net_type>
    void net_to_dot (
        const net_type& net,
        std::ostream& out
    );
    /*!
        requires
            - net_type is an object of type add_layer, add_loss_layer, add_skip_layer, or
              add_tag_layer.
        ensures
            - Prints the given neural network object as an DOT document to the given output
              stream.
            - The contents of #out can be used by the dot program from Graphviz to export
              the network diagram to any supported format.
    !*/

    template <typename net_type>
    void net_to_dot (
        const net_type& net,
        const std::string& filename
    );
    /*!
        requires
            - net_type is an object of type add_layer, add_loss_layer, add_skip_layer, or
              add_tag_layer.
        ensures
            - This function is just like the above net_to_dot(), except it writes to a file
              rather than an ostream.
    !*/
}

#endif // DLIB_DNn_VISITORS_ABSTRACT_H_
