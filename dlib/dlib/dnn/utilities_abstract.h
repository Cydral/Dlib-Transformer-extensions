// Copyright (C) 2016  Davis E. King (davis@dlib.net)
// License: Boost Software License   See LICENSE.txt for the full license.
#undef DLIB_DNn_UTILITIES_ABSTRACT_H_
#ifdef DLIB_DNn_UTILITIES_ABSTRACT_H_

#include "core_abstract.h"
#include "../geometry/vector_abstract.h"

namespace dlib
{

// ----------------------------------------------------------------------------------------

    double log1pexp(
        double x
    );
    /*!
        ensures
            - returns log(1+exp(x))
              (except computes it using a numerically accurate method)
    !*/

// ----------------------------------------------------------------------------------------

    void randomize_parameters (
        tensor& params,
        unsigned long num_inputs_and_outputs,
        dlib::rand& rnd
    );
    /*!
        ensures
            - This function assigns random values into params based on the given random
              number generator.  In particular, it uses the parameter initialization method
              of formula 16 from the paper "Understanding the difficulty of training deep
              feedforward neural networks" by Xavier Glorot and Yoshua Bengio.
            - It is assumed that the total number of inputs and outputs from the layer is
              num_inputs_and_outputs.  That is, you should set num_inputs_and_outputs to
              the sum of the dimensionalities of the vectors going into and out of the
              layer that uses params as its parameters.
    !*/

    void randomize_parameters_truncated_normal (
        tensor& params,
        double deviation,
        dlib::rand& rnd
    );
    /*!
        requires
            - deviation >= 0
        ensures
            - Assigns to every element of params a value drawn from a normal law of mean
              zero truncated at two deviations, scaled so that the values have the given
              deviation. This is the truncated normal initialization of JAX and Flax,
              which the reference implementation of the Hierarchical Reasoning Model uses.
    !*/

    enum class weight_init
    {
        glorot_uniform,
        truncated_lecun_normal
    };
    /*!
        WHAT THIS ENUM REPRESENTS
            How a projection layer draws its weights when it is set up.
              - glorot_uniform:         randomize_parameters(), the default of the
                                        library.
              - truncated_lecun_normal: randomize_parameters_truncated_normal() with a
                                        deviation of one over the square root of the
                                        input width.
            Biases start at zero in both cases.
    !*/

// ----------------------------------------------------------------------------------------

    template <typename LayerType>
    class layer_helper
    {
        /*!
            REQUIREMENTS ON LayerType
                - LayerType is default-constructible.
                - LayerType implements the layer interface used by add_layer<>:
                  template <typename SUBNET> void setup(const SUBNET& sub);
                  template <typename SUBNET> void forward(const SUBNET& sub, resizable_tensor& output);
                  template <typename SUBNET> void backward(const tensor& gradient_input,
                                                           SUBNET& sub,
                                                           tensor& params_grad);
                - In setup() and forward(), LayerType reads only sub.get_output() from the
                  SUBNET argument; it does not require access to deeper layers via layer<>().
                - In backward(), LayerType writes to sub.get_gradient_input(); the
                  params_grad argument is ignored (LayerType is parameter-free or its
                  parameters are managed internally without participating in the host
                  layer's parameter optimization).

            WHAT THIS OBJECT REPRESENTS
                This object is a generic adapter that lets you reuse any parameter-free
                Dlib layer as a sub-component inside another layer's forward/backward
                implementation, without having to hand-roll a SUBNET-like wrapper for
                each call site.

                The motivating use case is a fused composite layer (e.g. a
                grouped-query attention block consolidating linear projections,
                rotary positional embedding, causal masking, softmax, and matmul
                into a single Dlib layer). Such a layer typically wants to delegate
                some of its sub-computations to existing parameter-free Dlib layers
                like rotary_positional_embedding_ or tril_ rather than reimplement
                their internal state and edge cases.

                Examples of compatible LayerTypes:
                    - tril_<...>                       (causal masking)
                    - rotary_positional_embedding_     (RoPE with optional YaRN)

                Examples of NOT compatible LayerTypes (have trainable parameters
                that would need to participate in the host layer's parameter
                optimization):
                    - linear_, fc_, con_, rms_norm_, layer_norm_

                The wrapped layer's internal state (caches, masks, position-
                dependent precomputations, etc.) persists across forward/backward
                calls on the same layer_helper instance. The wrapped layer is
                serialized and deserialized along with the helper so that
                save/load round-trips preserve any precomputed state.

            THREAD SAFETY
                This object is not thread-safe. The wrapped layer maintains internal
                state that is mutated by setup/forward/backward. Concurrent calls on
                the same instance from different threads are not supported.
        !*/

    public:

        layer_helper(
        );
        /*!
            ensures
                - The wrapped layer is default-constructed.
        !*/

        LayerType& get(
        );
        /*!
            ensures
                - returns a non-const reference to the wrapped layer instance, so
                  callers can configure it (e.g. set hyperparameters) before the
                  first forward call.
        !*/

        const LayerType& get(
        ) const;
        /*!
            ensures
                - returns a const reference to the wrapped layer instance.
        !*/

        void setup(
            const tensor& input_proxy
        );
        /*!
            ensures
                - Invokes the wrapped layer's setup() method, with input_proxy
                  standing in for sub.get_output() of a normal SUBNET.
                - Useful when the host layer wants to pre-allocate caches or
                  internal state that depend on the expected input shape, before
                  the first forward call.
                - input_proxy does not need to contain meaningful data; only its
                  shape is read by typical layer setup() implementations.
        !*/

        void forward(
            const tensor& input,
            resizable_tensor& output
        );
        /*!
            ensures
                - Applies the wrapped layer's forward computation to input and
                  writes the result to output.
                - output is resized as needed by the wrapped layer's forward()
                  implementation.
                - The wrapped layer's internal state may be updated (e.g. caches
                  rebuilt if the input shape changed since the previous call).
        !*/

        void backward(
            const tensor& gradient_input,
            const tensor& original_input,
            resizable_tensor& input_grad
        );
        /*!
            requires
                - gradient_input has the shape of the output produced by the
                  most recent forward() call (i.e. dL/d(output)).
                - original_input is the same tensor (or numerically equivalent)
                  that was passed to the most recent forward() call.
            ensures
                - Computes the gradient of the loss with respect to the input of
                  the wrapped layer and writes it into input_grad.
                - input_grad is resized to match original_input and zero-
                  initialized before the wrapped layer's backward() is called.
                  This ensures that wrapped layers using add-to semantics for
                  their input gradient (the Dlib convention) produce a clean
                  stand-alone gradient rather than accumulating into stale data.
                - The wrapped layer is treated as parameter-free: any params_grad
                  that the wrapped layer's backward() tries to populate is
                  discarded.
        !*/

        friend void serialize(
            const layer_helper& item,
            std::ostream& out
        );
        /*!
            ensures
                - Serializes item to out by delegating to the wrapped layer's
                  own serialize() function. A version tag is prepended so future
                  changes to the helper format can be detected at load time.
        !*/

        friend void deserialize(
            layer_helper& item,
            std::istream& in
        );
        /*!
            ensures
                - Deserializes item from in.
            throws
                - serialization_error if the data on the stream was not produced
                  by a compatible serialize() call (in particular, if the
                  version tag does not match).
        !*/
    };

// ----------------------------------------------------------------------------------------
// Parameter vectors and their consolidation across replicas
// ----------------------------------------------------------------------------------------

    template <typename T>
    void deserialize_bounded (
        std::vector<T>& item,
        std::istream& in
    );
    /*!
        ensures
            - reads a vector written by serialize(), as deserialize() does, after checking
              that its declared length does not exceed the bytes left in the stream, every
              element taking one byte at least. A vector of vectors is read the same way at
              every level.
            - The memory grows with the elements actually read, so a stream that cannot tell
              how many bytes it has left (a socket) reserves no more than it delivers.
            - Meant for payloads received from other hosts: a length forged in one would
              otherwise have deserialize() reserve memory without limit before the stream
              runs out. The objects of this section read their vectors this way.
        throws
            - serialization_error when the length exceeds the stream or the stream ends early.
    !*/

    struct parameter_block
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                One tensor of a parameter vector: where its values start, how many there
                are, and the matrix they form, rows by cols in row-major order. A tensor
                of shape (n, k, nr, nc) is read as n rows of k*nr*nc values, which is the
                (in_dim, out_dim) matrix of a fully connected projection.

                is_matrix() is true when both dimensions exceed one: the operations on
                singular values and the factored curvature apply to those blocks, and the
                others are vectors.
        !*/

        size_t offset = 0;
        size_t size = 0;
        long rows = 0;
        long cols = 0;

        bool is_matrix () const;
    };

    class parameter_layout
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The structure of a flat vector of parameters: consecutive blocks that tile
                it from its first value to its last. Every replica of a model derives the
                same layout from the same network, so two vectors of the same layout hold
                the same parameters at the same positions.

                The layout of a network comes from get_parameter_layout(). A tensor that
                packs several matrices, the fused attention of a decoder for instance, is
                described matrix by matrix with split_block().
        !*/

    public:
        void clear ();

        void add_block (long rows, long cols);
        /*!
            requires
                - rows > 0 && cols > 0
            ensures
                - appends a block of rows*cols values at the end of the vector.
        !*/

        void split_block (size_t index, const std::vector<std::pair<long,long>>& shapes);
        /*!
            requires
                - index < num_blocks()
                - the shapes are positive and their sizes sum to at most block(index).size
            ensures
                - replaces block index by blocks of the given shapes, in order, followed
                  by a one-row block for the remaining values when they do not fill it.
                - the blocks after it keep their offsets and move up in the list.
        !*/

        size_t num_blocks () const;
        const parameter_block& block (size_t i) const;
        const std::vector<parameter_block>& blocks () const;
        size_t size () const;
        /*!
            ensures
                - returns the number of values the blocks cover.
        !*/

        uint64 fingerprint () const;
        /*!
            ensures
                - returns a hash of the shapes of the blocks, equal for two equal layouts.
        !*/

        bool operator== (const parameter_layout& other) const;
        bool operator!= (const parameter_layout& other) const;
    };

    void serialize (const parameter_layout& item, std::ostream& out);
    void deserialize (parameter_layout& item, std::istream& in);
    /*!
        provides serialization support.  deserialize() refuses blocks that do not tile
        the vector or whose size differs from their shape.
    !*/

    enum class fragment_pattern
    {
        /*!
            WHAT THIS ENUM REPRESENTS
                How parameter_fragments deals the units of a layout to its fragments.

            VALUES
                strided    - unit u goes to fragment u % count, so that each fragment
                             holds units spread over the depth of the network;
                sequential - the units go in runs, the first ones to fragment 0, the
                             next ones to fragment 1, and so on.
        !*/
        strided,
        sequential
    };

    class parameter_fragments
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                A partition of the blocks of a parameter_layout into fragments, which a
                streaming federation synchronizes one at a time (Streaming DiLoCo,
                Douillard et al., 2025): the replicas train every parameter, and each
                outer step consolidates and exchanges the parameters of one fragment
                alone, the fragment scheduled() names, so that what an outer step
                exchanges falls, on average over count() steps, with the number of
                fragments, while each fragment is still synchronized every count() outer
                steps.

                The blocks are grouped into units of consecutive blocks, units_per_fragment
                units for each fragment, which stand for the layers of the network: each
                unit takes its first block, then each next block that leaves it no farther
                from an equal share of the values not yet in a unit, one block left at
                least for each unit after it, and the last unit takes the blocks left; the
                share leaves out the blocks larger than the mean of a unit that come later,
                an embedding for instance, each counted for a unit of its own. The units
                hold nearly equal numbers of values where the blocks are small against a
                unit, and a fragment that holds a large block holds more values than the
                others. The units are dealt to the
                fragments by the pattern, strided by default, which the authors found
                slightly better and which spreads the layers of each fragment over the
                depth of the network.

                Every replica derives the same fragments from the same layout and the
                same arguments.
        !*/

    public:
        parameter_fragments (
        );
        /*!
            ensures
                - #count() == 0 and #num_blocks() == 0.
        !*/

        parameter_fragments (
            const parameter_layout& layout,
            size_t count,
            fragment_pattern pattern = fragment_pattern::strided,
            size_t units_per_fragment = 4
        );
        /*!
            requires
                - layout.num_blocks() > 0
                - count > 0 && units_per_fragment > 0
            ensures
                - #count() == min(count, layout.num_blocks()): each fragment holds one block
                  at least.
                - #num_blocks() == layout.num_blocks().
                - Splits the blocks into min(layout.num_blocks(), #count()*units_per_fragment)
                  units of consecutive blocks as described above, and deals them as pattern
                  says.
        !*/

        size_t count () const;
        size_t num_blocks () const;

        size_t fragment_of (
            size_t block
        ) const;
        /*!
            requires
                - block < num_blocks()
            ensures
                - returns the fragment that holds the block.
        !*/

        std::vector<bool> blocks (
            size_t fragment
        ) const;
        /*!
            requires
                - fragment < count()
            ensures
                - returns num_blocks() entries, true for the blocks of fragment: the selection
                  that delta_encoder::encode(), delta_consolidator::consolidate(),
                  outer_delta() and mix_parameters() take.
        !*/

        size_t size (
            size_t fragment
        ) const;
        /*!
            requires
                - fragment < count()
            ensures
                - returns the number of values the blocks of fragment hold.
        !*/

        size_t scheduled (
            uint64 step
        ) const;
        /*!
            requires
                - count() > 0
            ensures
                - returns step % count(): the fragment that outer step step synchronizes, each
                  fragment in turn.
        !*/

        bool matches (
            const parameter_layout& layout
        ) const;
        /*!
            ensures
                - returns true when the fragments cover layout block for block: as many blocks,
                  and fragments of the sizes they were built with.
        !*/

        bool operator== (const parameter_fragments& other) const;
        bool operator!= (const parameter_fragments& other) const;
    };

    void serialize (const parameter_fragments& item, std::ostream& out);
    void deserialize (parameter_fragments& item, std::istream& in);
    /*!
        provides serialization support. deserialize() reads a default object back as such,
        and refuses a block of no fragment, an empty fragment and more fragments than blocks.
    !*/

    uint64 parameter_digest (
        const std::vector<float>& values
    );
    /*!
        ensures
            - returns a 64-bit hash of the bytes of values. Two replicas holding the same
              state compute the same digest, which is how a federation checks that every
              replica applied the same update to the same state.
    !*/

    double scale_adam_beta2 (
        double beta2,
        double reference_replicas,
        double replicas
    );
    /*!
        requires
            - 0 <= beta2 < 1
            - reference_replicas > 0 && replicas > 0
        ensures
            - returns beta2^(reference_replicas / replicas): the second-moment decay that
              keeps the half-life of the moving average constant in tokens when a fixed
              global batch is shared by replicas instead of reference_replicas. Used for
              the inner optimizer of local training, whose estimates of the second
              moment otherwise lose precision as the batch of each replica shrinks.
    !*/

    template <typename random_generator>
    double privatize_delta (
        std::vector<float>& delta,
        double clip_norm,
        double noise_multiplier,
        random_generator& rnd
    );
    /*!
        requires
            - clip_norm > 0
            - noise_multiplier >= 0
            - random_generator is dlib::rand or any type whose get_random_gaussian() returns a
              double of a standard normal distribution.
        ensures
            - scales delta down to a Euclidean norm of at most clip_norm, then adds to
              every value a Gaussian noise of standard deviation
              noise_multiplier*clip_norm, drawn from rnd: the Gaussian mechanism a replica
              applies on its own update before it leaves the host.
            - returns the norm of delta before clipping.
            - The guarantee of the mechanism holds against a reader who cannot predict rnd.
              dlib::rand is a Mersenne Twister seeded by 32 bits: one who knows how it was
              seeded, or who searches its seeds, can draw the same noise and take it away,
              so a release that leaves the host draws its noise from a cryptographic
              generator.
    !*/

// ----------------------------------------------------------------------------------------

    class privacy_accountant
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The privacy a replica spends on what it releases, counted in Renyi
                differential privacy over a fixed grid of orders from 1.25 to 512 and
                converted to (epsilon, delta) on demand. Composition adds the spending of
                every release order by order, which bounds the whole session far tighter
                than adding epsilons.

                A Gaussian mechanism of noise multiplier z, a noise of standard deviation
                z times the sensitivity of what is released (the clipping norm of a
                privatized delta), spends alpha/(2 z^2) at order alpha. A mechanism that is
                epsilon-differentially private, such as randomized response, spends the
                smaller of epsilon and alpha epsilon^2/2. A release without noise makes
                the spending unbounded.
        !*/
    public:
        privacy_accountant ();
        /*!
            ensures
                - #epsilon(delta) == 0 for every delta, #unbounded() == false,
                  #releases() == 0
        !*/

        void clear ();
        /*!
            ensures
                - #*this is in its initial state.
        !*/

        void add_gaussian (
            double noise_multiplier,
            size_t count = 1
        );
        /*!
            requires
                - noise_multiplier >= 0
            ensures
                - counts count releases of a Gaussian mechanism of this noise multiplier;
                  a multiplier of 0 makes #unbounded() true.
        !*/

        void add_pure (
            double epsilon,
            size_t count = 1
        );
        /*!
            requires
                - epsilon >= 0
            ensures
                - counts count releases of an epsilon-differentially private mechanism;
                  an infinite epsilon makes #unbounded() true.
        !*/

        double epsilon (
            double delta
        ) const;
        /*!
            requires
                - 0 < delta < 1
            ensures
                - returns the smallest epsilon such that everything counted so far is
                  (epsilon, delta)-differentially private by the conversion of each order,
                  rdp(alpha) + log(1/delta)/(alpha - 1): 0 before any release, infinity
                  when unbounded().
        !*/

        void compose (
            const privacy_accountant& other
        );
        /*!
            ensures
                - counts every release other counted besides those of *this, order by order:
                  the spending of two series of releases on the same data, such as two
                  sessions trained on the documents of one computer. #unbounded() is true
                  when either was, and #releases() == releases() + other.releases().
        !*/

        bool unbounded () const;
        size_t releases () const;
    };

    void serialize (const privacy_accountant& item, std::ostream& out);
    void deserialize (privacy_accountant& item, std::istream& in);
    /*!
        provides serialization support, so that a replica keeps its spending across
        restarts. deserialize() refuses another grid of orders and negative or
        non-finite spending.
    !*/

// ----------------------------------------------------------------------------------------

    struct delta_codec_options
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                How a delta_encoder compresses an update.
                  keep_fraction - share of the values of each block sent, those of the
                                  largest magnitude, in (0, 1]
                  bits          - 8 or 4 for values quantized in groups of 32 sharing one
                                  scale, 32 for values sent as floats
        !*/

        double keep_fraction = 1.0;
        int bits = 8;
    };

    class compressed_delta
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                An update in the compact form delta_encoder produces: for each block of a
                layout, its kept positions coded as gaps and its kept values quantized.
                It is what a replica sends and what decode_delta() expands.

                deserialize() checks every count against every other, and every scale and
                value against the range of a float, before anything is decoded, and
                decode_delta() checks every position against its block, so a damaged or
                forged payload is refused rather than read out of bounds. Every value a
                compressed_delta decodes to is finite.
        !*/

    public:
        size_t dimension () const;
        bool empty () const;
        int bits () const;
        size_t kept () const;
        /*!
            ensures
                - returns the number of values the update carries.
        !*/

        size_t byte_size () const;
        /*!
            ensures
                - returns the size of the payload, in bytes, near that of its serialization.
        !*/
    };

    void serialize (const compressed_delta& item, std::ostream& out);
    void deserialize (compressed_delta& item, std::istream& in);
    /*!
        provides serialization support.
        throws
            - serialization_error when the payload is inconsistent.
    !*/

    void decode_delta (
        const compressed_delta& in,
        std::vector<float>& out
    );
    /*!
        requires
            - in.dimension() is the dimension the caller expects: the vector is allocated
              before the values are read, so a caller checks dimension() first.
        ensures
            - #out.size() == in.dimension()
            - #out holds the values in carries at their positions and zeros elsewhere.
        throws
            - serialization_error when a position of in is invalid.
    !*/

    class delta_encoder
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The compressor of one replica, with error feedback: what an encoding leaves
                out, by quantization or by sparsification, is kept in a residual and added
                to the next update before it is encoded. Over successive rounds every part
                of the updates is eventually sent, which is what keeps a compressed
                federation converging where plain compression stalls.

                An encoder belongs to one replica and one layout. serialize() saves the
                residual with the options, so a replica that restarts loses nothing.
        !*/

    public:
        delta_encoder ();
        explicit delta_encoder (const delta_codec_options& options);
        const delta_codec_options& options () const;
        void set_options (const delta_codec_options& options);
        void reset ();
        /*!
            ensures
                - clears the residual.
        !*/

        const std::vector<float>& residual () const;

        void encode (
            const parameter_layout& layout,
            const std::vector<float>& delta,
            compressed_delta& out
        );
        /*!
            requires
                - delta.size() == layout.size()
            ensures
                - #out holds delta plus the residual, compressed block by block according
                  to options().
                - #residual() holds what #out leaves out of delta plus the previous
                  residual, so that decoding #out and adding #residual() restores it.
            throws
                - dlib::error when delta plus the residual holds a value that is not finite
                  or, for quantized values, larger than half the largest float; the encoder
                  is then left as it was.
        !*/

        void encode (
            const parameter_layout& layout,
            const std::vector<float>& delta,
            const std::vector<bool>& sent_blocks,
            compressed_delta& out
        );
        /*!
            requires
                - delta.size() == layout.size()
                - sent_blocks.size() == layout.blocks().size()
            ensures
                - Encodes as encode() above the blocks whose entry of sent_blocks is true.
                  #out carries no value of any other block: its part of delta joins its
                  residual, which the next encoding that sends the block carries. A
                  federation that trains some blocks in a round and others in the next
                  sends each block in the rounds that train it and nothing of it otherwise.
            throws
                - dlib::error as encode() does, the encoder then left as it was.
        !*/

        void reinstate (
            const compressed_delta& packed
        );
        /*!
            requires
                - packed was produced by encode() of this encoder, at any earlier time
                - packed.dimension() == residual().size()
            ensures
                - Adds the decoded values of packed to the residual: an update whose
                  transmission failed leaves the encoder as if it had never been sent, and
                  the next encode() carries it with its own delta. The residual stays the
                  sum of the deltas given minus the updates delivered, whatever the order of
                  the encodings and of the losses.
        !*/
    };

    void serialize (const delta_encoder& item, std::ostream& out);
    void deserialize (delta_encoder& item, std::istream& in);
    void serialize (const delta_codec_options& item, std::ostream& out);
    void deserialize (delta_codec_options& item, std::istream& in);

// ----------------------------------------------------------------------------------------

    class curvature_summary
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                A compact estimate of a non-negative statistic over a parameter vector,
                typically the mean of the squared gradients a replica measured, which is
                the diagonal of its empirical Fisher information. A matrix block keeps the
                sums of its rows and of its columns, whose product divided by the total
                estimates each entry, as Adafactor factors its second moments; a vector
                block keeps its values. The summary of a decoder thus weighs about as much
                as its norms and biases.

                delta_consolidator reads it to weigh each replica, coordinate by
                coordinate, by how sharply its loss responds there.
        !*/

    public:
        bool empty () const;
        size_t num_blocks () const;
        void clear ();

        void build (
            const parameter_layout& layout,
            const std::vector<float>& diagonal
        );
        /*!
            requires
                - diagonal.size() == layout.size()
            ensures
                - #*this summarizes diagonal block by block, negative values read as zero.
        !*/

        void build (
            const parameter_layout& layout,
            const std::vector<float>& diagonal,
            const std::vector<bool>& blocks
        );
        /*!
            requires
                - diagonal.size() == layout.size()
                - blocks.empty() || blocks.size() == layout.num_blocks()
            ensures
                - as build() above for the blocks whose entry of blocks is true, all of them when
                  blocks is empty; the other blocks keep no table, and their expansion reads as
                  ones: a replica of a streaming federation sends the curvature of the fragment
                  of its round alone, whose blocks are the only ones the consolidation reads.
        !*/

        bool matches (const parameter_layout& layout) const;
        /*!
            ensures
                - returns true when the summary was built on a layout of the same blocks.
        !*/

        void expand_normalized (
            size_t index,
            float* dst
        ) const;
        /*!
            requires
                - index < num_blocks()
                - dst has room for the values of block index
            ensures
                - writes the estimate of every value of the block, divided by its mean
                  over the block, so that the values average to one; a block whose
                  statistic is zero everywhere, or that the summary left out, reads as ones.
        !*/

        void expand_normalized (
            size_t index,
            size_t begin,
            size_t end,
            float* dst
        ) const;
        /*!
            requires
                - index < num_blocks()
                - begin <= end <= the number of values of block index
                - dst has room for end - begin values
            ensures
                - writes the values begin to end-1 of what the expansion of the whole block
                  writes, bit for bit, in a time that grows with end - begin only.
        !*/
    };

    void serialize (const curvature_summary& item, std::ostream& out);
    void deserialize (curvature_summary& item, std::istream& in);
    /*!
        provides serialization support. deserialize() refuses negative or non-finite values.
    !*/

// ----------------------------------------------------------------------------------------

    enum class consolidation_method
    {
        /*!
            WHAT THIS ENUM REPRESENTS
                How delta_consolidator turns the updates of the replicas into one.

            VALUES
                average             - the mean of the updates weighted by the replicas,
                                      applied with the step size given (FedAvg);
                outer_momentum      - the same mean through a Nesterov momentum and the
                                      outer learning rate (DiLoCo);
                curvature_consensus - the procedure described in delta_consolidator.
        !*/
        average,
        outer_momentum,
        curvature_consensus
    };

    std::string consolidation_method_name (consolidation_method m);
    consolidation_method consolidation_method_from_name (const std::string& name);
    /*!
        ensures
            - convert between the enumeration and its names.
        throws
            - dlib::error for an unknown name.
    !*/

    struct consolidation_options
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The settings of a delta_consolidator. A value of zero disables the stage it
                controls, which leaves each stage open to an ablation.

                method              - see consolidation_method
                outer_learning_rate - step size of the outer update
                outer_momentum      - Nesterov momentum of the outer update, in [0, 1)
                curvature_mix       - weight of the curvature in the weight of a
                                      coordinate, in [0, 1]; 0 weighs every coordinate of
                                      a replica alike
                curvature_ceiling   - bound on the normalized curvature of a coordinate, >= 1
                consensus_power     - exponent of the agreement of the replicas applied to
                                      each coordinate of the mean; 0 disables the shrinkage
                spectral_clip       - singular values of a matrix block above this multiple
                                      of their root mean square are brought down to it; 0
                                      disables the clipping
                spectral_rank       - number of leading singular values examined per block
                norm_bound          - a block of an update larger than this multiple of the
                                      median norm of that block across three replicas or
                                      more is scaled down to it; 0 disables the bound
                trust_ratio         - a step larger than this fraction of the norm of a
                                      block is scaled down to it; 0 disables the bound
                staleness_decay     - weight factor per round of age of an update
                max_staleness       - age beyond which an update is ignored
                step_multipliers    - multiples of the outer learning rate that the replicas
                                      evaluate on held-out data before a step is chosen;
                                      empty when the step is applied without evaluation
                trim_fraction       - fraction of the replicas carrying a value at a coordinate
                                      whose lowest values, and as many whose highest values,
                                      are set aside there before the mean, in [0, 0.5); 0
                                      disables the trimming

                The defaults are those of curvature_consensus as measured by the example
                slm_federated_ex: no outer momentum, a step of one, curvature and consensus
                at one half, the step chosen among half, one and twice the direction. The
                outer momentum and the spectral clipping are left at zero there, where they
                cost held-out loss with few replicas and few rounds; the literature measures
                their benefit with many replicas and long runs (DiLoCo, IsoLoCo). The
                trimming is left at zero too: with the replicas of that example, three, any
                trimming would keep the median value of each coordinate and lose the mean.
        !*/

        consolidation_method method = consolidation_method::curvature_consensus;
        double outer_learning_rate = 1.0;
        double outer_momentum = 0.0;
        double curvature_mix = 0.5;
        double curvature_ceiling = 10;
        double consensus_power = 0.5;
        double spectral_clip = 0.0;
        long spectral_rank = 8;
        double norm_bound = 2.5;
        double trust_ratio = 0;
        double staleness_decay = 0.5;
        long max_staleness = 1;
        std::vector<double> step_multipliers = {0.5, 1.0, 2.0};
        double trim_fraction = 0;
    };

    void serialize (const consolidation_options& item, std::ostream& out);
    void deserialize (consolidation_options& item, std::istream& in);
    /*!
        provides serialization support. deserialize() refuses values out of their ranges, and
        reads the options a version without trim_fraction wrote as options that trim nothing.
    !*/

    void apply_consolidated_step (
        const parameter_layout& layout,
        std::vector<float>& params,
        const std::vector<float>& direction,
        double step,
        double trust_ratio = 0
    );
    /*!
        requires
            - params.size() == layout.size() && direction.size() == layout.size()
        ensures
            - #params == params - step*direction, block by block, where a block whose step
              would exceed trust_ratio times its norm (with a floor for blocks near zero)
              is scaled down to that bound, when trust_ratio > 0.
            - The result depends only on its arguments: replicas of the same build applying
              the same direction to the same state reach the same state, bit for bit (builds
              that contract products into fused operations differently may differ in the
              last bit, which parameter_digest() reveals).
    !*/

    void outer_delta (
        const parameter_layout& layout,
        const std::vector<bool>& blocks,
        const std::vector<float>& reference,
        const std::vector<float>& local,
        std::vector<float>& delta
    );
    /*!
        requires
            - reference.size() == layout.size() && local.size() == layout.size()
            - blocks.empty() || blocks.size() == layout.num_blocks()
        ensures
            - #delta.size() == layout.size()
            - #delta holds reference - local on the blocks selected, all of them when blocks
              is empty, and zeros elsewhere: the outer gradient of a fragment that a replica
              of a streaming federation sends, the difference between the state of that
              fragment the federation last agreed on and the state its own training reached.
              Encoded with the same selection (delta_encoder::encode()), it leaves the
              residual of the other blocks as it was.
    !*/

    void mix_parameters (
        const parameter_layout& layout,
        const std::vector<bool>& blocks,
        double alpha,
        const std::vector<float>& shared,
        std::vector<float>& local
    );
    /*!
        requires
            - shared.size() == layout.size() && local.size() == layout.size()
            - blocks.empty() || blocks.size() == layout.num_blocks()
            - 0 <= alpha <= 1
        ensures
            - Each value of the blocks selected of local, all of them when blocks is empty,
              becomes alpha*local + (1 - alpha)*shared, and the other values stay as they
              are: a replica of a streaming federation merges the fragment the federation
              just synchronized. alpha 0 takes the shared values exactly, alpha 1 keeps its
              own; values between keep part of what the replica trained while the fragment
              was exchanged, 0.5 in Streaming DiLoCo when the training goes on during the
              exchange.
    !*/

    class delta_consolidator
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The outer optimizer of a federation: it gathers the updates replicas
                computed from a shared state, each one the difference between that state
                and the state its local training reached, and turns them into the direction
                every replica then steps along.

                With curvature_consensus, a round runs these stages:
                  1. an update older than max_staleness rounds is ignored, a younger one
                     loses staleness_decay of its weight per round of age;
                  2. with three updates or more, each block of each update is bounded by
                     norm_bound times the median of the norms of that block across the
                     replicas, one vote each, which limits what a faulty or hostile replica
                     moves. The median is the lower one: a block that half the replicas or
                     more leave unchanged stays unchanged, which also holds against half of
                     them pushing it, and which a federation where only some replicas train
                     a block (routed experts) has to take into account;
                  3. each coordinate is the mean of the updates, each weighted by its
                     replica and by the normalized curvature the replica measured there,
                     mixed with uniform weights by curvature_mix and capped at
                     curvature_ceiling: a replica whose loss is sharp along a coordinate
                     speaks for it with more weight, as in Fisher merging. With a
                     trim_fraction t, the integer part of t times the number of updates
                     that carry a value at the coordinate, within 1e-9 so that a fraction
                     written in decimal counts as written (0.3 of 10 updates trims 3), and
                     below half of them, gives how many of the lowest values of the
                     coordinate, and how many of the highest, one vote each, are left out of
                     the mean, which becomes the coordinate-wise trimmed mean of Yin et al.
                     (2018); an update added compressed carries the values it kept, a dense
                     one all of them, and a value an update does not carry counts as zero in
                     the mean, as without trimming, so that a coordinate a few sparse updates
                     carry keeps their values; the weights of the replicas then count relative
                     to their median, within 2^-40 and 2^40 of it;
                  4. each coordinate is shrunk by the agreement of the replicas raised to
                     consensus_power, the agreement being the ratio of the magnitude of the
                     weighted sum to the weighted sum of magnitudes, one when they all move
                     it the same way, zero when they cancel out: a signal-to-noise ratio
                     that damps the directions the replicas dispute;
                  5. the singular values of each matrix block above spectral_clip times
                     their root mean square are brought down to that level, which keeps a
                     few dominant directions from carrying the whole step;
                  6. the result goes through a Nesterov momentum.
                proposal() is then the direction, and the replicas may measure the
                held-out loss of the states step_size(m) along it for each multiplier m
                of the options; choose_multiplier() picks the best of them, or none when
                the current state is better, and the round is committed or rejected.

                With average and outer_momentum, stages 1 and 6 apply (6 for
                outer_momentum only) to the plain weighted mean, trimmed as in stage 3 when
                trim_fraction is positive.

                Stage 2 and the medians of choose_multiplier() tolerate a minority of faulty
                or hostile replicas when there are three of them or more. With average, with
                outer_momentum, or with fewer than three replicas, one replica can move the
                direction as far as the range of a float allows, or make consolidate() return
                false, and so keep every round from being committed. With every method, the
                trimming keeps each coordinate of the mean within the range of the values the
                other replicas give it, as long as the faulty or hostile replicas are no more
                numerous than the values set aside at each end.

                The trimming reads the updates side by side, a range of coordinates at a time:
                its memory grows with the number of updates times that range. Its time grows
                with the dimension times the number of updates times the number of values set
                aside at each end while that number is sixteen or less, eight coordinates being
                treated at once in vector registers, and with the dimension times the number of
                updates above it.

                The momentum persists across rounds and is serialized with the layout,
                the options and the round counter, so a master can stop and resume.

                A streaming federation consolidates one fragment at each round
                (parameter_fragments): consolidate(blocks) runs the stages on the blocks of
                the fragment alone, the proposal is zero on every other block, and their
                momentum stays as it is, so that each fragment keeps its own outer state
                across the rounds that synchronize the others.
        !*/

    public:
        delta_consolidator ();
        delta_consolidator (const parameter_layout& layout, const consolidation_options& options);
        void setup (const parameter_layout& layout, const consolidation_options& options);
        /*!
            requires
                - layout.size() > 0
                - the options lie in the ranges given in consolidation_options
            ensures
                - starts a consolidation at round 0, with a zero momentum.
        !*/

        const parameter_layout& layout () const;
        const consolidation_options& options () const;
        long round () const;
        size_t num_contributions () const;
        void clear_contributions ();
        const std::vector<float>& momentum () const;

        void add (
            const compressed_delta& delta,
            double weight,
            const curvature_summary& curvature = curvature_summary(),
            long base_round = -1
        );
        void add (
            const std::vector<float>& delta,
            double weight,
            const curvature_summary& curvature = curvature_summary(),
            long base_round = -1
        );
        /*!
            ensures
                - records the update of a replica, computed from the state of base_round
                  (the current round when negative), with its weight and its curvature. A
                  compressed update stays compressed until consolidate() reads it.
            throws
                - dlib::error when the update does not match the layout, when the weight is
                  not positive and finite, when a value of a dense update is not finite, or
                  when the curvature does not match the layout. The consolidator is then left
                  as it was. A compressed update holds only finite values, which
                  deserialize() and delta_encoder ensure.
        !*/

        bool consolidate ();
        /*!
            ensures
                - returns consolidate(std::vector<bool>()).
        !*/

        bool consolidate (
            const std::vector<bool>& blocks
        );
        /*!
            requires
                - blocks.empty() || blocks.size() == layout().num_blocks()
            ensures
                - Consolidates the blocks whose entry of blocks is true, all of them when
                  blocks is empty, as described below: the stages read those blocks alone,
                  #proposal() is zero on every other block, and the momentum of the other
                  blocks takes no part in the round, commit() and reject() leaving it as it
                  is. A selection takes the updates computed from the state of the current
                  round alone, whatever options().max_staleness says: in a streaming
                  federation, a late update trained another fragment, and would count as a
                  zero update on the blocks selected.
                - turns the recorded updates into #proposal() and returns true, or returns
                  false when none of them is recent enough or when the sums of the updates
                  overflow the range of a float, which only updates of that order of
                  magnitude cause.
                - The weights of the replicas count relative to the heaviest of them, and the
                  norm bound takes the median of the replicas with one vote each, so that a
                  replica declaring a large weight moves the mean and never the bound.
                - the momentum changes only at commit().
            throws
                - serialization_error when a compressed contribution cannot be decoded.
        !*/

        bool has_proposal () const;
        const std::vector<float>& proposal () const;

        double step_size (double multiplier) const;
        /*!
            ensures
                - returns multiplier for average, and outer_learning_rate*multiplier for
                  the other methods.
        !*/

        void apply (std::vector<float>& params, double multiplier) const;
        /*!
            requires
                - has_proposal()
            ensures
                - apply_consolidated_step(layout(), params, proposal(),
                  step_size(multiplier), options().trust_ratio)
        !*/

        static size_t choose_multiplier (
            const std::vector<std::vector<double>>& losses,
            const std::vector<double>& weights
        );
        /*!
            requires
                - losses.size() == weights.size() > 0
                - all the rows of losses have the same length > 0
                - weights are >= 0 with a positive sum
            ensures
                - losses[k][j] being the validation loss replica k measured for candidate j,
                  candidate 0 the current state and candidate j the multiplier j-1, returns
                  the candidate whose change of loss over the current state is the lowest and
                  negative; 0 when no candidate lowers it.
                - A replica of zero weight, or whose loss of the current state is not finite,
                  is left out of every candidate. A candidate loss that is not finite, over a
                  finite loss of the current state, counts as an infinite increase.
                - With three replicas or more, the change of a candidate is the weighted
                  median of the changes the replicas measured, the midpoint of the lower and
                  the upper weighted medians (the mean of the two middle changes for an even
                  count of equal weights). Replicas holding less than half of the weight keep
                  it within the range of the changes of the others: they can neither have a
                  step taken that every other replica finds worse, nor have the round
                  rejected when every other replica finds the same step better. With one or
                  two replicas, it is their weighted mean: a step that helps one replica and
                  harms the other as much is not taken, and either replica can still steer
                  the choice by the losses it reports.
        !*/

        void commit ();
        /*!
            requires
                - has_proposal()
            ensures
                - the momentum takes the value the proposal was computed with, the
                  contributions are cleared and #round() == round() + 1.
        !*/

        void reject ();
        /*!
            ensures
                - reject(the selection of the last consolidate() of the round), every block
                  when the round consolidated nothing.
        !*/

        void reject (
            const std::vector<bool>& blocks
        );
        /*!
            requires
                - blocks.empty() || blocks.size() == layout().num_blocks()
            ensures
                - the proposal is discarded, the momentum of the blocks selected, all of them
                  when blocks is empty, is multiplied by the outer momentum, the contributions
                  are cleared and #round() == round() + 1.
        !*/
    };

    void serialize (const delta_consolidator& item, std::ostream& out);
    void deserialize (delta_consolidator& item, std::istream& in);
    /*!
        provides serialization support for the layout, the options, the momentum and the
        round. The contributions and the proposal of a round in progress are not saved.
    !*/

// ----------------------------------------------------------------------------------------

}

#endif // DLIB_DNn_UTILITIES_ABSTRACT_H_ 


