// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#undef DLIB_DECODER_TRANSFORMER_CONFIG_ABSTRACT_H_
#ifdef DLIB_DECODER_TRANSFORMER_CONFIG_ABSTRACT_H_

#include <string>
#include "transformer_abstract.h"

namespace dlib
{
    // ----------------------------------------------------------------------------------------

    template <
        long vocab_size,
        long num_layers,
        long num_heads,
        long num_kv_heads,
        long embedding_dim,
        long ffn_num,
        long ffn_den,
        long head_dim = embedding_dim / num_heads,
        bool use_qk_norm = false
    >
    struct decoder_transformer_config
    {
        /*!
            REQUIREMENTS ON TEMPLATE ARGUMENTS
                - All values are > 0.
                - num_heads is a multiple of num_kv_heads.
                - head_dim is even (RoPE constraint). It defaults to
                  embedding_dim / num_heads (requiring embedding_dim to be a
                  multiple of num_heads in that case) but may be given
                  explicitly for families that decouple it from the model
                  dimension (e.g. Qwen3: head_dim 128, d_model 1024, 16 heads).
                - embedding_dim * ffn_num is a multiple of ffn_den.

            WHAT THIS OBJECT REPRESENTS
                A high-level configuration describing a Llama-family decoder-only
                transformer, used both as the reconstruction target when importing
                an open-weight model from the GGUF container (Llama 1/2/3, Mistral,
                Qwen-dense and similar) and as a directly trainable structure.

                The architecture it expresses is fixed and matches that family
                exactly:
                  - token embeddings,
                  - num_layers pre-norm blocks, each one
                        RMSNorm -> RoPE grouped-query attention -> residual add
                        RMSNorm -> SwiGLU feed-forward          -> residual add,
                  - a final RMSNorm and a bias-free output projection (the
                    classification head) with a per-token cross-entropy loss.
                Adaptive computation time is disabled and there is no mixture of
                experts. The feed-forward and the output projection use
                linear_no_bias, matching the Llama family, which carries no bias
                on any of those projections. The attention layer holds QKV bias
                slots for the families that need them (e.g. Qwen2), once enabled
                at run time; a bias-free model holds none.

                The feed-forward hidden size is given as the exact rational
                ffn_num/ffn_den of the model dimension, so that arbitrary
                intermediate sizes (for example Llama-2-7B's
                11008 = 4096 * 43 / 16) are represented without rounding.

                It is a thin, named composition over the library's existing
                layers (gqa_transformer_unified::transformer_stack), chosen so
                the forward pass, the RoPE convention, the grouped-query
                expansion and the KV cache are exactly those already validated
                elsewhere in the library; only the weights differ.

                Two run-time settings complete the structure, because they are
                values rather than shapes: the RMSNorm epsilon and the rotary
                frequency base. The GGUF import path applies them automatically
                from the container metadata; standalone use applies them through
                the layer setters or the corresponding visitors before the first
                forward pass.

            EXPORTED CONSTANTS
                - VOCAB_SIZE    == vocab_size
                - NUM_LAYERS    == num_layers
                - NUM_HEADS     == num_heads
                - NUM_KV_HEADS  == num_kv_heads
                - EMBEDDING_DIM == embedding_dim
                - HEAD_DIM      == head_dim
                - USE_QK_NORM   == use_qk_norm
                - FFN_NUM       == ffn_num
                - FFN_DEN       == ffn_den
                - FFN_HIDDEN    == embedding_dim * ffn_num / ffn_den

            EXPORTED TYPES
                - subnet
                    The decoder stack over the token embeddings: an
                    input<matrix<int, 0, 1>> of token ids, the embedding table,
                    and NUM_LAYERS fused-attention pre-norm blocks.
                - network_type<is_training>
                    The full network: subnet, final RMSNorm, bias-free output
                    projection to VOCAB_SIZE, and per-token cross-entropy loss.
                    The is_training flag is accepted for API symmetry with the
                    other configurations of the library; the attention layer
                    selects its training or inference behavior at run time
                    through network_context, so the network type itself is
                    identical for both values.
        !*/

        struct model_info
        {
            static std::string describe();
            /*!
                ensures
                    - Returns a multi-line human-readable summary of the
                      configuration (vocabulary, layers, head geometry, model
                      dimension, QK-Norm state and feed-forward size).
            !*/
        };
    };

    // ----------------------------------------------------------------------------------------


// ----------------------------------------------------------------------------------------

    template <
        long vocab_size, long num_layers, long num_heads, long num_kv_heads,
        long embedding_dim, long ffn_num, long ffn_den,
        long image_size, long patch_size, long vision_width, long vision_layers,
        long vision_heads, long vision_ffn, long shuffle_factor,
        long head_dim = embedding_dim / num_heads,
        bool use_qk_norm = false
        >
    struct multimodal_transformer_config
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                A decoder and a vision tower as one parameterizable model.

                This exists so that the composition is named once, here, rather than
                assembled by hand wherever a multimodal model is declared. It also makes
                one class of mistake impossible to express: the projector width is not a
                parameter, it is embedding_dim, since a tower whose vectors do not have the
                width of the decoder they feed is not a model but two files that happen to
                sit in the same directory.

                network_type<is_training> is the decoder's network type with one layer
                added above the embeddings: the fusion layer holding the tower. An image
                enters through network_context's vision slot, as prepared pixels rather
                than as vectors, and the tower runs inside the graph, which is what lets a
                gradient reach it.

                The two halves remain usable apart. vision_transformer_config is a backbone
                in its own right, with its own pooling and heads for classification, metric
                learning or a self-supervised objective; decoder_transformer_config left to
                its default policy is the text-only model it always was, with the same
                network type and the same archives. This struct is their composition, not
                their home.

                VISUAL_TOKENS gives the number of positions a prompt must reserve for one
                image, which is what the placeholder token stands in for.
        !*/

        static constexpr long VOCAB_SIZE    = vocab_size;
        static constexpr long NUM_LAYERS    = num_layers;
        static constexpr long NUM_HEADS     = num_heads;
        static constexpr long NUM_KV_HEADS  = num_kv_heads;
        static constexpr long EMBEDDING_DIM = embedding_dim;
        static constexpr long HEAD_DIM      = head_dim;
        static constexpr long FFN_HIDDEN    = embedding_dim * ffn_num / ffn_den;
        static constexpr long VISUAL_TOKENS = /*!see below!*/;

        using vision_tower = vision_transformer_config<image_size, patch_size, vision_width,
            vision_layers, vision_heads, vision_ffn, shuffle_factor, embedding_dim>;

        template <typename SUBNET>
        using vision_modality = /*!see the implementation header!*/;

        using text   = /*!see the implementation header!*/;
        using subnet = /*!see the implementation header!*/;

        template <bool is_training>
        using network_type = /*!see the implementation header!*/;

        struct model_info
        {
            static std::string describe();
            /*!
                ensures
                    - Returns a human readable summary of both halves.
            !*/
        };
    };

// ----------------------------------------------------------------------------------------

    namespace hybrid_decoder
    {
        /*!
            WHAT THIS NAMESPACE REPRESENTS
                The parts of a hybrid_decoder_config: the cycle of its mixers, the feed-forward
                sublayer of its layers and its memory of n-grams.  Its mixers are the structs of
                hybrid_transformer (transformer_abstract.h): mamba3_mixer, delta_mixer,
                attention_mixer and differential_mixer.

                A feed-forward part exports WIDTH, the width it reads and writes, an alias
                template apply<SUBNET> that puts the sublayer above SUBNET, and describe().
                The sublayer reads the normalized state and its output is added to the state
                by the layer that holds it.
        !*/

        template <long d_model, long hidden>
        struct squared_relu_ffn
        {
            /*!
                REQUIREMENTS ON TEMPLATE ARGUMENTS
                    - d_model > 0, hidden > 0

                WHAT THIS OBJECT REPRESENTS
                    max(x W1, 0)^2 W2, two bias-free projections of hidden values around a
                    squared ReLU (hybrid_transformer::squared_feed_forward).  At the same
                    number of parameters as a SwiGLU sublayer, its hidden width is 3/2 of
                    that of the SwiGLU one, for two products instead of three.
            !*/
            static constexpr long WIDTH = d_model;
            template <typename SUBNET> using apply = /*!see the implementation header!*/;
            static std::string describe();
        };

        template <long d_model, long hidden>
        struct swiglu_ffn
        {
            /*!
                REQUIREMENTS ON TEMPLATE ARGUMENTS
                    - d_model > 0, hidden > 0

                WHAT THIS OBJECT REPRESENTS
                    silu(x W1) * (x W2), then W3: the bias-free SwiGLU sublayer of hidden
                    values, as the decoders of the Llama family hold it.
            !*/
            static constexpr long WIDTH = d_model;
            template <typename SUBNET> using apply = /*!see the implementation header!*/;
            static std::string describe();
        };

        template <long d_model, long num_experts, long top_k, long expert_hidden, long shared_hidden>
        struct token_experts_ffn
        {
            /*!
                REQUIREMENTS ON TEMPLATE ARGUMENTS
                    - d_model > 0, expert_hidden > 0, shared_hidden > 0
                    - 0 < num_experts <= 1024, 0 < top_k <= num_experts, top_k <= 64

                WHAT THIS OBJECT REPRESENTS
                    hybrid_transformer::token_moe: for each token, the softmax router chooses
                    top_k of num_experts SwiGLU experts of expert_hidden values
                    (token_experts), beside a shared SwiGLU expert of shared_hidden values
                    weighed by sigmoid(w . x).  The experts are balanced as
                    hybrid_decoder_config::configure() sets them.
            !*/
            static constexpr long WIDTH = d_model;
            template <typename SUBNET> using apply = /*!see the implementation header!*/;
            static std::string describe();
        };

        template <long d_model, long num_experts, long top_k, long expert_hidden, long latent_dim,
            long shared_hidden>
        struct latent_experts_ffn
        {
            /*!
                REQUIREMENTS ON TEMPLATE ARGUMENTS
                    - d_model > 0, expert_hidden > 0, latent_dim > 0, shared_hidden > 0
                    - 0 < num_experts <= 1024, 0 < top_k <= num_experts, top_k <= 64

                WHAT THIS OBJECT REPRESENTS
                    hybrid_transformer::latent_moe: for each token, the sigmoid router
                    chooses top_k of num_experts squared ReLU experts that read and write a
                    latent space of latent_dim values (latent_experts), beside a shared
                    squared ReLU expert of shared_hidden values.
            !*/
            static constexpr long WIDTH = d_model;
            template <typename SUBNET> using apply = /*!see the implementation header!*/;
            static std::string describe();
        };

        template <typename... MIXERS>
        struct mixer_cycle
        {
            /*!
                REQUIREMENTS ON TEMPLATE ARGUMENTS
                    - sizeof...(MIXERS) > 0
                    - Each of MIXERS is mamba3_mixer, delta_mixer, attention_mixer or
                      differential_mixer of hybrid_transformer, an attention_mixer being causal.

                WHAT THIS OBJECT REPRESENTS
                    The mixers of the layers of a hybrid decoder, in the order they take from the
                    bottom, again and again: the layer of rank r, counted from 1, mixes the
                    tokens with the mixer (r - 1) % LENGTH.  Three gated delta networks then a
                    gated attention, as in the qwen4 family, are
                        mixer_cycle<delta_mixer<...>, delta_mixer<...>, delta_mixer<...>,
                            attention_mixer<...>>
                    and the order of the mixers of the olala family, four Mamba-3 layers then a
                    differential attention, is
                        mixer_cycle<mamba3_mixer<...>, mamba3_mixer<...>, mamba3_mixer<...>,
                            mamba3_mixer<...>, differential_mixer<...>>.
            !*/
            static constexpr long LENGTH = sizeof...(MIXERS);
            template <long index>
            using at = /*!the mixer of that index, from 0!*/;
            static constexpr bool has_width(long d);
            /*!
                ensures
                    - Returns true when every mixer reads and writes rows of d values.
            !*/
            static std::vector<std::string> letters();
            /*!
                ensures
                    - Returns the letter of each mixer: M for Mamba-3, D for a gated delta
                      network, A for a gated attention, V for a differential attention.
            !*/
            static std::vector<std::string> descriptions();
            /*!
                ensures
                    - Returns a line describing each mixer, in the order of the cycle.
            !*/
        };

        template <typename SUBNET> using tokens_tag = add_tag_layer<4403, SUBNET>;
        /*!
            The tag on the token identifiers of a hybrid decoder, below its embedding table:
            its memory of n-grams reads the identifiers from it.
        !*/

        struct no_ngram_memory
        {
            /*!
                WHAT THIS OBJECT REPRESENTS
                    A hybrid decoder without a memory of n-grams.
            !*/
            static constexpr long AFTER_LAYER = 0;
            static constexpr unsigned long long TABLE_BASE = 0;
            template <long layers_below, long streams, template <typename> class TOKENS, typename SUBNET>
            using insert = SUBNET;
            static std::string describe();
        };

        template <long ngram, long heads_per_ngram, long head_dim, long kernel, long after_layer,
            unsigned long long table_base>
        struct ngram_memory
        {
            /*!
                REQUIREMENTS ON TEMPLATE ARGUMENTS
                    - ngram >= 2, heads_per_ngram > 0, head_dim > 0, kernel > 0
                    - after_layer > 0
                    - 1 < table_base <= 2^24, and the table holds at most 2^24 rows: with
                      H == HEAD_COUNT, H * table_base + 154 * H * (H + 1) / 2 <= 2^24, a bound
                      on the successive primes from table_base that the heads take

                WHAT THIS OBJECT REPRESENTS
                    A memory of n-grams above the layer of rank after_layer: an
                    ngram_embeddings layer (ngram_embeddings_abstract.h) that hashes the
                    n-grams of 2 to ngram tokens ending at each token into
                    HEAD_COUNT == (ngram - 1) * heads_per_ngram heads, each reading one row of
                    head_dim values from a table whose rows per head are the successive primes
                    from table_base, and adds the rows, gated
                    by the state, to each stream.  Its convolution has kernel taps.  A token
                    reads a few rows of the table and none of its products: the table holds
                    parameters that cost memory and no computation.

                    insert<layers_below, streams, TOKENS, SUBNET> is SUBNET with that layer
                    above it when layers_below == after_layer, and SUBNET otherwise.
            !*/
            static constexpr long AFTER_LAYER = after_layer;
            static constexpr unsigned long long TABLE_BASE = table_base;
            static constexpr unsigned long long HEAD_COUNT = (ngram - 1) * heads_per_ngram;
            template <long layers_below, long streams, template <typename> class TOKENS, typename SUBNET>
            using insert = /*!see the implementation header!*/;
            static std::string describe();
        };
    }

// ----------------------------------------------------------------------------------------

    template <
        long vocab_size,
        long num_layers,
        long embedding_dim,
        typename CYCLE,
        typename FFN,
        typename MEMORY = hybrid_decoder::no_ngram_memory,
        long streams = 1,
        long stream_rank = 16
        >
    struct hybrid_decoder_config
    {
        /*!
            REQUIREMENTS ON TEMPLATE ARGUMENTS
                - vocab_size > 0, num_layers > 0, embedding_dim > 0
                - CYCLE is a hybrid_decoder::mixer_cycle whose mixers have the width
                  embedding_dim.
                - FFN is a feed-forward part of hybrid_decoder of width embedding_dim.
                - MEMORY is hybrid_decoder::no_ngram_memory or a hybrid_decoder::ngram_memory
                  whose after_layer is below num_layers.
                - streams > 0, stream_rank > 0

            WHAT THIS OBJECT REPRESENTS
                The configuration of a decoder whose layers take their token mixers from a
                cycle of one or more mixers of up to four kinds, as the Cygnus models of the
                library (decoder_models_abstract.h) and the hybrid decoders of the qwen4 family
                do; the olala family keeps such an order of mixers between geodesic updates,
                which this configuration does not hold:
                    - the token embeddings, over the token identifiers that
                      hybrid_decoder::tokens_tag marks;
                    - num_layers layers; the layer of rank r, counted from 1 at the bottom,
                      mixes the tokens with the mixer (r - 1) % CYCLE::LENGTH of CYCLE, then
                      applies FFN;
                    - with MEMORY a memory of n-grams, the memory above the layer of rank
                      MEMORY::AFTER_LAYER;
                    - a final RMSNorm, the bias-free output projection to vocab_size values
                      and the per-token cross-entropy loss.
                With streams == 1, each sublayer of a layer reads the RMS-normalized state and
                adds its output to it (pre-norm).  With streams > 1 the state is held as streams
                copies behind hyper-connections (hyper_connections_abstract.h) of rank
                stream_rank: hyper_expand above the embeddings, hyper_block around each
                sublayer, hyper_merge below the final norm.

                When CYCLE::LENGTH divides num_layers, one repeat layer (core_abstract.h) holds
                the cycles of layers above the one that holds the memory of the n-grams, or
                every cycle when MEMORY is no_ngram_memory: their type is compiled once,
                whatever their number, which bounds the memory and the time a compiler takes for
                a deep decoder.  There is no repeat layer when the cycle that holds the memory is
                the top one.

                The mixers are causal.  They keep a state of bounded size (Mamba-3, gated delta
                networks) or their keys and values (attention) in the prefill and incremental
                modes of network_context: a sequence read in pieces gives what it gives whole,
                and a generation reads its prompt once and each new token alone.  Leading
                padding marked in network_context enters every mixer as nothing.

                The exported constants, as those of the templates of hybrid_decoder, have
                definitions outside the class, so that a reference to one of them, such as an
                argument of std::min, links in C++14.

            EXPORTED CONSTANTS
                - VOCAB_SIZE == vocab_size, NUM_LAYERS == num_layers,
                  EMBEDDING_DIM == embedding_dim, CYCLE_LENGTH == CYCLE::LENGTH,
                  STREAMS == streams, STREAM_RANK == stream_rank

            EXPORTED TYPES
                - input_layer: the embedding table over input<matrix<int, 0, 1>>, a sequence
                  of token identifiers below vocab_size.
                - subnet: the layers over input_layer, the input of the final norm.
                - network_type<is_training>: the full network.  The type is the same for both
                  values of is_training: the layers read their mode from network_context.
        !*/

        static constexpr long VOCAB_SIZE = vocab_size;
        static constexpr long NUM_LAYERS = num_layers;
        static constexpr long EMBEDDING_DIM = embedding_dim;
        static constexpr long CYCLE_LENGTH = CYCLE::LENGTH;
        static constexpr long STREAMS = streams;
        static constexpr long STREAM_RANK = stream_rank;

        using input_layer = /*!see the implementation header!*/;
        using subnet = /*!see the implementation header!*/;
        template <bool is_training>
        using network_type = /*!see the implementation header!*/;

        template <typename net_type>
        static void configure (
            net_type& net,
            long end_of_text = -1,
            double bias_update_rate = 0,
            double balance_loss_weight = 1e-2
        );
        /*!
            requires
                - net_type is network_type<true> or network_type<false>
                - end_of_text < vocab_size
                - bias_update_rate >= 0, balance_loss_weight >= 0
                - No forward pass ran on net before its first configure(): a memory of n-grams
                  whose parameters are allocated hashes the tokens below vocab_size with the
                  rows from MEMORY::TABLE_BASE, which a DLIB_CASSERT checks.  A forward pass run
                  first draws the memory from the defaults of its layer, which that check finds
                  unless vocab_size and MEMORY::TABLE_BASE equal those defaults (65536 and 1009).
            ensures
                - Gives the layers of net the settings of this configuration that their
                  types do not carry; a network built from it is configured once, before its
                  first forward pass:
                    - the memory of the n-grams, when its parameters are not allocated yet,
                      hashes the tokens below vocab_size with a table whose rows per head are
                      the successive primes from MEMORY::TABLE_BASE, and cuts its n-grams at
                      end_of_text (no token cuts them when end_of_text < 0).  A memory whose
                      parameters are allocated, by a forward pass or in an archive, keeps its
                      hash, its end of text and its table;
                    - the routed experts move their selection bias by bias_update_rate at the
                      end of each backward pass and add a balance loss of weight
                      balance_loss_weight (routed_experts_ in experts_abstract.h).  The
                      selection bias is a state of the layers outside their parameters: a
                      training that copies or averages parameters alone, such as a federated
                      round or the copy of a network for its evaluation, leaves it behind,
                      which the default rate of 0 avoids, the balance loss reaching the routers
                      through their parameters.
                - A network read from an archive holds these settings already.
        !*/

        template <typename net_type>
        static size_t active_parameters (
            const net_type& net
        );
        /*!
            requires
                - net_type is network_type<true> or network_type<false>, set up by a forward
                  pass or read from an archive.
            ensures
                - Returns the parameters a token reads: count_parameters(net) less the experts
                  each layer of experts does not choose for it and the rows of the table of the
                  n-grams other than the one it reads in each head.  The embedding table of the
                  tokens counts whole, as the output projection does.
        !*/

        static std::string layer_pattern (
        );
        /*!
            ensures
                - Returns one letter per layer from the bottom: M for a Mamba-3 layer, D for a
                  gated delta network, A for a gated attention, V for a differential
                  attention.
        !*/

        struct model_info
        {
            static std::string describe();
            /*!
                ensures
                    - Returns a multi-line human-readable summary of the configuration.
            !*/
        };
    };

}

#endif // DLIB_DECODER_TRANSFORMER_CONFIG_ABSTRACT_H_
