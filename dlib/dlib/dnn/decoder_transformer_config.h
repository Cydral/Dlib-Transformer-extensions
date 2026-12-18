// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef DLIB_DECODER_TRANSFORMER_CONFIG_H_
#define DLIB_DECODER_TRANSFORMER_CONFIG_H_

#include "decoder_transformer_config_abstract.h"
#include "modality_fusion.h"
#include "vision_transformer.h"

#include "transformer_config.h"
#include "transformer.h"
#include "hyper_connections.h"
#include "ngram_embeddings.h"
#include <algorithm>
#include <initializer_list>
#include <string>
#include <sstream>
#include <tuple>
#include <type_traits>
#include <vector>

namespace dlib
{
    /* High-level configuration of a Llama-family decoder-only transformer (token
       embeddings, pre-norm GQA + SwiGLU blocks, final RMSNorm and bias-free output
       head). Serves both as the reconstruction target of the GGUF import and as a
       directly trainable structure. See decoder_transformer_config_abstract.h for
       the full contract, requirements and exported types. */
    template <
        long vocab_size,
        long num_layers,
        long num_heads,
        long num_kv_heads,
        long embedding_dim,
        long ffn_num,
        long ffn_den,
        long head_dim = embedding_dim / num_heads,
        bool use_qk_norm = false,
        template <typename> class MODALITY = no_modality
    >
    struct decoder_transformer_config
    {
        static constexpr long VOCAB_SIZE    = vocab_size;
        static constexpr long NUM_LAYERS    = num_layers;
        static constexpr long NUM_HEADS     = num_heads;
        static constexpr long NUM_KV_HEADS  = num_kv_heads;
        static constexpr long EMBEDDING_DIM = embedding_dim;
        static constexpr long HEAD_DIM      = head_dim;
        static constexpr bool USE_QK_NORM   = use_qk_norm;
        static constexpr long FFN_NUM       = ffn_num;
        static constexpr long FFN_DEN       = ffn_den;
        static constexpr long FFN_HIDDEN    = embedding_dim * ffn_num / ffn_den;

        /* The decoder stack: num_layers pre-norm GQA + SwiGLU blocks over the token
           embeddings, with ACT disabled, the exact feed-forward ratio, and bias-free
           feed-forward projections (Llama carries no bias). */
        /* MODALITY sits between the embeddings and the first block, which is the only
           place a modality other than text can enter: below it there are identifiers and
           no vectors, above it the stack no longer knows where a vector came from. The
           default, no_modality, is a plain alias, so a text-only model gains no layer at
           all, keeps its network type and reads its existing archives unchanged. */
        using subnet = gqa_transformer_unified::transformer_stack<
            NUM_LAYERS, EMBEDDING_DIM, NUM_HEADS, NUM_KV_HEADS,
            MODALITY<embeddings<VOCAB_SIZE, EMBEDDING_DIM, input<matrix<int, 0, 1>>>>,
            /*UseAct=*/false, FFN_NUM, FFN_DEN, /*FFN linear=*/linear_no_bias,
            /*head_dim=*/HEAD_DIM, /*use_qk_norm=*/USE_QK_NORM>;

        /* The full network: final RMSNorm + bias-free output projection + per-token loss
           head. The is_training flag is accepted for API symmetry with the other
           configurations; the attention layer selects its training or inference behavior at
           run time, so the network type itself is identical in both cases. */
        template <bool is_training>
        using network_type = loss_cross_entropy_per_token<linear_no_bias<VOCAB_SIZE, rms_norm<subnet>>>;

        struct model_info
        {
            static std::string describe()
            {
                std::ostringstream o;
                o << "decoder_transformer_config\n"
                  << "  vocab        : " << VOCAB_SIZE << "\n"
                  << "  layers       : " << NUM_LAYERS << "\n"
                  << "  heads        : " << NUM_HEADS << " (kv " << NUM_KV_HEADS
                  << ", head_dim " << HEAD_DIM << ")\n"
                  << "  d_model      : " << EMBEDDING_DIM << "\n"
                  << "  qk_norm      : " << (USE_QK_NORM ? "on" : "off") << "\n"
                  << "  ffn_hidden   : " << FFN_HIDDEN
                  << " (= d_model * " << FFN_NUM << " / " << FFN_DEN << ")";
                return o.str();
            }
        };
    };

// ----------------------------------------------------------------------------------------

    /* A decoder and a vision tower as one parameterizable model.

       This exists so that the composition is named once, here, rather than assembled by
       hand wherever a multimodal model is declared. It also makes one class of mistake
       impossible to express: the projector width is not a parameter, it is embedding_dim,
       since a tower whose vectors do not have the width of the decoder they feed is not a
       model but two files that happen to sit in the same directory.

       The two halves remain usable apart. vision_transformer_config is a backbone in its
       own right, with its own pooling and heads for classification, metric learning or a
       self-supervised objective, and decoder_transformer_config left to its default policy
       is the text-only model it always was, with the same network type and the same
       archives. This struct is their composition, not their home. */
    template <
        // Decoder
        long vocab_size,
        long num_layers,
        long num_heads,
        long num_kv_heads,
        long embedding_dim,
        long ffn_num,
        long ffn_den,
        // Vision tower
        long image_size,
        long patch_size,
        long vision_width,
        long vision_layers,
        long vision_heads,
        long vision_ffn,
        long shuffle_factor,
        // Options
        long head_dim = embedding_dim / num_heads,
        bool use_qk_norm = false
    >
    struct multimodal_transformer_config
    {
        static constexpr long VOCAB_SIZE     = vocab_size;
        static constexpr long NUM_LAYERS     = num_layers;
        static constexpr long NUM_HEADS      = num_heads;
        static constexpr long NUM_KV_HEADS   = num_kv_heads;
        static constexpr long EMBEDDING_DIM  = embedding_dim;
        static constexpr long HEAD_DIM       = head_dim;
        static constexpr long FFN_HIDDEN     = embedding_dim * ffn_num / ffn_den;

        using vision_tower = vision_transformer_config<image_size, patch_size, vision_width,
            vision_layers, vision_heads, vision_ffn, shuffle_factor, embedding_dim>;

        // Positions a prompt must reserve for one image.
        static constexpr long VISUAL_TOKENS = vision_tower::NUM_TOKENS;

        /* The policy handed to the decoder: one layer above the embeddings, holding the
           tower and writing its vectors over the reserved positions. */
        template <typename SUBNET>
        using vision_modality = visual_fusion<typename vision_tower::network_type,
            VISUAL_TOKENS, EMBEDDING_DIM, SUBNET>;

        using text = decoder_transformer_config<vocab_size, num_layers, num_heads,
            num_kv_heads, embedding_dim, ffn_num, ffn_den, head_dim, use_qk_norm,
            vision_modality>;

        using subnet = typename text::subnet;

        template <bool is_training>
        using network_type = typename text::template network_type<is_training>;

        struct model_info
        {
            static std::string describe()
            {
                std::ostringstream o;
                o << "multimodal_transformer_config\n"
                  << "  decoder      : " << NUM_LAYERS << " layers, " << NUM_HEADS
                  << " heads, " << NUM_KV_HEADS << " kv heads, width " << EMBEDDING_DIM
                  << ", ffn " << FFN_HIDDEN << "\n"
                  << "  vocabulary   : " << VOCAB_SIZE << "\n"
                  << "  vision       : " << vision_layers << " layers, " << vision_heads
                  << " heads, width " << vision_width << ", ffn " << vision_ffn << "\n"
                  << "  image        : " << image_size << " (patches of " << patch_size
                  << "), " << VISUAL_TOKENS << " positions per image";
                return o.str();
            }
        };
    };

// ----------------------------------------------------------------------------------------

    /* The parts of a hybrid decoder (hybrid_decoder_config below): its feed-forward sublayers
       and its memory of n-grams. Its mixers are the structs of hybrid_transformer. See
       decoder_transformer_config_abstract.h for the contract of each part. */
    namespace hybrid_decoder
    {
        template <long d_model, long hidden>
        struct squared_relu_ffn
        {
            static_assert(d_model > 0 && hidden > 0, "the widths of a feed-forward sublayer must be positive");
            static constexpr long WIDTH = d_model;
            template <typename SUBNET>
            using apply = hybrid_transformer::squared_feed_forward<d_model, hidden, SUBNET>;
            static std::string describe()
            {
                return "squared ReLU feed-forward, hidden width " + std::to_string(hidden);
            }
        };

        template <long d_model, long hidden>
        struct swiglu_ffn
        {
            static_assert(d_model > 0 && hidden > 0, "the widths of a feed-forward sublayer must be positive");
            static constexpr long WIDTH = d_model;
            template <typename SUBNET>
            using apply = swiglu<d_model, hidden, d_model, SUBNET, linear_no_bias>;
            static std::string describe()
            {
                return "SwiGLU feed-forward, hidden width " + std::to_string(hidden);
            }
        };

        template <long d_model, long num_experts, long top_k, long expert_hidden, long shared_hidden>
        struct token_experts_ffn
        {
            static_assert(d_model > 0 && expert_hidden > 0 && shared_hidden > 0,
                "the widths of a feed-forward sublayer must be positive");
            static_assert(num_experts > 0 && num_experts <= 1024 && top_k > 0 && top_k <= num_experts && top_k <= 64,
                "a mixture chooses between 1 and 64 of its experts, at most 1024");
            static constexpr long WIDTH = d_model;
            template <typename SUBNET>
            using apply = hybrid_transformer::token_moe<d_model, num_experts, top_k, expert_hidden, shared_hidden,
                SUBNET>;
            static std::string describe()
            {
                return std::to_string(top_k) + " of " + std::to_string(num_experts) +
                    " SwiGLU experts per token (softmax router), hidden width " + std::to_string(expert_hidden) +
                    ", beside a gated shared expert of hidden width " + std::to_string(shared_hidden);
            }
        };

        template <long d_model, long num_experts, long top_k, long expert_hidden, long latent_dim,
            long shared_hidden>
        struct latent_experts_ffn
        {
            static_assert(d_model > 0 && expert_hidden > 0 && latent_dim > 0 && shared_hidden > 0,
                "the widths of a feed-forward sublayer must be positive");
            static_assert(num_experts > 0 && num_experts <= 1024 && top_k > 0 && top_k <= num_experts && top_k <= 64,
                "a mixture chooses between 1 and 64 of its experts, at most 1024");
            static constexpr long WIDTH = d_model;
            template <typename SUBNET>
            using apply = hybrid_transformer::latent_moe<d_model, num_experts, top_k, expert_hidden, latent_dim,
                shared_hidden, SUBNET>;
            static std::string describe()
            {
                return std::to_string(top_k) + " of " + std::to_string(num_experts) +
                    " squared ReLU experts per token (sigmoid router) in a latent space of " +
                    std::to_string(latent_dim) + ", hidden width " + std::to_string(expert_hidden) +
                    ", beside a shared expert of hidden width " + std::to_string(shared_hidden);
            }
        };

        // The token identifiers of a hybrid decoder, as its memory of n-grams reads them.
        template <typename SUBNET> using tokens_tag = add_tag_layer<4403, SUBNET>;

        namespace impl
        {
            // The constants of a decoder without a memory of n-grams, defined outside their class, which a reference
            // to one of them needs before C++17.
            template <long after_layer, unsigned long long table_base>
            struct memory_place
            {
                static constexpr long AFTER_LAYER = after_layer;
                static constexpr unsigned long long TABLE_BASE = table_base;
            };
            template <long a, unsigned long long b> constexpr long memory_place<a, b>::AFTER_LAYER;
            template <long a, unsigned long long b> constexpr unsigned long long memory_place<a, b>::TABLE_BASE;
        }

        struct no_ngram_memory : impl::memory_place<0, 0>
        {
            template <long layers_below, long streams, template <typename> class TOKENS, typename SUBNET>
            using insert = SUBNET;
            static std::string describe() { return "none"; }
        };

        template <long ngram, long heads_per_ngram, long head_dim, long kernel, long after_layer,
            unsigned long long table_base>
        struct ngram_memory
        {
            static_assert(ngram >= 2 && heads_per_ngram > 0 && head_dim > 0 && kernel > 0,
                "a memory of n-grams reads n-grams of 2 tokens or more, with one head or more of one value or "
                "more, through a convolution of one tap or more");
            static_assert(after_layer > 0, "the memory of the n-grams sits above a layer");
            /* The heads take the successive primes from table_base, and no two successive primes below
               2^24 lie more than 154 apart: the H heads hold at most H * table_base + 154 * H * (H + 1) / 2
               rows, read as single precision values. */
            static constexpr unsigned long long HEAD_COUNT = static_cast<unsigned long long>(ngram - 1) *
                static_cast<unsigned long long>(heads_per_ngram);
            static_assert(table_base > 1 && table_base <= (1ull << 24) && HEAD_COUNT <= (1ull << 24) &&
                HEAD_COUNT * table_base + 154 * HEAD_COUNT * (HEAD_COUNT + 1) / 2 <= (1ull << 24),
                "the table of the n-grams holds at most 2^24 rows");
            static constexpr long AFTER_LAYER = after_layer;
            static constexpr unsigned long long TABLE_BASE = table_base;
            template <long layers_below, long streams, template <typename> class TOKENS, typename SUBNET>
            using insert = typename std::conditional<layers_below == after_layer,
                ngram_embeddings<streams, ngram, heads_per_ngram, head_dim, kernel, TOKENS, SUBNET>, SUBNET>::type;
            static std::string describe()
            {
                return "n-grams of 2 to " + std::to_string(ngram) + " tokens hashed into " +
                    std::to_string((ngram - 1) * heads_per_ngram) + " heads of about " + std::to_string(table_base) +
                    " rows of " + std::to_string(head_dim) + " values, above layer " + std::to_string(after_layer);
            }
        };

        namespace impl
        {
            template <typename MIXER> struct mixer_traits;

            template <long d, long heads, long kv_heads, long head_dim, long rotary_dim, bool causal>
            struct mixer_traits<hybrid_transformer::attention_mixer<d, heads, kv_heads, head_dim, rotary_dim, causal>>
            {
                static_assert(causal, "a decoder predicts each token from those before it: its attention is causal");
                static constexpr long WIDTH = d;
                static std::string letter() { return "A"; }
                static std::string describe()
                {
                    return "gated attention, " + std::to_string(heads) + " query heads on " +
                        std::to_string(kv_heads) + " key-value heads of " + std::to_string(head_dim) +
                        ", rotated values " + std::to_string(rotary_dim);
                }
            };

            template <long d, long heads, long channels, long state, long rank, long rotated>
            struct mixer_traits<hybrid_transformer::mamba3_mixer<d, heads, channels, state, rank, rotated>>
            {
                static constexpr long WIDTH = d;
                static std::string letter() { return "M"; }
                static std::string describe()
                {
                    return "Mamba-3, " + std::to_string(heads) + " heads of " + std::to_string(channels) +
                        " channels, state " + std::to_string(state) + ", rank " + std::to_string(rank) +
                        ", rotated pairs " + std::to_string(rotated);
                }
            };

            template <long d, long key_heads, long key_dim, long value_heads, long value_dim>
            struct mixer_traits<hybrid_transformer::delta_mixer<d, key_heads, key_dim, value_heads, value_dim>>
            {
                static constexpr long WIDTH = d;
                static std::string letter() { return "D"; }
                static std::string describe()
                {
                    return "gated delta network, " + std::to_string(key_heads) + " key heads of " +
                        std::to_string(key_dim) + ", " + std::to_string(value_heads) + " value heads of " +
                        std::to_string(value_dim);
                }
            };

            template <long d, long heads, long kv_heads, long head_dim, long tpa_rank>
            struct mixer_traits<hybrid_transformer::differential_mixer<d, heads, kv_heads, head_dim, tpa_rank>>
            {
                static constexpr long WIDTH = d;
                static std::string letter() { return "V"; }
                static std::string describe()
                {
                    return "differential attention, " + std::to_string(heads) + " query heads on " +
                        std::to_string(kv_heads) + " key-value heads of " + std::to_string(head_dim) +
                        ", tensor products of rank " + std::to_string(tpa_rank);
                }
            };

            // A layer: its mixer, then its feed-forward sublayer, each reading the normalized state.
            template <long streams, long rank, typename MIXER, typename FFN, typename SUBNET>
            struct decoder_layer
            {
                using type = hyper_block<streams, rank, FFN::template apply,
                    hyper_block<streams, rank, MIXER::template apply, SUBNET>>;
            };
            template <long rank, typename MIXER, typename FFN, typename SUBNET>
            struct decoder_layer<1, rank, MIXER, FFN, SUBNET>
            {
                // The tag 4 belongs to the residual stream: no mixer and no feed-forward sublayer holds one.
                using type = add_prev4<typename FFN::template apply<rms_norm<tag4<
                    add_prev4<typename MIXER::template apply<rms_norm<tag4<SUBNET>>>>>>>>;
            };

            // The layers of rank 1 to remaining, counted from the bottom, the layer of rank r mixing with the
            // mixer (r - 1) % CYCLE::LENGTH of the cycle.
            template <long remaining, typename CYCLE, typename FFN, typename MEMORY, long streams, long rank,
                typename SUBNET>
            struct stack
            {
                using mixer = typename CYCLE::template at<(remaining - 1) % CYCLE::LENGTH>;
                using below = typename MEMORY::template insert<remaining - 1, streams, tokens_tag,
                    typename stack<remaining - 1, CYCLE, FFN, MEMORY, streams, rank, SUBNET>::type>;
                using type = typename decoder_layer<streams, rank, mixer, FFN, below>::type;
            };
            template <typename CYCLE, typename FFN, typename MEMORY, long streams, long rank, typename SUBNET>
            struct stack<0, CYCLE, FFN, MEMORY, streams, rank, SUBNET>
            {
                using type = SUBNET;
            };

            template <long count, template <typename> class GROUP, typename SUBNET>
            struct repeated
            {
                using type = repeat<count, GROUP, SUBNET>;
            };
            template <template <typename> class GROUP, typename SUBNET>
            struct repeated<0, GROUP, SUBNET>
            {
                using type = SUBNET;
            };

            /* The layers over INPUT. When the cycle divides the layers, the cycles above the one that holds
               the memory of the n-grams are one type that repeat holds, which a compiler builds once whatever
               their number. */
            template <long num_layers, typename CYCLE, typename FFN, typename MEMORY, long streams, long rank,
                typename INPUT, bool grouped = (num_layers % CYCLE::LENGTH == 0)>
            struct layers
            {
                using type = typename stack<num_layers, CYCLE, FFN, MEMORY, streams, rank, INPUT>::type;
            };
            template <long num_layers, typename CYCLE, typename FFN, typename MEMORY, long streams, long rank,
                typename INPUT>
            struct layers<num_layers, CYCLE, FFN, MEMORY, streams, rank, INPUT, true>
            {
                // The cycles at the bottom that hold the memory of the n-grams.
                static constexpr long below = (MEMORY::AFTER_LAYER + CYCLE::LENGTH - 1) / CYCLE::LENGTH *
                    CYCLE::LENGTH;
                template <typename SUBNET>
                using group = typename stack<CYCLE::LENGTH, CYCLE, FFN, no_ngram_memory, streams, rank, SUBNET>::type;
                using bottom = typename MEMORY::template insert<below, streams, tokens_tag,
                    typename stack<below, CYCLE, FFN, MEMORY, streams, rank, INPUT>::type>;
                using type = typename repeated<(num_layers - below) / CYCLE::LENGTH, group, bottom>::type;
            };

            // The layers over the embeddings, behind hyper-connections when there are several streams.
            template <long num_layers, typename CYCLE, typename FFN, typename MEMORY, long streams, long rank,
                typename INPUT>
            struct body
            {
                using type = hyper_merge<streams, rank, typename layers<num_layers, CYCLE, FFN, MEMORY, streams, rank,
                    hyper_expand<streams, INPUT>>::type>;
            };
            template <long num_layers, typename CYCLE, typename FFN, typename MEMORY, long rank, typename INPUT>
            struct body<num_layers, CYCLE, FFN, MEMORY, 1, rank, INPUT>
            {
                using type = typename layers<num_layers, CYCLE, FFN, MEMORY, 1, rank, INPUT>::type;
            };

            constexpr bool all_of(std::initializer_list<bool> values)
            {
                for (bool v : values)
                    if (!v) return false;
                return true;
            }

            // The parameters of a network that a token does not read.
            struct idle_parameters
            {
                size_t* count;

                template <long S, long N, long HP, long HD, long K, template <typename> class T>
                void operator()(const ngram_embeddings_<S, N, HP, HD, K, T>& l) const
                {
                    // A token reads one row of each head.
                    if (l.get_layer_params().size() != 0)
                        *count += static_cast<size_t>(l.table_rows() - ngram_embeddings_<S, N, HP, HD, K, T>::HEADS) *
                            static_cast<size_t>(HD);
                }

                template <long ED, long NE, long TK, long EH, long LD, expert_gating G, expert_activation A>
                void operator()(const routed_experts_<ED, NE, TK, EH, LD, G, A>& l) const
                {
                    // A token reads the experts it chooses.
                    if (l.get_layer_params().size() != 0)
                        *count += static_cast<size_t>(NE - TK) *
                            static_cast<size_t>(routed_experts_<ED, NE, TK, EH, LD, G, A>::EXPERT_PARAMS);
                }

                template <typename LAYER>
                void operator()(const LAYER&) const {}
            };

            // The settings a hybrid decoder takes before its first forward pass.
            template <long vocab_size, unsigned long long table_base>
            struct setup
            {
                long end_of_text;
                double bias_update_rate;
                double balance_loss_weight;

                template <long S, long N, long HP, long HD, long K, template <typename> class T>
                void operator()(ngram_embeddings_<S, N, HP, HD, K, T>& l) const
                {
                    // A layer whose table is allocated keeps its hash and its table, which a forward pass
                    // run before configure() would have drawn from the defaults of the layer.
                    if (l.get_layer_params().size() == 0)
                        l = ngram_embeddings_<S, N, HP, HD, K, T>(vocab_size, end_of_text, table_base);
                    else
                        DLIB_CASSERT(l.get_vocab_bound() == vocab_size && l.get_table_base() == table_base,
                            "the memory of the n-grams was set up by a forward pass before configure(), or read "
                            "from the archive of another configuration");
                }

                template <long ED, long NE, long TK, long EH, long LD, expert_gating G, expert_activation A>
                void operator()(routed_experts_<ED, NE, TK, EH, LD, G, A>& l) const
                {
                    l.set_bias_update_rate(bias_update_rate);
                    l.set_balance_loss_weight(balance_loss_weight);
                }

                template <typename LAYER>
                void operator()(LAYER&) const {}
            };
        }

        template <typename... MIXERS>
        struct mixer_cycle
        {
            static_assert(sizeof...(MIXERS) > 0, "a cycle holds one mixer or more");
            static constexpr long LENGTH = static_cast<long>(sizeof...(MIXERS));
            template <long index>
            using at = typename std::tuple_element<static_cast<size_t>(index), std::tuple<MIXERS...>>::type;
            static constexpr bool has_width(long d)
            {
                return impl::all_of({ impl::mixer_traits<MIXERS>::WIDTH == d... });
            }
            static std::vector<std::string> letters() { return { impl::mixer_traits<MIXERS>::letter()... }; }
            static std::vector<std::string> descriptions() { return { impl::mixer_traits<MIXERS>::describe()... }; }
        };

        // The definitions of the constants of the templates above, which a reference to one of them needs before
        // C++17.
        template <long d, long h> constexpr long squared_relu_ffn<d, h>::WIDTH;
        template <long d, long h> constexpr long swiglu_ffn<d, h>::WIDTH;
        template <long d, long e, long k, long eh, long sh> constexpr long token_experts_ffn<d, e, k, eh, sh>::WIDTH;
        template <long d, long e, long k, long eh, long ld, long sh>
        constexpr long latent_experts_ffn<d, e, k, eh, ld, sh>::WIDTH;
        template <long n, long hp, long hd, long k, long a, unsigned long long b>
        constexpr long ngram_memory<n, hp, hd, k, a, b>::AFTER_LAYER;
        template <long n, long hp, long hd, long k, long a, unsigned long long b>
        constexpr unsigned long long ngram_memory<n, hp, hd, k, a, b>::TABLE_BASE;
        template <long n, long hp, long hd, long k, long a, unsigned long long b>
        constexpr unsigned long long ngram_memory<n, hp, hd, k, a, b>::HEAD_COUNT;
        template <typename... MIXERS> constexpr long mixer_cycle<MIXERS...>::LENGTH;
    }

    /* A decoder of interleaved mixers: num_layers layers over the token embeddings, the layer of
       rank r (from 1) mixing the tokens with the mixer (r - 1) % CYCLE::LENGTH of the cycle, then
       applying FFN; an optional memory of n-grams above one layer, and the residual stream split
       into several streams behind hyper-connections when streams is above 1. See
       decoder_transformer_config_abstract.h for the full contract. */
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
        static constexpr long VOCAB_SIZE = vocab_size;
        static constexpr long NUM_LAYERS = num_layers;
        static constexpr long EMBEDDING_DIM = embedding_dim;
        static constexpr long CYCLE_LENGTH = CYCLE::LENGTH;
        static constexpr long STREAMS = streams;
        static constexpr long STREAM_RANK = stream_rank;

        static_assert(vocab_size > 0 && num_layers > 0 && embedding_dim > 0,
            "the vocabulary, the layers and the width of a decoder must be positive");
        static_assert(streams > 0 && stream_rank > 0, "a decoder has one stream or more");
        static_assert(CYCLE::has_width(embedding_dim) && FFN::WIDTH == embedding_dim,
            "the mixers and the feed-forward sublayer have the width of the embeddings");
        static_assert(MEMORY::AFTER_LAYER < num_layers, "the memory of the n-grams sits below the last layer");

        using input_layer = embeddings<VOCAB_SIZE, EMBEDDING_DIM, hybrid_decoder::tokens_tag<
            input<matrix<int, 0, 1>>>>;

        using subnet = typename hybrid_decoder::impl::body<num_layers, CYCLE, FFN, MEMORY, streams, stream_rank,
            input_layer>::type;

        /* The full network: the layers, a final RMSNorm and the bias-free output projection under
           the per-token loss. Training and inference share the type: the layers read their mode
           from network_context. */
        template <bool is_training>
        using network_type = loss_cross_entropy_per_token<linear_no_bias<VOCAB_SIZE, rms_norm<subnet>>>;

        template <typename net_type>
        static void configure(
            net_type& net,
            long end_of_text = -1,
            double bias_update_rate = 0,
            double balance_loss_weight = 1e-2
        )
        {
            DLIB_CASSERT(end_of_text < VOCAB_SIZE, "the end of text is a token of the vocabulary, or -1");
            DLIB_CASSERT(bias_update_rate >= 0 && balance_loss_weight >= 0);
            hybrid_decoder::impl::setup<vocab_size, MEMORY::TABLE_BASE> s;
            s.end_of_text = end_of_text < 0 ? -1 : end_of_text;
            s.bias_update_rate = bias_update_rate;
            s.balance_loss_weight = balance_loss_weight;
            visit_computational_layers(net, s);
        }

        template <typename net_type>
        static size_t active_parameters(const net_type& net)
        {
            size_t idle = 0;
            visit_computational_layers(net, hybrid_decoder::impl::idle_parameters{ &idle });
            const size_t total = count_parameters(net);
            return total > idle ? total - idle : 0;
        }

        static std::string layer_pattern()
        {
            const std::vector<std::string> letters = CYCLE::letters();
            std::string pattern;
            for (long r = 0; r < num_layers; ++r)
                pattern += letters[static_cast<size_t>(r % CYCLE::LENGTH)];
            return pattern;
        }

        struct model_info
        {
            static std::string describe()
            {
                std::ostringstream o;
                o << "hybrid_decoder_config\n"
                  << "  vocab        : " << vocab_size << "\n"
                  << "  layers       : " << num_layers << " (" << layer_pattern() << ", from the bottom)\n"
                  << "  d_model      : " << embedding_dim << "\n";
                // Each mixer of the cycle once, by its description.
                const std::vector<std::string> letters = CYCLE::letters(), text = CYCLE::descriptions();
                for (size_t i = 0; i < text.size(); ++i)
                    if (std::find(text.begin(), text.begin() + static_cast<std::ptrdiff_t>(i), text[i]) ==
                        text.begin() + static_cast<std::ptrdiff_t>(i))
                        o << "  mixer " << letters[i] << "      : " << text[i] << "\n";
                o << "  feed-forward : " << FFN::describe() << "\n"
                  << "  n-grams      : " << MEMORY::describe() << "\n"
                  << "  streams      : " << streams;
                if (streams > 1)
                    o << " (hyper-connections of rank " << stream_rank << ")";
                return o.str();
            }
        };
    };

    // The definitions of the constants, which a reference to one of them needs before C++17.
    template <long V, long L, long E, typename C, typename F, typename M, long S, long R>
    constexpr long hybrid_decoder_config<V, L, E, C, F, M, S, R>::VOCAB_SIZE;
    template <long V, long L, long E, typename C, typename F, typename M, long S, long R>
    constexpr long hybrid_decoder_config<V, L, E, C, F, M, S, R>::NUM_LAYERS;
    template <long V, long L, long E, typename C, typename F, typename M, long S, long R>
    constexpr long hybrid_decoder_config<V, L, E, C, F, M, S, R>::EMBEDDING_DIM;
    template <long V, long L, long E, typename C, typename F, typename M, long S, long R>
    constexpr long hybrid_decoder_config<V, L, E, C, F, M, S, R>::CYCLE_LENGTH;
    template <long V, long L, long E, typename C, typename F, typename M, long S, long R>
    constexpr long hybrid_decoder_config<V, L, E, C, F, M, S, R>::STREAMS;
    template <long V, long L, long E, typename C, typename F, typename M, long S, long R>
    constexpr long hybrid_decoder_config<V, L, E, C, F, M, S, R>::STREAM_RANK;

}

#endif // DLIB_DECODER_TRANSFORMER_CONFIG_H_
