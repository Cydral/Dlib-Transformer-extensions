// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
// Catalog of ready-to-instantiate decoder model structures.
//
// Each alias below is a complete, named network structure matching a published
// open-weight model exactly: layer count, head geometry, embedding width, feed-forward
// ratio and vocabulary. These structures are usable on their own, independently of the
// GGUF import machinery, for training from scratch, fine-tuning, or as the typed
// counterpart of an imported model:
//
//     using net_type = tinyllama_1_1b::network_type<false>;
//     net_type net;
//
// Two run-time settings complete each structure, because they are values rather than
// shapes: the RMSNorm epsilon (norm_eps_setter visitor, or set_eps on the layers) and
// the rotary frequency base (attention_config_setter). The documented per-model values
// are listed with each alias; the GGUF import path applies them automatically from the
// container metadata.
//
// Compilation cost scales with the layer count (every block is a distinct type); the
// runtime engine (runtime_transformer.h) is the shape-dynamic alternative when only
// inference is needed.
//
// The catalog ends with Cygnus, the small language models of the library, which it trains
// from scratch: two hybrid_decoder_config (decoder_transformer_config.h) whose repeated
// cycles of layers a compiler builds once.

#ifndef DLIB_DECODER_MODELS_H_
#define DLIB_DECODER_MODELS_H_

#include "decoder_models_abstract.h"

#include "decoder_transformer_config.h"

namespace dlib
{
    /* TinyLlama 1.1B (chat v1.0 and derivatives).
       RMSNorm eps 1e-5, RoPE theta 10000. Derivative fine-tunes sometimes extend the
       vocabulary (e.g. 32003); substitute the first parameter accordingly. */
    using tinyllama_1_1b = decoder_transformer_config<
        /*vocab*/32000, /*layers*/22, /*heads*/32, /*kv_heads*/4,
        /*d_model*/2048, /*ffn*/11, 4>;

    /* SmolLM2 1.7B (instruct). Plain multi-head attention (kv == heads), tied
       embeddings on import. RMSNorm eps 1e-5, RoPE theta 130000. */
    using smollm2_1_7b = decoder_transformer_config<
        /*vocab*/49152, /*layers*/24, /*heads*/32, /*kv_heads*/32,
        /*d_model*/2048, /*ffn*/4, 1>;

    /* Llama-2 7B. RMSNorm eps 1e-5, RoPE theta 10000. */
    using llama2_7b = decoder_transformer_config<
        /*vocab*/32000, /*layers*/32, /*heads*/32, /*kv_heads*/32,
        /*d_model*/4096, /*ffn*/43, 16>;

    /* Mistral 7B v0.1/v0.2 geometry. RMSNorm eps 1e-5, RoPE theta 10000 (v0.1)
       or 1e6 (v0.2+). */
    using mistral_7b = decoder_transformer_config<
        /*vocab*/32000, /*layers*/32, /*heads*/32, /*kv_heads*/8,
        /*d_model*/4096, /*ffn*/7, 2>;

    /* Llama-3 8B. RMSNorm eps 1e-5, RoPE theta 500000. */
    using llama3_8b = decoder_transformer_config<
        /*vocab*/128256, /*layers*/32, /*heads*/32, /*kv_heads*/8,
        /*d_model*/4096, /*ffn*/7, 2>;

    /* Qwen2 0.5B (instruct). RMSNorm eps 1e-6, RoPE theta 1e6, tied embeddings.
       This family carries QKV projection biases: the attention layer allocates its
       bias slots and receives them on GGUF import (enabled automatically from the
       tensor table); standalone use enables them via set_qkv_bias_enabled or the
       attention configuration visitor, before the first forward. */
    using qwen2_0_5b = decoder_transformer_config<
        /*vocab*/151936, /*layers*/24, /*heads*/14, /*kv_heads*/2,
        /*d_model*/896, /*ffn*/38, 7>;

    /* Qwen3 0.6B. RMSNorm eps 1e-6, RoPE theta 1e6. Explicit head_dim of 128
       (larger than d_model / heads) and per-head QK normalization. */
    using qwen3_0_6b = decoder_transformer_config<
        /*vocab*/151936, /*layers*/28, /*heads*/16, /*kv_heads*/8,
        /*d_model*/1024, /*ffn*/3, 1, /*head_dim*/128, /*qk_norm*/true>;

// ----------------------------------------------------------------------------------------

    /* Cygnus, the small language models of the library, trained from scratch with a byte-pair
       tokenizer of 24,576 tokens, by slm_cygnus_foundation_ex then slm_cygnus_instruct_ex, or
       across the computers of Albireo-Training. Both sizes share one composition
       (hybrid_decoder_config):
         - three gated delta networks for one gated attention, from the bottom: the delta networks
           hold what the sequence wrote so far in a state of bounded size, written by the delta
           rule and forgotten through a gate, the attention layers recall any token of the window,
           with the normalization of their queries and keys, a rotary embedding on half of each
           head and a gate on their output;
         - a memory of the n-grams of 2 and 3 tokens above the first layer, a hashed table whose
           rows a token reads without any product;
         - squared ReLU feed-forward sublayers for the dense size, experts chosen token by token
           beside a shared expert for the larger one;
         - pre-norm residual sublayers, a final RMSNorm and a bias-free output projection.
       WINDOW is the length of the windows each size is trained on. Before its first pass, a
       network is configured with configure(net, id of the end of text of the tokenizer). */

    namespace impl
    {
        namespace cygnus
        {
            // Cygnus-S: the delta networks hold 3 key heads and 6 value heads of 64 values each.
            using s_delta = hybrid_transformer::delta_mixer</*d_model*/384, /*key heads*/3, /*key dim*/64,
                /*value heads*/6, /*value dim*/64>;
            using s_attention = hybrid_transformer::attention_mixer</*d_model*/384, /*heads*/6, /*kv heads*/2,
                /*head_dim*/64, /*rotated values*/32>;
            // Cygnus-M: 5 key heads and 10 value heads of 64 values each.
            using m_delta = hybrid_transformer::delta_mixer</*d_model*/640, /*key heads*/5, /*key dim*/64,
                /*value heads*/10, /*value dim*/64>;
            using m_attention = hybrid_transformer::attention_mixer</*d_model*/640, /*heads*/10, /*kv heads*/2,
                /*head_dim*/64, /*rotated values*/32>;

            // The length of the windows a size is trained on, defined outside the class so that a
            // reference to it, such as an argument of std::min, links in C++14.
            template <long window>
            struct trained_window
            {
                static constexpr long WINDOW = window;
            };
            template <long window>
            constexpr long trained_window<window>::WINDOW;
        }
    }

    // Cygnus-S, dense, for processors.
    struct cygnus_s : hybrid_decoder_config<
        /*vocab*/24576, /*layers*/8, /*d_model*/384,
        hybrid_decoder::mixer_cycle<impl::cygnus::s_delta, impl::cygnus::s_delta, impl::cygnus::s_delta,
            impl::cygnus::s_attention>,
        hybrid_decoder::squared_relu_ffn</*d_model*/384, /*hidden*/1536>,
        hybrid_decoder::ngram_memory</*n*/3, /*heads per n*/2, /*head_dim*/64, /*taps*/4, /*above layer*/1,
            /*rows per head*/16384>>,
        impl::cygnus::trained_window<256>
    {
        static const char* name() { return "Cygnus-S"; }
    };

    // Cygnus-M, experts chosen token by token, for graphics cards.
    struct cygnus_m : hybrid_decoder_config<
        /*vocab*/24576, /*layers*/16, /*d_model*/640,
        hybrid_decoder::mixer_cycle<impl::cygnus::m_delta, impl::cygnus::m_delta, impl::cygnus::m_delta,
            impl::cygnus::m_attention>,
        hybrid_decoder::token_experts_ffn</*d_model*/640, /*experts*/8, /*chosen*/2, /*expert hidden*/640,
            /*shared hidden*/1280>,
        hybrid_decoder::ngram_memory</*n*/3, /*heads per n*/2, /*head_dim*/128, /*taps*/4, /*above layer*/1,
            /*rows per head*/32768>>,
        impl::cygnus::trained_window<1024>
    {
        static const char* name() { return "Cygnus-M"; }
    };
}

#endif // DLIB_DECODER_MODELS_H_
