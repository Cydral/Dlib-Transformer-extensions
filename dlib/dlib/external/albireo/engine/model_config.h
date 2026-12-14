// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_ENGINE_MODEL_CONFIG_H_
#define ALBIREO_ENGINE_MODEL_CONFIG_H_

#include <cstdint>
#include <string>
#include <vector>

#include "model_file.h"

namespace albireo
{

    enum class rope_style
    {
        norm,   // consecutive pairs (x[2i], x[2i+1]), the llama convention of GGUF files
        neox    // halves (x[i], x[i + d/2]), the convention of qwen, gemma and phi
    };

    struct model_config
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The geometry and the numeric conventions of a decoder-only model, read
                from the metadata of its GGUF file.  Everything the forward pass depends
                on is resolved here once, so that the runtimes branch on fields rather
                than on architecture names.

            SUPPORTED ARCHITECTURES
                llama, mistral and mistral3 (dense, GQA, SwiGLU, tied or separate
                embeddings, llama 3 frequency factors, YaRN and the long context query
                scaling of Ministral 3), qwen2 (with QKV biases), qwen3 (with QK
                normalization), qwen3moe, mixtral and granitemoe (mixtures of experts),
                granite (with its embedding, residual, attention and logit scales),
                qwen3vl and qwen3vlmoe (the decoders of Qwen3-VL: qwen3 and qwen3moe with
                multimodal rotary positions and DeepStack inputs, see rope_sections and
                n_deepstack), phi3 (Phi-3 and Phi-4-mini: one matrix for the queries, keys
                and values, one for the gate and up projections, rotary positions on the
                leading dimensions of the heads, LongRoPE; the sliding window the files
                declare is not applied, as in llama.cpp), olala (the hybrid decoders of
                OVHai LLM, see layer_types), qwen4exp (Qwen4, see hc_streams).

            EMBEDDING MODELS
                A decoder that declares <arch>.pooling_type computes vectors instead of
                text: its last step returns the normalized hidden state rather than the
                logits.  The causal decoders take the state of their last token, the one
                that has read the whole text (pooling type 3).
        !*/

        std::string arch;               // general.architecture
        std::string name;               // general.name, cleaned
        long n_layers = 0;
        long n_heads = 0;
        long n_kv_heads = 0;
        long d_model = 0;
        long d_ffn = 0;
        long head_dim = 0;              // keys and queries
        long head_dim_v = 0;            // values
        long vocab = 0;
        long ctx_train = 0;             // context length the model was trained with
        double rms_eps = 1e-5;

        // Rotary embedding.
        rope_style rope = rope_style::norm;
        long rope_dims = 0;             // leading dimensions of each head that rotate
        double rope_base = 10000.0;
        double rope_freq_scale = 1.0;   // 1 / linear scaling factor
        std::vector<float> rope_freq_factors;   // llama 3 per-frequency divisors
        bool yarn = false;
        double yarn_orig_ctx = 0;
        double yarn_beta_fast = 32.0;
        double yarn_beta_slow = 1.0;
        double yarn_ext_factor = 1.0;
        double yarn_attn_factor = 1.0;  // magnitude correction applied to cos and sin

        /*
            LongRoPE (phi3): per-frequency divisors for a context within rope_orig_ctx
            positions and for a longer one.  rope_freq_factors receives the set that
            select_rope_factors() chooses for the context of a sequence.
        */
        std::vector<float> rope_factors_short, rope_factors_long;
        long rope_orig_ctx = 0;
        double rope_attn_factor = 1.0;  // <arch>.rope.scaling.attn_factor, applied to cos and sin

        // Fused projections (phi3): attn_qkv holds the rows of the queries, then those of the
        // keys and of the values; ffn_up holds the rows of the gate, then those of the up
        // projection.
        bool fused_qkv = false;
        bool fused_gate_up = false;

        // Long context query scaling: q *= 1 + attn_temp_scale * log(1 + floor(pos / attn_temp_length)).
        double attn_temp_scale = 0.0;
        double attn_temp_length = 8192.0;

        // Optional parts.
        bool qkv_bias = false;
        bool qk_norm = false;
        bool tied_embeddings = false;

        // Global scale factors (granite); neutral values otherwise.
        double embedding_scale = 1.0;
        double residual_scale = 1.0;
        double attention_scale = 0.0;   // 0: 1/sqrt(head_dim)
        double logit_scale = 1.0;       // logits are divided by it

        // Mixture of experts.
        long n_experts = 0;
        long n_experts_used = 0;
        long d_ffn_expert = 0;
        bool expert_weights_norm = true;   // renormalize the selected routing weights

        // Tokenizer and chat format, as declared.
        std::string chat_template;
        std::string tokenizer_pre;

        // Pooling of an embedding model: 0 none (a language model), 1 mean, 2 first token,
        // 3 last token, 4 rank.
        int pooling = 0;

        /*
            Multimodal rotary positions (qwen3vl): a token has three position components,
            time, row and column, and rotary pair j of a head takes its angle from the row
            when j % 3 == 1 and j < 3 * rope_sections[1], from the column when j % 3 == 2
            and j < 3 * rope_sections[2], and from the time otherwise.  A text token has the
            same value in its three components, which gives the rotation of a model with
            one position per token.  Empty for the other models.
        */
        std::vector<int> rope_sections;

        // DeepStack (qwen3vl): an image token carries d_model * (1 + n_deepstack) input
        // floats; the first d_model replace its embedding, and slice k is added to its
        // hidden state after layer k.
        long n_deepstack = 0;

        /*
            Hybrid decoders (olala).  layer_types names the mixer of each layer, 'M' for a
            Mamba-3 layer with several inputs and outputs and 'V' for a differential attention
            whose keys and values are tensor products; it is empty for the decoders whose
            layers are all attentions with rotary positions.  A hybrid decoder has no position
            encoding and no normalization of its residual stream, which each block turns on
            its sphere (geodesic update); its feed-forward blocks are mixtures of experts in a
            latent space of d_latent values beside a shared expert of d_ffn_shared hidden
            values, routed by sigmoids, the weights of the experts a token takes being
            multiplied by expert_weights_scale.

            A Mamba-3 layer holds ssm_heads heads of ssm_head_dim channels, each channel a
            state of ssm_state values that ssm_rank inputs write and as many outputs read,
            ssm_angles pairs of each input and output being rotated.  An attention gives each
            of its n_kv_heads key and value heads to n_heads / n_kv_heads query heads, the
            last of which is subtracted from the others (the noise head of the group); keys
            and values are sums of tpa_rank tensor products, a query sees attention_window
            positions at most (0 for all), the scores go through attn_softcap * tanh(score /
            attn_softcap) when attn_softcap is positive, and gate_bias is added to the gate of
            the output.
        */
        std::string layer_types;
        long ssm_heads = 0;
        long ssm_head_dim = 0;
        long ssm_state = 0;
        long ssm_rank = 0;
        long ssm_angles = 0;
        long tpa_rank = 0;
        long attention_window = 0;
        double attn_softcap = 0.0;
        double gate_bias = 0.0;
        long d_latent = 0;
        long d_ffn_shared = 0;
        double expert_weights_scale = 1.0;

        /*
            Qwen4 (qwen4exp).  The residual stream of a token holds hc_streams copies of its
            d_model values (hyper-connections): each block reads them normalized, through a mix
            whose weights come from a projection of hc_rank values, and adds its output to each
            copy with a weight of its own; the last mix gives the hidden state the logits read.
            layer_types names 'G' a layer whose mixer is a gated delta net and 'A' a layer
            whose mixer is an attention with partial rotary positions (rope_dims of the
            head_dim values of a head, one position per token of text) and an output gated by
            sigmoids.  The feed-forward blocks are mixtures of experts beside a shared expert
            of d_ffn_shared hidden values, weighted by a sigmoid.

            A gated delta net reads the keys and queries of gdn_key_heads heads and the values
            of gdn_value_heads heads, gdn_head_dim values each, after a causal convolution of
            gdn_conv taps; each value head keeps a state of gdn_head_dim x gdn_head_dim values.

            An attention layer reads every position before its query up to index_budget +
            index_group - 1 positions; beyond, its indexer (index_heads heads of index_dim
            values) scores the groups of index_group positions the keys of the sequence form,
            and the query reads the index_budget positions of the best groups and those of the
            group not complete yet.

            The layer ple_layer adds the per-layer embedding of the n-grams of the tokens (-1
            for none): the tokens before each one up to ple_ngram tokens, hashed with
            ple_multipliers into ple_heads_per_ngram heads per size of n-gram, each of
            ple_head_sizes[h] rows from row ple_head_offsets[h] of a table of ple_dim values;
            an end of text (ple_eos) ends the n-grams, and the convolution that follows reads
            ple_conv positions ple_ngram apart.
        */
        long hc_streams = 0;
        long hc_rank = 0;
        long gdn_key_heads = 0;
        long gdn_value_heads = 0;
        long gdn_head_dim = 0;
        long gdn_conv = 0;
        long index_heads = 0;
        long index_dim = 0;
        long index_budget = 0;
        long index_group = 0;
        long ple_layer = -1;
        long ple_ngram = 0;
        long ple_heads_per_ngram = 0;
        long ple_dim = 0;
        long ple_conv = 0;
        long ple_eos = -1;
        long ple_image_token = -1;
        std::vector<uint64_t> ple_multipliers;
        std::vector<uint64_t> ple_head_offsets;
        std::vector<uint64_t> ple_head_sizes;

        bool hybrid() const { return !layer_types.empty(); }
        bool qwen4() const { return hc_streams > 0; }
        // The layers that keep keys and values.
        long attention_layers() const
        {
            if (!hybrid()) return n_layers;
            long n = 0;
            for (char t : layer_types) n += t == 'V' || t == 'A' ? 1 : 0;
            return n;
        }
        // The width of the residual stream of a token.
        long stream_width() const { return qwen4() ? hc_streams * d_model : d_model; }
        long gdn_key_dim() const { return gdn_key_heads * gdn_head_dim; }
        long gdn_value_dim() const { return gdn_value_heads * gdn_head_dim; }
        long ple_heads() const { return (ple_ngram - 1) * ple_heads_per_ngram; }
        long ssm_inner() const { return ssm_heads * ssm_head_dim; }
        // The heads of a differential attention that are not the noise head of their group.
        long signal_heads() const { return n_heads - n_kv_heads; }
        bool is_moe() const { return n_experts > 0; }
        bool multimodal_rope() const { return !rope_sections.empty(); }
        long input_width() const { return d_model * (1 + n_deepstack); }
        bool is_embedding() const { return pooling != 0; }
        long kv_dim() const { return n_kv_heads * head_dim; }
        long q_dim() const { return n_heads * head_dim; }
    };

    // Reads the configuration of a model, or throws with the reason it cannot be served.
    model_config read_model_config(const model_file& f);

    /*!
        ensures
            - When c holds LongRoPE divisors, makes c.rope_freq_factors the long ones if a
              sequence may hold more than c.rope_orig_ctx positions, and the short ones
              otherwise, as llama.cpp chooses them from the context of a sequence.
              read_model_config() chooses them for the context the model was trained with.
    !*/
    void select_rope_factors(model_config& c, long context);

    /*!
        ensures
            - Writes the cosines and sines of the rotary pairs of the count positions from
              first on, c.rope_dims / 2 values per position, position after position: the
              angles of the base frequencies, adjusted by the linear scaling, the
              per-frequency divisors and YaRN, and their magnitude correction.
    !*/
    void rope_rows(const model_config& c, long first, long count, float* cos_out, float* sin_out);

    // One line describing a configuration, for the logs.
    std::string describe(const model_config& c);

}

#endif // ALBIREO_ENGINE_MODEL_CONFIG_H_
