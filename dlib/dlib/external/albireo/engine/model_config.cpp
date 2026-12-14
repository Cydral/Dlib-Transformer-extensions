// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#include "model_config.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>

#include <dlib/data_io/gguf_model_spec.h>

namespace albireo
{

    namespace
    {
        /*
            An integer of the metadata within [lo, hi], checked before any narrowing to long,
            which has 32 bits on Windows.  The bounds leave a wide margin over the published
            models; a value beyond them comes from a damaged file, whose sizes would overflow
            the products that size the memory of the runtime.
        */
        long bounded_int(const dlib::gguf_reader& g, const std::string& key, int64_t def, int64_t lo, int64_t hi)
        {
            const int64_t v = g.get_int(key, def);
            if (v < lo || v > hi)
                throw std::runtime_error("the model metadata holds an invalid " + key + " (" + std::to_string(v)
                    + ", expected " + std::to_string(lo) + " to " + std::to_string(hi) + ")");
            return static_cast<long>(v);
        }

        // A real number of the metadata, which must be finite.
        double finite_double(const dlib::gguf_reader& g, const std::string& key, double def)
        {
            const double v = g.get_double(key, def);
            if (!std::isfinite(v)) throw std::runtime_error("the model metadata holds an invalid " + key);
            return v;
        }

        const int64_t max_layers = 1024;
        const int64_t max_heads = 1024;
        const int64_t max_width = 1 << 17;
        const int64_t max_ffn = 1 << 20;
        const int64_t max_head_dim = 4096;
        const int64_t max_context = int64_t(1) << 26;
        const int64_t max_vocab = int64_t(1) << 24;
        const int64_t max_experts = 4096;
        const int64_t max_state = 4096;
        const int64_t max_rank = 64;
        // The channels of a Mamba-3 layer, and the floats a sequence keeps for one layer and for all of them.
        const int64_t max_ssm_inner = 1 << 16;
        const int64_t max_layer_state = int64_t(1) << 26;
        const int64_t max_sequence_state = int64_t(1) << 28;

        /*
            The fields of a hybrid decoder (model_config::layer_types), after the dimensions every
            architecture declares.  The engine computes the layout of Olala 1.0: geodesic updates,
            no final normalization, a gated attention output, experts routed by sigmoids in a
            latent space beside one shared expert.
        */
        void read_hybrid_config(const model_file& f, model_config& c)
        {
            const dlib::gguf_reader& g = f.reader();
            const std::string a = c.arch;
            auto flag = [&](const char* key, bool def) {
                const std::string k = a + "." + key;
                return g.has(k) ? g.get_int(k, def ? 1 : 0) != 0 : def;
            };
            auto refuse = [&](const std::string& what) {
                throw std::runtime_error("this " + a + " model " + what + ", which this engine does not compute");
            };
            c.layer_types = g.get_str(a + ".layer_types", "");
            if (static_cast<long>(c.layer_types.size()) != c.n_layers)
                throw std::runtime_error("the model metadata names the types of other layers than its own");
            for (char t : c.layer_types)
                if (t != 'M' && t != 'V') refuse(std::string("holds layers of type '") + t + "'");
            if (c.layer_types.find('V') == std::string::npos) refuse("holds no attention layer");
            if (!flag("geodesic_update", false)) refuse("updates its residual stream without geodesics");
            if (flag("final_norm", false)) refuse("normalizes its last hidden state");
            if (!flag("gate_attn", false)) refuse("leaves the output of its attention without a gate");
            if (g.has(a + ".rope.dimension_count")) refuse("declares rotary positions");

            c.ssm_head_dim = bounded_int(g, a + ".mamba_headdim", 0, 1, max_head_dim);
            c.ssm_state = bounded_int(g, a + ".ssm.state_size", 0, 2, max_state);
            c.ssm_rank = bounded_int(g, a + ".mamba_mimo_dim", 0, 1, max_rank);
            c.ssm_angles = bounded_int(g, a + ".num_rope_angles", 0, 0, max_state);
            const long inner = bounded_int(g, a + ".ssm.inner_size", 0, 1, max_ssm_inner);
            if (inner % c.ssm_head_dim != 0 || c.ssm_state % 2 != 0 || c.ssm_angles > c.ssm_state / 2)
                throw std::runtime_error("the model metadata holds an invalid geometry of its Mamba-3 layers");
            c.ssm_heads = inner / c.ssm_head_dim;
            /*
                What a sequence keeps for a layer (cpu_runtime::recurrent_state), counted on 64 bits:
                the runtime indexes these floats with a long, and keeps them for every sequence.
            */
            const int64_t layer_state = static_cast<int64_t>(c.ssm_heads) * c.ssm_angles
                + static_cast<int64_t>(inner) * c.ssm_state
                + static_cast<int64_t>(c.ssm_heads) * c.ssm_rank * c.ssm_state + inner;
            // An attention keeps the last key and the last value of its heads before their shift.
            const int64_t shift_state = 2 * static_cast<int64_t>(c.n_kv_heads) * c.head_dim;
            if (layer_state > max_layer_state || shift_state > max_layer_state
                || std::max(layer_state, shift_state) * c.n_layers > max_sequence_state)
                throw std::runtime_error("the model metadata gives its layers states beyond what this engine keeps "
                    "for a sequence");
            if (bounded_int(g, a + ".ssm.group_count", 1, 1, max_heads) != 1) refuse("groups the heads of its states");

            c.tpa_rank = bounded_int(g, a + ".tpa_rank", 0, 1, max_rank);
            const long noise = bounded_int(g, a + ".num_noise_heads", 0, 1, max_heads);
            const long signal = bounded_int(g, a + ".num_signal_heads", 0, 1, max_heads);
            if (noise != c.n_kv_heads || signal + noise != c.n_heads || c.n_heads / c.n_kv_heads < 2)
                throw std::runtime_error("the model metadata holds an invalid geometry of its attention heads");
            c.attention_window = bounded_int(g, a + ".attention.sliding_window", 0, 0, max_context);
            c.attn_softcap = finite_double(g, a + ".attn_logit_softcapping", 0.0);
            if (c.attn_softcap < 0.0) throw std::runtime_error("the model metadata holds a negative cap of the scores");
            c.gate_bias = finite_double(g, a + ".gate_bias", 0.0);
            // The scores of a head are divided by its width.
            c.attention_scale = 1.0 / static_cast<double>(c.head_dim);
            // A query sees its window: the engine reads no sequence beyond it.
            if (c.attention_window > 0)
                c.ctx_train = c.ctx_train > 0 ? std::min(c.ctx_train, c.attention_window) : c.attention_window;

            c.n_experts = bounded_int(g, a + ".expert_count", 0, 1, max_experts);
            c.n_experts_used = bounded_int(g, a + ".expert_used_count", 0, 1, c.n_experts);
            c.d_ffn_expert = bounded_int(g, a + ".expert_feed_forward_length", 0, 1, max_ffn);
            c.d_ffn_shared = bounded_int(g, a + ".expert_shared_feed_forward_length", 0, 1, max_ffn);
            c.d_latent = bounded_int(g, a + ".moe_latent_size", 0, 1, max_width);
            c.expert_weights_scale = finite_double(g, a + ".expert_weights_scale", 1.0);
            // The weights of the experts a token takes sum to one before the scale.
            c.expert_weights_norm = c.n_experts_used > 1;
            if (bounded_int(g, a + ".expert_gating_func", 0, 0, 16) != 2) refuse("routes its experts without sigmoids");
            if (bounded_int(g, a + ".expert_shared_count", 0, 0, max_experts) != 1)
                refuse("holds another number of shared experts than one");
            c.qk_norm = true;
            c.tied_embeddings = false;
        }

        /*
            The fields of Qwen4 (model_config::hc_streams), after the dimensions every
            architecture declares.  The engine computes the layout of Qwen4-35B-A3B: hyper-
            connections, gated delta nets, attentions with an indexer, per-layer embeddings of
            the n-grams, experts routed by a softmax beside a shared expert.
        */
        void read_qwen4_config(const model_file& f, model_config& c)
        {
            const dlib::gguf_reader& g = f.reader();
            const std::string a = c.arch;
            auto refuse = [&](const std::string& what) {
                throw std::runtime_error("this " + a + " model " + what + ", which this engine does not compute");
            };
            // An array of integers of the metadata, of count values when count is positive.
            auto integers = [&](const std::string& key, size_t count) -> const std::vector<int64_t>& {
                const std::string k = a + "." + key;
                if (!g.has(k) || !g.at(k).is_array() || (count > 0 && g.at(k).arr_int.size() != count))
                    throw std::runtime_error("the model metadata lacks or holds an invalid " + k);
                return g.at(k).arr_int;
            };

            c.hc_streams = bounded_int(g, a + ".hyper_connection.count", 0, 1, 64);
            c.hc_rank = bounded_int(g, a + ".hyper_connection.low_rank", 0, 1, max_width);
            if (c.hc_streams * c.d_model > max_width)
                throw std::runtime_error("the model metadata gives its residual stream more values than this engine "
                    "keeps for a token");

            // The mixers of the layers.
            const size_t layers = static_cast<size_t>(c.n_layers);
            const std::vector<int64_t>& recurrent = integers("attention.recurrent_layers", layers);
            const std::vector<int64_t>& ratios = integers("attention.compress_ratios", layers);
            c.layer_types.clear();
            for (long i = 0; i < c.n_layers; ++i)
            {
                const bool gdn = recurrent[static_cast<size_t>(i)] != 0;
                c.layer_types += gdn ? 'G' : 'A';
                const int64_t r = ratios[static_cast<size_t>(i)];
                if (gdn ? r != 0 : r < 1 || r > 1024 || (c.index_group != 0 && r != c.index_group))
                    refuse("compresses the keys of its indexers in groups of several sizes");
                if (!gdn) c.index_group = static_cast<long>(r);
            }
            if (c.layer_types.find('A') == std::string::npos) refuse("holds no attention layer");

            // The gated delta nets.
            c.gdn_conv = bounded_int(g, a + ".ssm.conv_kernel", 0, 2, 64);
            c.gdn_head_dim = bounded_int(g, a + ".ssm.state_size", 0, 1, max_head_dim);
            c.gdn_key_heads = bounded_int(g, a + ".ssm.group_count", 0, 1, max_heads);
            c.gdn_value_heads = bounded_int(g, a + ".ssm.time_step_rank", 0, 1, max_heads);
            const long inner = bounded_int(g, a + ".ssm.inner_size", 0, 1, max_ssm_inner);
            if (c.gdn_value_heads % c.gdn_key_heads != 0)
                throw std::runtime_error("the model metadata gives its gated delta nets value heads that its key heads "
                    "do not divide");
            if (inner != c.gdn_value_heads * c.gdn_head_dim) refuse("gives its keys and values heads of two widths");
            /*
                What a sequence keeps for a layer (cpu_runtime::recurrent_state), counted on 64 bits:
                the inputs of its convolution and the states of its value heads.
            */
            const int64_t channels = 2 * static_cast<int64_t>(c.gdn_key_dim()) + c.gdn_value_dim();
            const int64_t layer_state = (c.gdn_conv - 1) * channels
                + static_cast<int64_t>(c.gdn_value_heads) * c.gdn_head_dim * c.gdn_head_dim;
            if (layer_state > max_layer_state || layer_state * c.n_layers > max_sequence_state)
                throw std::runtime_error("the model metadata gives its layers states beyond what this engine keeps "
                    "for a sequence");

            // The attentions and their indexers.
            c.index_heads = bounded_int(g, a + ".attention.indexer.head_count", 0, 1, max_heads);
            c.index_dim = bounded_int(g, a + ".attention.indexer.key_length", 0, 2, max_head_dim);
            c.index_budget = bounded_int(g, a + ".attention.indexer.top_k", 0, 1, max_context);
            if (c.index_budget % c.index_group != 0)
                throw std::runtime_error("the model metadata gives its indexers a budget its groups do not divide");
            c.qk_norm = true;
            c.rope = rope_style::neox;
            c.rope_dims = bounded_int(g, a + ".rope.dimension_count", c.head_dim, 2, c.head_dim);
            if (c.rope_dims % 2 != 0 || c.rope_dims > c.index_dim)
                throw std::runtime_error("unsupported rotary dimension count");
            c.rope_base = finite_double(g, a + ".rope.freq_base", 10000.0);
            if (c.rope_base <= 0) throw std::runtime_error("the model metadata holds an invalid rotary base");
            if (g.has(a + ".rope.scaling.type") || g.has(a + ".rope.scaling.factor"))
                refuse("scales its rotary positions");
            /*
                The sections of the multimodal rotary positions, checked: a token of text has the same
                value in its three components, which gives the rotation of one position per token, and
                the engine reads no image with this architecture, so that the runtime rotates by the
                slots of the tokens (model_config::rope_sections stays empty).
            */
            const std::string sections = a + ".rope.dimension_sections";
            if (g.has(sections))
            {
                const std::vector<int64_t>& s = g.at(sections).arr_int;
                if (!g.at(sections).is_array() || s.size() < 3 || s.size() > 4)
                    throw std::runtime_error("the model metadata holds an invalid " + sections);
                int64_t sum = 0;
                for (size_t k = 0; k < 3; ++k)
                {
                    if (s[k] < 0 || s[k] > c.rope_dims / 2)
                        throw std::runtime_error("the model metadata holds an invalid " + sections);
                    sum += s[k];
                }
                if (sum != c.rope_dims / 2 || (s.size() == 4 && s[3] != 0))
                    throw std::runtime_error("the sections of the multimodal rotary positions do not cover the rotary "
                        "pairs of a head");
            }

            // The per-layer embeddings of the n-grams.
            const std::string ple = a + ".ple.layers";
            if (g.has(ple) && g.at(ple).is_array() && !g.at(ple).arr_int.empty())
            {
                const std::vector<int64_t>& l = g.at(ple).arr_int;
                if (l.size() != 1) refuse("adds per-layer embeddings to several layers");
                if (l[0] < 0 || l[0] >= c.n_layers)
                    throw std::runtime_error("the model metadata holds an invalid " + ple);
                c.ple_layer = static_cast<long>(l[0]);
                c.ple_ngram = bounded_int(g, a + ".ple.ngram_size", 0, 2, 8);
                c.ple_heads_per_ngram = bounded_int(g, a + ".ple.heads_per_ngram", 0, 1, max_heads);
                c.ple_conv = bounded_int(g, a + ".ple.conv_kernel", 0, 1, 64);
                c.ple_dim = bounded_int(g, a + ".embedding_length_per_layer_input", 0, 1, max_head_dim);
                c.ple_eos = bounded_int(g, a + ".ple.eos_token_id", 0, 0, c.vocab - 1);
                c.ple_image_token = bounded_int(g, a + ".ple.image_token_id", -1, -1, c.vocab - 1);
                const size_t heads = static_cast<size_t>(c.ple_heads());
                for (int64_t v : integers("ple.layer_multipliers", static_cast<size_t>(c.ple_ngram)))
                    c.ple_multipliers.push_back(static_cast<uint64_t>(v));
                for (int64_t v : integers("ple.head_offsets", heads))
                    c.ple_head_offsets.push_back(static_cast<uint64_t>(v));
                for (int64_t v : integers("ple.head_vocab_sizes", heads))
                    c.ple_head_sizes.push_back(static_cast<uint64_t>(v));
                /*
                    A multiplier times a token stays below 2^63, as the reference draws them: the
                    hash of an n-gram then never wraps.
                */
                for (uint64_t m : c.ple_multipliers)
                    if (m == 0 || m > (uint64_t(1) << 63) / static_cast<uint64_t>(c.vocab))
                        throw std::runtime_error("the model metadata holds an invalid ple.layer_multipliers");
                for (size_t h = 0; h < heads; ++h)
                    if (c.ple_head_sizes[h] == 0 || c.ple_head_offsets[h] > (uint64_t(1) << 40)
                        || c.ple_head_sizes[h] > (uint64_t(1) << 40))
                        throw std::runtime_error("the model metadata holds invalid sizes of its n-gram heads");
                const int64_t ple_state = static_cast<int64_t>(c.ple_conv - 1) * c.ple_ngram * c.hc_streams * c.d_model;
                if (ple_state > max_layer_state) throw std::runtime_error("the model metadata gives its per-layer "
                    "embeddings states beyond what this engine keeps for a sequence");
            }

            // The experts.
            c.n_experts = bounded_int(g, a + ".expert_count", 0, 1, max_experts);
            c.n_experts_used = bounded_int(g, a + ".expert_used_count", 0, 1, c.n_experts);
            c.d_ffn_expert = bounded_int(g, a + ".expert_feed_forward_length", 0, 1, max_ffn);
            c.d_ffn_shared = bounded_int(g, a + ".expert_shared_feed_forward_length", 0, 1, max_ffn);
            c.expert_weights_norm = g.get_int(a + ".expert_weights_norm", 1) != 0;
            if (bounded_int(g, a + ".expert_gating_func", 1, 0, 16) != 1)
                refuse("routes its experts without a softmax");
            c.tied_embeddings = !f.has("output.weight");
        }
    }

    model_config read_model_config(const model_file& f)
    {
        const dlib::gguf_reader& g = f.reader();
        model_config c;
        c.arch = g.get_str("general.architecture", "");
        c.name = dlib::clean_model_name(g.get_str("general.name", c.arch));
        const std::string a = c.arch;

        const bool llama_like = a == "llama" || a == "mistral" || a == "mistral3" || a == "granite";
        const bool qwen_like = a == "qwen2" || a == "qwen3" || a == "qwen3vl";
        const bool moe_arch = a == "mixtral" || a == "granitemoe" || a == "qwen3moe" || a == "qwen3vlmoe";
        const bool phi = a == "phi3";
        const bool hybrid = a == "olala";
        const bool qwen4 = a == "qwen4exp";
        if (!llama_like && !qwen_like && !moe_arch && !phi && !hybrid && !qwen4)
            throw std::runtime_error("the architecture '" + a + "' is not supported by this engine");

        if (!g.has(a + ".block_count") || !g.has(a + ".attention.head_count") || !g.has(a + ".embedding_length"))
            throw std::runtime_error("the model metadata is incomplete (missing dimensions)");
        c.n_layers = bounded_int(g, a + ".block_count", 0, 1, max_layers);
        // Every layer holds tensors of its own.
        if (static_cast<size_t>(c.n_layers) > f.tensors().size())
            throw std::runtime_error("the model declares more layers than it holds tensors");
        c.n_heads = bounded_int(g, a + ".attention.head_count", 0, 1, max_heads);
        c.n_kv_heads = bounded_int(g, a + ".attention.head_count_kv", c.n_heads, 1, c.n_heads);
        c.d_model = bounded_int(g, a + ".embedding_length", 0, 1, max_width);
        c.d_ffn = bounded_int(g, a + ".feed_forward_length", 0, 0, max_ffn);
        const long split = c.d_model / c.n_heads;
        c.head_dim = bounded_int(g, a + ".attention.key_length", split, 0, max_head_dim);
        c.head_dim_v = bounded_int(g, a + ".attention.value_length", c.head_dim, 0, max_head_dim);
        c.ctx_train = bounded_int(g, a + ".context_length", 4096, 0, max_context);
        c.rms_eps = finite_double(g, a + ".attention.layer_norm_rms_epsilon", 1e-5);
        if (g.has("tokenizer.ggml.tokens"))
        {
            const size_t n = g.at("tokenizer.ggml.tokens").arr_str.size();
            if (n > static_cast<size_t>(max_vocab))
                throw std::runtime_error("the vocabulary of the model is too large");
            c.vocab = static_cast<long>(n);
        }
        else
        {
            c.vocab = bounded_int(g, a + ".vocab_size", 0, 0, max_vocab);
        }

        if (c.vocab <= 0) throw std::runtime_error("the model metadata is incomplete (missing dimensions)");
        if (c.n_heads % c.n_kv_heads != 0)
            throw std::runtime_error("the number of heads is not a multiple of the number of key/value heads");
        if (c.head_dim <= 0 || c.head_dim % 2 != 0 || c.head_dim_v != c.head_dim)
            throw std::runtime_error("unsupported head geometry");
        if (c.rms_eps < 0) throw std::runtime_error("the model metadata holds a negative normalization epsilon");
        if (hybrid || qwen4)
        {
            if (hybrid) read_hybrid_config(f, c);
            else read_qwen4_config(f, c);
            c.chat_template = g.get_str("tokenizer.chat_template", "");
            c.tokenizer_pre = g.get_str("tokenizer.ggml.pre", "");
            return c;
        }

        // Rotary embedding.
        c.rope = qwen_like || a == "qwen3moe" || a == "qwen3vlmoe" || phi ? rope_style::neox : rope_style::norm;
        c.rope_dims = bounded_int(g, a + ".rope.dimension_count", c.head_dim, 0, max_head_dim);
        if (c.rope_dims <= 0 || c.rope_dims > c.head_dim || c.rope_dims % 2 != 0)
            throw std::runtime_error("unsupported rotary dimension count");
        c.rope_base = finite_double(g, a + ".rope.freq_base", 10000.0);
        if (c.rope_base <= 0) throw std::runtime_error("the model metadata holds an invalid rotary base");
        const std::string scaling = g.get_str(a + ".rope.scaling.type", "");
        double factor = finite_double(g, a + ".rope.scaling.factor", 0.0);
        if (scaling.empty() && g.has(a + ".rope.scale_linear"))
            factor = finite_double(g, a + ".rope.scale_linear", 0.0);
        if ((scaling == "linear" || (scaling.empty() && factor > 0.0)) && factor > 0.0)
            c.rope_freq_scale = 1.0 / factor;
        if (scaling == "yarn" && factor > 0.0)
        {
            c.yarn = true;
            c.rope_freq_scale = 1.0 / factor;
            c.yarn_orig_ctx = static_cast<double>(bounded_int(g, a + ".rope.scaling.original_context_length",
                c.ctx_train, 0, max_context));
            c.yarn_beta_fast = finite_double(g, a + ".rope.scaling.yarn_beta_fast", 32.0);
            c.yarn_beta_slow = finite_double(g, a + ".rope.scaling.yarn_beta_slow", 1.0);
            c.yarn_ext_factor = 1.0;
            const double base_mscale = 1.0 + 0.1 * std::log(factor);
            if (g.has(a + ".rope.scaling.yarn_log_multiplier"))
            {
                // The magnitude correction of the reference implementation when both
                // mscale and mscale_all_dim are declared: their ratio.
                const double mul = finite_double(g, a + ".rope.scaling.yarn_log_multiplier", 1.0);
                c.yarn_attn_factor = base_mscale / (1.0 + 0.1 * mul * std::log(factor));
            }
            else
            {
                c.yarn_attn_factor = base_mscale;
            }
        }
        f.optional_floats("rope_freqs.weight", static_cast<size_t>(c.rope_dims / 2), c.rope_freq_factors);

        /*
            LongRoPE: the divisors of the original context and those of a longer one, which
            rope_freqs.weight overrides when a file holds both, as in llama.cpp; and the
            magnitude of cos and sin, which llama.cpp applies to every architecture.
        */
        const size_t pairs = static_cast<size_t>(c.rope_dims / 2);
        const bool short_factors = f.optional_floats("rope_factors_short.weight", pairs, c.rope_factors_short);
        const bool long_factors = f.optional_floats("rope_factors_long.weight", pairs, c.rope_factors_long);
        if (short_factors != long_factors)
            throw std::runtime_error("the model holds one of rope_factors_short and rope_factors_long without the "
                "other");
        if (!c.rope_freq_factors.empty())
        {
            c.rope_factors_short.clear();
            c.rope_factors_long.clear();
        }
        for (const std::vector<float>* set : { &c.rope_factors_short, &c.rope_factors_long })
            for (float v : *set)
                if (!(v > 0.0f) || !std::isfinite(v))
                    throw std::runtime_error("the model holds an invalid LongRoPE divisor");
        if (!c.rope_factors_long.empty())
        {
            c.rope_orig_ctx = bounded_int(g, a + ".rope.scaling.original_context_length", c.ctx_train, 1, max_context);
            select_rope_factors(c, c.ctx_train);
        }
        c.rope_attn_factor = finite_double(g, a + ".rope.scaling.attn_factor", 1.0);
        if (!(c.rope_attn_factor > 0.0))
            throw std::runtime_error("the model metadata holds an invalid rotary attention factor");

        if (a == "qwen3vl" || a == "qwen3vlmoe")
        {
            // Time, row and column sections of the rotary pairs, a fourth one unused, which
            // cover the pairs of a head as the interleaved layout of the reference expects.
            const std::string key = a + ".rope.dimension_sections";
            if (!g.has(key) || !g.at(key).is_array() || g.at(key).arr_int.size() < 3 || g.at(key).arr_int.size() > 4)
                throw std::runtime_error("the model metadata lacks the sections of its multimodal rotary positions");
            const std::vector<int64_t>& s = g.at(key).arr_int;
            int64_t sum = 0;
            for (size_t k = 0; k < 3; ++k)
            {
                if (s[k] < 0 || s[k] > c.rope_dims / 2)
                    throw std::runtime_error("the model metadata holds an invalid " + key);
                sum += s[k];
                c.rope_sections.push_back(static_cast<int>(s[k]));
            }
            if (sum != c.rope_dims / 2 || (s.size() == 4 && s[3] != 0))
                throw std::runtime_error("the sections of the multimodal rotary positions do not cover the rotary "
                    "pairs of a head");
            c.n_deepstack = bounded_int(g, a + ".n_deepstack_layers", 0, 0, c.n_layers);
        }

        c.attn_temp_scale = finite_double(g, a + ".attention.temperature_scale", 0.0);
        if (c.attn_temp_scale != 0.0)
        {
            c.attn_temp_length = static_cast<double>(bounded_int(g, a + ".attention.temperature_length",
                c.yarn ? static_cast<int64_t>(c.yarn_orig_ctx) : 8192, 0, max_context));
            if (c.attn_temp_length <= 0) c.attn_temp_length = 8192;
        }

        c.qkv_bias = f.has("blk.0.attn_q.bias");
        c.qk_norm = f.has("blk.0.attn_q_norm.weight");
        c.tied_embeddings = !f.has("output.weight");
        c.fused_qkv = f.has("blk.0.attn_qkv.weight");
        c.fused_gate_up = phi;

        if (a == "granite" || a == "granitemoe")
        {
            c.embedding_scale = finite_double(g, a + ".embedding_scale", 1.0);
            c.residual_scale = finite_double(g, a + ".residual_scale", 1.0);
            c.attention_scale = finite_double(g, a + ".attention.scale", 0.0);
            c.logit_scale = finite_double(g, a + ".logit_scale", 1.0);
            if (c.logit_scale == 0.0) c.logit_scale = 1.0;
        }

        c.n_experts = bounded_int(g, a + ".expert_count", 0, 0, max_experts);
        c.n_experts_used = bounded_int(g, a + ".expert_used_count", 0, 0, max_experts);
        c.d_ffn_expert = bounded_int(g, a + ".expert_feed_forward_length", c.d_ffn, 0, max_ffn);
        if (c.n_experts > 0)
        {
            if (c.n_experts_used <= 0 || c.n_experts_used > c.n_experts)
                throw std::runtime_error("invalid number of experts used per token");
            if (f.has("blk.0.ffn_gate_shexp.weight") || f.has("blk.0.ffn_up_shexp.weight"))
                throw std::runtime_error("shared experts are not supported by this engine");
            if (!f.has("blk.0.ffn_gate_exps.weight"))
                throw std::runtime_error("this mixture of experts stores its experts in a legacy layout; "
                    "convert it again with a recent tool");
        }
        else if (moe_arch && a != "granitemoe")
        {
            throw std::runtime_error("the model declares a mixture of experts without experts");
        }

        c.chat_template = g.get_str("tokenizer.chat_template", "");
        c.tokenizer_pre = g.get_str("tokenizer.ggml.pre", "");
        const int64_t pooling = g.get_int(a + ".pooling_type", 0);
        if (pooling < 0 || pooling > 4) throw std::runtime_error("unknown pooling type");
        c.pooling = static_cast<int>(pooling);
        return c;
    }

    namespace
    {
        float yarn_corr_dim(long n_dims, double n_ctx_orig, double n_rot, double base)
        {
            return static_cast<float>(n_dims * std::log(n_ctx_orig / (n_rot * 2.0 * 3.14159265358979323846))
                / (2.0 * std::log(base)));
        }

        float yarn_ramp(float low, float high, long i0)
        {
            const float y = (static_cast<float>(i0 / 2) - low) / std::max(0.001f, high - low);
            return 1.0f - std::min(1.0f, std::max(0.0f, y));
        }
    }

    void rope_rows(const model_config& c, long first, long count, float* cos_out, float* sin_out)
    {
        const long half = c.rope_dims / 2;
        const long n_dims = c.rope_dims;
        const double theta_scale = std::pow(c.rope_base, -2.0 / static_cast<double>(n_dims));
        float low = 0, high = 0;
        if (c.yarn)
        {
            const float fast = yarn_corr_dim(n_dims, c.yarn_orig_ctx, c.yarn_beta_fast, c.rope_base);
            const float slow = yarn_corr_dim(n_dims, c.yarn_orig_ctx, c.yarn_beta_slow, c.rope_base);
            low = std::max(0.0f, std::floor(fast));
            high = std::min(static_cast<float>(n_dims - 1), std::ceil(slow));
        }
        const float freq_scale = static_cast<float>(c.rope_freq_scale);
        const float attn_factor = static_cast<float>(c.rope_attn_factor);
        for (long r = 0; r < count; ++r)
        {
            const long pos = first + r;
            double theta_pow = 1.0;
            for (long i = 0; i < half; ++i)
            {
                float theta_extrap = static_cast<float>(static_cast<double>(pos) * theta_pow);
                if (!c.rope_freq_factors.empty()) theta_extrap /= c.rope_freq_factors[static_cast<size_t>(i)];
                const float theta_interp = freq_scale * theta_extrap;
                float theta = theta_interp;
                float mscale = attn_factor;
                if (c.yarn)
                {
                    const float mix = yarn_ramp(low, high, 2 * i) * static_cast<float>(c.yarn_ext_factor);
                    theta = theta_interp * (1.0f - mix) + theta_extrap * mix;
                    mscale = static_cast<float>(c.yarn_attn_factor * c.rope_attn_factor);
                }
                cos_out[r * half + i] = std::cos(theta) * mscale;
                sin_out[r * half + i] = std::sin(theta) * mscale;
                theta_pow *= theta_scale;
            }
        }
    }

    void select_rope_factors(model_config& c, long context)
    {
        if (c.rope_factors_long.empty()) return;
        c.rope_freq_factors = context > c.rope_orig_ctx ? c.rope_factors_long : c.rope_factors_short;
    }

    std::string describe(const model_config& c)
    {
        std::ostringstream o;
        if (c.qwen4())
        {
            o << c.name << " (" << c.arch << ", " << c.n_layers << " layers " << c.layer_types << ", width "
              << c.d_model << " in " << c.hc_streams << " hyper-connections, gated delta nets of " << c.gdn_key_heads
              << "/" << c.gdn_value_heads << " heads of " << c.gdn_head_dim << ", attention heads " << c.n_heads << "/"
              << c.n_kv_heads << " of " << c.head_dim << " with rope on " << c.rope_dims << " dimensions base "
              << c.rope_base << " and an indexer of " << c.index_heads << " heads over groups of " << c.index_group
              << " beyond " << c.index_budget << " positions, " << c.n_experts << " experts top-" << c.n_experts_used
              << " of " << c.d_ffn_expert << " beside a shared expert of " << c.d_ffn_shared;
            if (c.ple_layer >= 0) o << ", n-gram embeddings in layer " << c.ple_layer;
            o << ", vocabulary " << c.vocab << ", context " << c.ctx_train << ")";
            return o.str();
        }
        if (c.hybrid())
        {
            o << c.name << " (" << c.arch << ", " << c.n_layers << " layers " << c.layer_types << ", width "
              << c.d_model << ", Mamba-3 heads " << c.ssm_heads << " of " << c.ssm_head_dim << " with states of "
              << c.ssm_state << " and rank " << c.ssm_rank << ", attention heads " << c.n_heads << "/" << c.n_kv_heads
              << " of " << c.head_dim << ", " << c.n_experts << " experts top-" << c.n_experts_used << " of "
              << c.d_ffn_expert << " in a latent space of " << c.d_latent << " beside a shared expert of "
              << c.d_ffn_shared << ", vocabulary " << c.vocab << ", context " << c.ctx_train << ")";
            return o.str();
        }
        o << c.name << " (" << c.arch << ", " << c.n_layers << " layers, width " << c.d_model
          << ", heads " << c.n_heads << "/" << c.n_kv_heads << " of " << c.head_dim
          << ", ffn " << c.d_ffn;
        if (c.is_moe()) o << ", " << c.n_experts << " experts top-" << c.n_experts_used;
        o << ", vocabulary " << c.vocab << ", trained context " << c.ctx_train
          << ", rope " << (c.rope == rope_style::neox ? "neox" : "norm") << " base " << c.rope_base;
        if (c.yarn) o << " yarn x" << 1.0 / c.rope_freq_scale;
        else if (c.rope_freq_scale != 1.0) o << " linear x" << 1.0 / c.rope_freq_scale;
        if (c.rope_dims != c.head_dim) o << " on " << c.rope_dims << " dimensions";
        if (!c.rope_factors_long.empty())
            o << " longrope " << (c.rope_freq_factors == c.rope_factors_long ? "long" : "short") << " factors";
        else if (!c.rope_freq_factors.empty()) o << " with frequency factors";
        if (c.multimodal_rope())
            o << ", multimodal rope sections " << c.rope_sections[0] << "/" << c.rope_sections[1] << "/"
              << c.rope_sections[2] << " interleaved";
        if (c.n_deepstack > 0) o << ", deepstack inputs at " << c.n_deepstack << " layers";
        if (c.qkv_bias) o << ", qkv bias";
        if (c.qk_norm) o << ", qk norm";
        if (c.tied_embeddings) o << ", tied embeddings";
        if (c.is_embedding())
        {
            static const char* const pooling[] = { "none", "mean", "first token", "last token", "rank" };
            o << ", embedding model, pooling " << pooling[c.pooling];
        }
        o << ")";
        return o.str();
    }

}
