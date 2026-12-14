// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
// GGUF -> Dlib model specification.
//
// Reads the architecture metadata of a GGUF file into a neutral model_spec, checks
// compatibility against the available Dlib layers, and emits a Dlib model header.
// This is the detection and header-generation stage of the import pipeline; weight
// dequantization/repacking and tokenizer extraction are separate stages.

#ifndef DLIB_GGUF_MODEL_SPEC_H_
#define DLIB_GGUF_MODEL_SPEC_H_

#include "gguf_model_spec_abstract.h"

#include "gguf_reader.h"
#include "gguf_vision_spec.h"
#include <string>
#include <vector>
#include <sstream>
#include <fstream>
#include <stdexcept>

namespace dlib
{
    enum class arch_family { llama, mistral, gemma, gemma2, qwen2, qwen3, mixtral, granite_moe, olala, unknown };

    inline arch_family arch_family_from_name(const std::string& a)
    {
        if (a == "llama")   return arch_family::llama;     // Llama 1/2/3 (and Mistral in many GGUFs)
        if (a == "mistral") return arch_family::mistral;
        if (a == "gemma")   return arch_family::gemma;
        if (a == "gemma2")  return arch_family::gemma2;
        if (a == "qwen2")   return arch_family::qwen2;
        if (a == "qwen3")   return arch_family::qwen3;
        if (a == "mixtral") return arch_family::mixtral;
        if (a == "granitemoe") return arch_family::granite_moe;
        if (a == "olala")   return arch_family::olala;
        return arch_family::unknown;
    }

    // Neutral description of a transformer model, independent of any framework.
    struct model_spec
    {
        std::string arch_name;
        std::string model_name;                 // human-readable identity (general.name)
        arch_family family = arch_family::unknown;
        long n_layers = 0, n_heads = 0, n_kv_heads = 0;
        long d_model = 0, d_ffn = 0, head_dim = 0, vocab_size = 0;
        long ffn_num = 0, ffn_den = 1;          // d_ffn = d_model * ffn_num / ffn_den (reduced)
        double rms_eps = 1e-5, rope_freq_base = 10000.0;
        long n_experts = 0, n_experts_used = 0; // > 0 => mixture of experts

        /* Global scale factors declared by some families (granitemoe). The sentinel
           values mean "not declared": embedding and residual scales default to 1
           (identity), attention_scale 0 selects the standard 1/sqrt(head_dim), and
           logit_scale 0 leaves the logits unscaled. */
        double embedding_scale = 1.0;
        double residual_scale  = 1.0;
        double attention_scale = 0.0;
        double logit_scale     = 0.0;
        std::string rope_scaling_type;          // "", "none", "linear" or "yarn"
        double rope_scaling_factor = 0.0;       // position scaling factor when declared
        long rope_orig_ctx = 0;                 // original context length when declared
        bool tied_embeddings = false;           // no separate output.weight tensor

        /* How a sequence becomes one vector, when the container is an embedding model.

           An embedding container declares <arch>.pooling_type, following the convention
           llama.cpp established: 0 none, 1 mean, 2 the first token, 3 the last token. The
           value matters: a decoder trained with a causal mask has only one position that
           has seen the whole text, the last one, and averaging over positions that each saw
           a prefix would produce a different vector than the model was trained to produce.

           embedding_model is set when the container has no output.weight and declares a
           pooling type, which together mean the vocabulary projection was removed. */
        long pooling_type = -1;
        bool embedding_model = false;
        bool quantized = false;                 // at least one tensor is neither F32 nor F16
        bool qk_norm = false;                   // per-head RMSNorm on Q and K (Qwen3)

        /* Hybrid decoders (olala). layer_types names the mixer of each layer, 'M' for a
           Mamba-3 layer with several inputs and outputs and 'V' for a differential
           attention whose keys and values are tensor products; it is empty for the
           decoders whose layers are all attentions with rotary positions. Such a decoder
           normalizes no hidden state: each block turns the residual stream on its sphere
           (geodesic_update); its feed-forward blocks are mixtures of experts of
           d_ffn_expert hidden values in a latent space of d_latent values, beside a
           shared expert of d_ffn_shared hidden values, routed by sigmoids.

           A Mamba-3 layer holds ssm_heads heads of ssm_head_dim channels, each channel a
           state of ssm_state values with ssm_rank inputs and outputs, ssm_angles pairs of
           which are rotated. An attention gives each of its n_kv_heads key and value heads
           to n_heads / n_kv_heads query heads, the last of them the noise head of the
           group; keys and values are means of tpa_rank tensor products, a query sees
           attention_window positions at most (0 for all), the scores are capped at
           attn_softcap through a hyperbolic tangent (0 for none) and gate_bias is added
           to the gate of the output. hybrid_supported is false when the file declares a
           variant of these layers that the runtime engine does not compute, or a geometry
           beyond the one tt::mamba3_step() takes. */
        std::string layer_types;
        long ssm_heads = 0, ssm_head_dim = 0, ssm_state = 0, ssm_rank = 0, ssm_angles = 0;
        long tpa_rank = 0, attention_window = 0;
        double attn_softcap = 0.0, gate_bias = 0.0;
        long d_ffn_expert = 0, d_ffn_shared = 0, d_latent = 0;
        double expert_weights_scale = 1.0;
        bool hybrid_supported = true;

        bool hybrid() const { return !layer_types.empty(); }
    };

    inline long gcd_long(long a, long b)
    {
        while (b) { long t = a % b; a = b; b = t; }
        return a < 0 ? -a : a;
    }

    /* GGUF files converted from HuggingFace often carry general.name in the
       "<organization>_<repository>" form; when the repository itself starts with the
       organization name (e.g. "tinyllama_tinyllama-1.1b-chat-v1.0"), the prefix is
       redundant and only the repository part is kept. */
    inline std::string clean_model_name(const std::string& name)
    {
        auto lower = [](std::string v) {
            for (char& c : v) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            return v;
        };

        /* Redundant organization prefix ("<org>_<repo>" where the repository
           itself starts with the organization name). */
        std::string out = name;
        const size_t p = out.find('_');
        if (p != std::string::npos && p > 0 && p + 1 < out.size())
        {
            const std::string org = lower(out.substr(0, p));
            const std::string rest = out.substr(p + 1);
            if (rest.size() >= org.size() && lower(rest).compare(0, org.size(), org) == 0)
                out = rest;
        }

        /* Trailing quantization or container markers ("model.Q4_K_S",
           "model-GGUF", "model_f16"...), possibly stacked: strip them from the
           end until none remains. The tag list mirrors the storage formats of
           the GGUF ecosystem; matching is case-insensitive and requires a
           separator so a genuine name ending in, say, "v2" is left alone. */
        static const char* tags[] = {
            "iq1_s", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "iq2_m",
            "iq3_xxs", "iq3_xs", "iq3_s", "iq3_m", "iq4_nl", "iq4_xs",
            "q2_k", "q3_k_s", "q3_k_m", "q3_k_l", "q4_k_s", "q4_k_m",
            "q5_k_s", "q5_k_m", "q6_k", "q8_k",
            "q4_0", "q4_1", "q5_0", "q5_1", "q8_0",
            "f16", "f32", "bf16", "gguf"
        };
        for (bool changed = true; changed; )
        {
            changed = false;
            const std::string low = lower(out);
            for (const char* tag : tags)
            {
                const size_t n = std::char_traits<char>::length(tag);
                if (low.size() > n + 1 && low.compare(low.size() - n, n, tag) == 0)
                {
                    const char sep = low[low.size() - n - 1];
                    if (sep == '.' || sep == '-' || sep == '_')
                    {
                        out.erase(out.size() - n - 1);
                        changed = true;
                        break;
                    }
                }
            }
        }
        return out;
    }

    inline model_spec detect_model(const gguf_reader& g)
    {
        model_spec s;
        s.arch_name = g.get_str("general.architecture", "unknown");
        s.model_name = clean_model_name(g.get_str("general.name", s.arch_name));
        s.family = arch_family_from_name(s.arch_name);

        /* Metadata keys are prefixed by the architecture.  Every number is read within the
           bounds of the published models, generously: 1,024 layers and heads, a width of
           2^17, a feed-forward width of 2^20, heads of 4,096 values, 4,096 experts. */
        const std::string p = s.arch_name;
        s.n_layers   = static_cast<long>(gguf_bounded_int(g, p + ".block_count", 0, 0, 1024));
        s.n_heads    = static_cast<long>(gguf_bounded_int(g, p + ".attention.head_count", 0, 0, 1024));
        s.n_kv_heads = static_cast<long>(gguf_bounded_int(g, p + ".attention.head_count_kv", s.n_heads, 0, 1024));
        s.d_model    = static_cast<long>(gguf_bounded_int(g, p + ".embedding_length", 0, 0, int64_t(1) << 17));
        s.d_ffn      = static_cast<long>(gguf_bounded_int(g, p + ".feed_forward_length", 0, 0, int64_t(1) << 20));
        /* Qwen3 (and some others) decouple head_dim from d_model / n_heads; prefer the explicit
           attention.key_length metadata when present, else fall back to the derived value. */
        {
            const long kl = static_cast<long>(gguf_bounded_int(g, p + ".attention.key_length", 0, 0, 4096));
            s.head_dim = kl > 0 ? kl : (s.n_heads > 0 ? s.d_model / s.n_heads : 0);
        }
        s.rms_eps    = gguf_bounded_double(g, p + ".attention.layer_norm_rms_epsilon", 1e-5, 0.0, 1.0);
        s.rope_freq_base = gguf_bounded_double(g, p + ".rope.freq_base", 10000.0, 1e-3, 1e12);
        /* RoPE position scaling. Modern GGUFs declare it under rope.scaling.*; older
           files carry the legacy rope.scale_linear factor. Reference implementations apply a linear
           factor to every position, so ignoring a declared scaling silently diverges
           from the reference; the compatibility check below turns it into a blocker
           until the corresponding support lands in the rotary layer. */
        s.rope_scaling_type = g.get_str(p + ".rope.scaling.type", "");
        s.rope_scaling_factor = gguf_bounded_double(g, p + ".rope.scaling.factor", 0.0, 0.0, 1e6);
        s.rope_orig_ctx = static_cast<long>(gguf_bounded_int(g, p + ".rope.scaling.original_context_length", 0, 0,
            int64_t(1) << 26));
        if (s.rope_scaling_type.empty() && g.has(p + ".rope.scale_linear"))
        {
            s.rope_scaling_type = "linear";
            s.rope_scaling_factor = gguf_bounded_double(g, p + ".rope.scale_linear", 0.0, 0.0, 1e6);
        }
        s.n_experts  = static_cast<long>(gguf_bounded_int(g, p + ".expert_count", 0, 0, 4096));
        s.n_experts_used = static_cast<long>(gguf_bounded_int(g, p + ".expert_used_count", 0, 0, s.n_experts));
        s.embedding_scale = gguf_bounded_double(g, p + ".embedding_scale", 1.0, -1e6, 1e6);
        s.residual_scale  = gguf_bounded_double(g, p + ".residual_scale", 1.0, -1e6, 1e6);
        s.attention_scale = gguf_bounded_double(g, p + ".attention.scale", 0.0, -1e6, 1e6);
        s.logit_scale     = gguf_bounded_double(g, p + ".logit_scale", 0.0, -1e6, 1e6);

        if (g.has("tokenizer.ggml.tokens"))
            s.vocab_size = static_cast<long>(g.at("tokenizer.ggml.tokens").arr_str.size());
        else
            s.vocab_size = static_cast<long>(gguf_bounded_int(g, p + ".vocab_size", 0, 0, int64_t(1) << 24));

        if (s.d_model > 0 && s.d_ffn > 0)
        {
            const long gg = gcd_long(s.d_ffn, s.d_model);
            s.ffn_num = s.d_ffn / gg;
            s.ffn_den = s.d_model / gg;
        }

        s.tied_embeddings = (g.find_tensor("output.weight") == nullptr);
        s.pooling_type = static_cast<long>(gguf_bounded_int(g, p + ".pooling_type", -1, -1, 16));
        s.embedding_model = s.tied_embeddings && s.pooling_type >= 0;
        s.qk_norm = (g.find_tensor("blk.0.attn_q_norm.weight") != nullptr);
        for (const auto& t : g.tensors()) if (t.is_quantized()) { s.quantized = true; break; }

        if (s.family == arch_family::olala)
        {
            auto flag = [&](const char* key, bool def) {
                return g.has(p + "." + key) ? g.get_int(p + "." + key, def ? 1 : 0) != 0 : def;
            };
            s.layer_types = g.get_str(p + ".layer_types", "");
            s.ssm_head_dim = static_cast<long>(gguf_bounded_int(g, p + ".mamba_headdim", 0, 0, 4096));
            s.ssm_state = static_cast<long>(gguf_bounded_int(g, p + ".ssm.state_size", 0, 0, 4096));
            s.ssm_rank = static_cast<long>(gguf_bounded_int(g, p + ".mamba_mimo_dim", 0, 0, 64));
            s.ssm_angles = static_cast<long>(gguf_bounded_int(g, p + ".num_rope_angles", 0, 0, 4096));
            const long inner = static_cast<long>(gguf_bounded_int(g, p + ".ssm.inner_size", 0, 0, int64_t(1) << 20));
            s.ssm_heads = s.ssm_head_dim > 0 ? inner / s.ssm_head_dim : 0;
            s.tpa_rank = static_cast<long>(gguf_bounded_int(g, p + ".tpa_rank", 0, 0, 64));
            s.attention_window = static_cast<long>(gguf_bounded_int(g, p + ".attention.sliding_window", 0, 0,
                int64_t(1) << 26));
            s.attn_softcap = gguf_bounded_double(g, p + ".attn_logit_softcapping", 0.0, 0.0, 1e6);
            s.gate_bias = gguf_bounded_double(g, p + ".gate_bias", 0.0, -1e6, 1e6);
            s.d_ffn_expert = static_cast<long>(gguf_bounded_int(g, p + ".expert_feed_forward_length", 0, 0,
                int64_t(1) << 20));
            s.d_ffn_shared = static_cast<long>(gguf_bounded_int(g, p + ".expert_shared_feed_forward_length", 0, 0,
                int64_t(1) << 20));
            s.d_latent = static_cast<long>(gguf_bounded_int(g, p + ".moe_latent_size", 0, 0, int64_t(1) << 17));
            s.expert_weights_scale = gguf_bounded_double(g, p + ".expert_weights_scale", 1.0, -1e6, 1e6);
            // The scores of a head are divided by its width, and its queries and keys are normalized.
            if (s.head_dim > 0) s.attention_scale = 1.0 / static_cast<double>(s.head_dim);
            s.qk_norm = true;
            const long noise = static_cast<long>(gguf_bounded_int(g, p + ".num_noise_heads", 0, 0, 1024));
            const long signal = static_cast<long>(gguf_bounded_int(g, p + ".num_signal_heads", 0, 0, 1024));
            bool known = static_cast<long>(s.layer_types.size()) == s.n_layers && s.n_layers > 0;
            for (char t : s.layer_types) known = known && (t == 'M' || t == 'V');
            s.hybrid_supported = known
                && flag("geodesic_update", false) && !flag("final_norm", false) && flag("gate_attn", false)
                && !g.has(p + ".rope.dimension_count")
                && gguf_bounded_int(g, p + ".ssm.group_count", 1, 0, 1024) == 1
                && gguf_bounded_int(g, p + ".expert_gating_func", 0, 0, 16) == 2
                && gguf_bounded_int(g, p + ".expert_shared_count", 0, 0, 4096) == 1
                && s.ssm_heads > 0 && s.ssm_heads * s.ssm_head_dim == inner && s.ssm_state > 0
                && s.ssm_state % 2 == 0 && s.ssm_rank > 0 && s.ssm_angles <= s.ssm_state / 2
                && s.tpa_rank > 0 && noise == s.n_kv_heads && signal + noise == s.n_heads && noise > 0
                && s.n_heads / noise >= 2 && s.n_heads % noise == 0
                && s.n_experts > 0 && s.n_experts_used > 0 && s.d_ffn_expert > 0 && s.d_ffn_shared > 0
                && s.d_latent > 0
                // The inputs and the angles tt::mamba3_step() takes, and states that a long indexes.
                && s.ssm_rank <= 8 && s.ssm_angles <= 256 && inner <= 65536
                && static_cast<int64_t>(inner) * s.ssm_state <= (int64_t(1) << 26)
                && static_cast<int64_t>(s.ssm_heads) * s.ssm_rank * s.ssm_state <= (int64_t(1) << 26);
        }
        return s;
    }

    /* Lower-case a model name into a valid C++ identifier: alphanumerics are kept,
       everything else collapses into single underscores. "TinyLlama-1.1B-Chat-v1.0"
       becomes "tinyllama_1_1b_chat_v1_0". */
    inline std::string sanitize_identifier(const std::string& s)
    {
        std::string id;
        for (char c : s)
        {
            if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) id += c;
            else if (c >= 'A' && c <= 'Z') id += static_cast<char>(c - 'A' + 'a');
            else if (!id.empty() && id.back() != '_') id += '_';
        }
        while (!id.empty() && id.back() == '_') id.pop_back();
        if (id.empty()) id = "model";
        if (id[0] >= '0' && id[0] <= '9') id = "m_" + id;
        return id;
    }

    /* The canonical identifier of a model: sanitized general.name, falling back to the
       architecture name. Used to derive the generated namespace, the header guard and
       the default output file names, so successive imports do not collide. */
    inline std::string model_identifier(const model_spec& s)
    {
        return sanitize_identifier(s.model_name.empty() ? s.arch_name : s.model_name);
    }

    inline std::string describe(const model_spec& s)
    {
        std::ostringstream o;
        o << "Model name         : " << s.model_name << "\n"
          << "Architecture       : " << s.arch_name << "\n"
          << "Layers             : " << s.n_layers << "\n"
          << "Attention heads    : " << s.n_heads << "\n"
          << "KV heads           : " << s.n_kv_heads
          << " (GQA repeat " << (s.n_kv_heads ? s.n_heads / s.n_kv_heads : 0) << "x)\n"
          << "Embedding dim      : " << s.d_model << "\n"
          << "Head dim           : " << s.head_dim << "\n"
          << "FFN hidden         : " << s.d_ffn
          << " (= d_model * " << s.ffn_num << " / " << s.ffn_den << ")\n"
          << "Vocab size         : " << s.vocab_size << "\n"
          << "RMSNorm epsilon    : " << s.rms_eps << "\n"
          << "RoPE freq base     : " << s.rope_freq_base << "\n"
          << "RoPE scaling       : "
          << (s.rope_scaling_type.empty() || s.rope_scaling_type == "none"
              ? std::string("none")
              : s.rope_scaling_type + " (factor " + std::to_string(s.rope_scaling_factor)
                + (s.rope_orig_ctx ? ", original ctx " + std::to_string(s.rope_orig_ctx) : "") + ")")
          << "\n"
          << "Experts            : " << s.n_experts
          << (s.n_experts ? " (used " + std::to_string(s.n_experts_used) + ")" : "") << "\n";
        if (s.embedding_scale != 1.0 || s.residual_scale != 1.0
            || s.attention_scale != 0.0 || s.logit_scale != 0.0)
            o << "Scales             : embedding " << s.embedding_scale
              << ", residual " << s.residual_scale
              << ", attention " << s.attention_scale
              << ", logit " << s.logit_scale << "\n";
        o << "QK-Norm            : " << (s.qk_norm ? "yes" : "no") << "\n"
          << "Tied embeddings    : " << (s.tied_embeddings ? "yes" : "no") << "\n"
          << (s.embedding_model
                 ? "Embedding model    : yes (pooling "
                       + std::string(s.pooling_type == 1 ? "mean"
                                   : s.pooling_type == 2 ? "first token"
                                   : s.pooling_type == 3 ? "last token" : "none")
                       + ", " + std::to_string(s.d_model) + " dimensions)\n"
                 : std::string())
          << "Quantized weights  : " << (s.quantized ? "yes" : "no") << "\n";
        if (s.hybrid())
            o << "Layer types        : " << s.layer_types << " (M Mamba-3, V differential attention)\n"
              << "Mamba-3 heads      : " << s.ssm_heads << " of " << s.ssm_head_dim << " channels, states of "
              << s.ssm_state << ", rank " << s.ssm_rank << ", " << s.ssm_angles << " rotated pairs\n"
              << "Tensor products    : rank " << s.tpa_rank << ", window " << s.attention_window
              << ", scores capped at " << s.attn_softcap << "\n"
              << "Latent experts     : hidden " << s.d_ffn_expert << " in a space of " << s.d_latent
              << ", shared expert of " << s.d_ffn_shared << ", weights scaled by " << s.expert_weights_scale << "\n";
        return o.str();
    }

    struct compat_result
    {
        bool ok = true;
        std::vector<std::string> blockers;
        std::vector<std::string> notes;
    };

    inline compat_result check_compatibility(const model_spec& s, bool fused_attention_path = true)
    {
        /* fused_attention_path distinguishes the two consumers, the template network
           and the runtime engine, which passes false. Both hold the QKV biases of the
           qwen2 family, so no check depends on it at present. */
        compat_result r;
        if (s.family == arch_family::gemma || s.family == arch_family::gemma2)
            r.blockers.push_back("Gemma family needs (1+w) RMSNorm, embedding scaling and GeGLU, not available yet");
        /* qwen2 QKV biases are held by the bias slots the fused attention packing
           allocates for the families that carry them; the first support tranche applies
           them in the inference forwards and freezes them during training (their
           gradients are zeroed). */
        (void)fused_attention_path;
        if (s.hybrid() || s.family == arch_family::olala)
        {
            /* Hybrid decoders run through the runtime engine, which reads their tokens one
               after the other with the states of their layers; the template network has
               no such layers. */
            if (fused_attention_path)
                r.blockers.push_back("hybrid decoders import only through the runtime engine (no Mamba-3 layer nor "
                    "geodesic update in the template network)");
            else if (!s.hybrid_supported)
                r.blockers.push_back("this variant of the hybrid layers of architecture '" + s.arch_name
                    + "' is not supported");
            if (s.d_model <= 0 || s.n_layers <= 0 || s.vocab_size <= 0)
                r.blockers.push_back("incomplete metadata (missing dimensions)");
            r.ok = r.blockers.empty();
            return r;
        }
        if (s.n_experts > 0)
        {
            /* MoE support scope: the runtime engine implements the canonical routing
               (softmax over the router logits, top-k selection, renormalization of
               the selected weights) with independent SwiGLU experts, which covers
               the mixtral and granitemoe conventions; llama/mistral cover Mixtral
               files that declare the base architecture. Families with a shared
               expert or a different gating (qwen2moe, deepseek) stay blocked, and
               the template network path has no MoE-capable feed-forward packing. */
            const bool runtime_moe_family =
                s.family == arch_family::llama || s.family == arch_family::mistral
                || s.family == arch_family::mixtral || s.family == arch_family::granite_moe;
            if (fused_attention_path)
                r.blockers.push_back("MoE models import only through the runtime engine (no expert packing in the template network)");
            else if (!runtime_moe_family)
                r.blockers.push_back("MoE routing convention of architecture '" + s.arch_name + "' is not supported");
            else if (s.n_experts_used <= 0 || s.n_experts_used > s.n_experts)
                r.blockers.push_back("invalid expert_used_count in metadata");
        }
        if (s.rope_scaling_type == "linear" && s.rope_scaling_factor > 0.0)
            r.blockers.push_back("declared linear RoPE scaling (factor "
                + std::to_string(s.rope_scaling_factor)
                + ") is applied to every position by the reference and is not supported yet");
        if (s.rope_scaling_type == "yarn")
            r.notes.push_back("declared YaRN RoPE scaling is not applied on import; sequences beyond the original context length will degrade");
        if (s.head_dim <= 0 || (s.head_dim % 2) != 0)
            r.blockers.push_back("head_dim must be even for RoPE");
        if (s.n_kv_heads <= 0 || (s.n_heads % s.n_kv_heads) != 0)
            r.blockers.push_back("n_heads must be a multiple of n_kv_heads");
        if (s.d_model <= 0 || s.n_layers <= 0 || s.vocab_size <= 0)
            r.blockers.push_back("incomplete metadata (missing dimensions)");
        if (s.quantized)
            r.notes.push_back("Weights are quantized; the converter dequantizes legacy (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0) k-quant (Q2_K..Q6_K) and IQ4_NL formats; grid-based i-quants (IQ1/IQ2/IQ3) are not supported");
        r.ok = r.blockers.empty();
        return r;
    }

    // Emit a Dlib model header. The network uses the unified GQA stack with ACT disabled
    // and the exact FFN ratio, so it depends on the FFN-ratio parameters added to
    // gqa_transformer_unified::transformer_stack. The namespace and the include guard are
    // derived from the model identity unless an explicit namespace is given, so several
    // generated headers can coexist in a program embedding a catalog of imported models.
    /* Passing a vision spec turns the emitted header multimodal: it then also declares the
       tower's geometry, the fusion policy that carries it, and hands that policy to the
       decoder configuration. A text-only header is emitted exactly as before, the policy
       defaulting to the identity alias, so its network type and its archives are unchanged.

       HAS_VISION is always declared so that one program can be compiled against either
       kind of header without the source having to know which. */
    inline void emit_header(const model_spec& s, const std::string& path,
        const std::string& ns = "", const vision_spec* vs = nullptr)
    {
        if (vs && vs->projection_dim != s.d_model)
            throw std::runtime_error("emit_header: the projector emits "
                + std::to_string(vs->projection_dim) + "-wide vectors and the decoder "
                "expects " + std::to_string(s.d_model)
                + "; the two files do not belong to the same model");

        std::ofstream out(path);
        if (!out) throw std::runtime_error("emit_header: cannot write " + path);

        const std::string id = ns.empty() ? model_identifier(s) : ns;
        std::string guard = "DLIB_IMPORTED_";
        for (char c : id)
            guard += (c >= 'a' && c <= 'z') ? static_cast<char>(c - 'a' + 'A') : c;
        guard += "_H_";

        out << "// Generated by slm_gguf_import. Source architecture: " << s.arch_name << ".\n"
            << "// Edit with care; regenerate from the source model when the spec changes.\n"
            << "#ifndef " << guard << "\n#define " << guard << "\n\n"
            << "#include <dlib/dnn/decoder_transformer_config.h>\n\n"
            << "namespace " << id << "\n{\n"
            << "    // Identity of the imported model, for display and catalog selection.\n"
            << "    static const char* const MODEL_NAME = \"" << s.model_name << "\";\n\n"
            << "    static constexpr long VOCAB_SIZE    = " << s.vocab_size << ";\n"
            << "    static constexpr long NUM_LAYERS    = " << s.n_layers << ";\n"
            << "    static constexpr long NUM_HEADS     = " << s.n_heads << ";\n"
            << "    static constexpr long NUM_KV_HEADS  = " << s.n_kv_heads << ";\n"
            << "    static constexpr long EMBEDDING_DIM = " << s.d_model << ";\n"
            << "    static constexpr long HEAD_DIM      = " << s.head_dim << ";\n"
            << "    static constexpr bool USE_QK_NORM   = " << (s.qk_norm ? "true" : "false") << ";\n"
            << "    static constexpr long FFN_NUM       = " << s.ffn_num
            << ";  // hidden = EMBEDDING_DIM * FFN_NUM / FFN_DEN = " << s.d_ffn << "\n"
            << "    static constexpr long FFN_DEN       = " << s.ffn_den << ";\n\n"
            << "    static constexpr bool HAS_VISION    = " << (vs ? "true" : "false") << ";\n\n";

        if (vs)
        {
            out << "    // Geometry of the vision tower carried by this model.\n"
                << "    static constexpr long IMAGE_SIZE    = " << vs->image_size << ";\n"
                << "    static constexpr long PATCH_SIZE    = " << vs->patch_size << ";\n"
                << "    static constexpr long VISION_WIDTH  = " << vs->d_model << ";\n"
                << "    static constexpr long VISION_LAYERS = " << vs->n_layers << ";\n"
                << "    static constexpr long VISION_HEADS  = " << vs->n_heads << ";\n"
                << "    static constexpr long VISION_FFN    = " << vs->d_ffn << ";\n"
                << "    static constexpr long SHUFFLE       = " << vs->scale_factor << ";\n\n"
                << "    using config = dlib::multimodal_transformer_config<\n"
                << "        VOCAB_SIZE, NUM_LAYERS, NUM_HEADS, NUM_KV_HEADS, EMBEDDING_DIM, FFN_NUM, FFN_DEN,\n"
                << "        IMAGE_SIZE, PATCH_SIZE, VISION_WIDTH, VISION_LAYERS, VISION_HEADS, VISION_FFN,\n"
                << "        SHUFFLE, HEAD_DIM, USE_QK_NORM>;\n\n"
                << "    // Positions a prompt must reserve for one image.\n"
                << "    static constexpr long VISUAL_TOKENS = config::VISUAL_TOKENS;\n"
                << "    using vision_tower = config::vision_tower;\n\n";
        }
        else
        {
            out << "    using config = dlib::decoder_transformer_config<\n"
                << "        VOCAB_SIZE, NUM_LAYERS, NUM_HEADS, NUM_KV_HEADS, EMBEDDING_DIM, FFN_NUM, FFN_DEN,\n"
                << "        HEAD_DIM, USE_QK_NORM>;\n\n";
        }

        out
            << "    // Strict model definition. network_type<false> is the inference network\n"
            << "    // (generation / chatbot); network_type<true> is the training network used\n"
            << "    // for fine-tuning. The imported weights are loaded into this exact type.\n"
            << "    template <bool is_training>\n"
            << "    using network_type = config::network_type<is_training>;\n\n"
            << "    // GGUF tensor names consumed by the weight-repacking stage:\n"
            << "    //   token_embd.weight, output_norm.weight"
            << (s.tied_embeddings ? " (output tied to token_embd)" : ", output.weight") << "\n"
            << "    //   blk.{i}.attn_norm.weight\n"
            << "    //   blk.{i}.attn_q.weight, blk.{i}.attn_k.weight, blk.{i}.attn_v.weight, blk.{i}.attn_output.weight\n"
            << (s.qk_norm ? "    //   blk.{i}.attn_q_norm.weight, blk.{i}.attn_k_norm.weight\n" : "")
            << "    //   blk.{i}.ffn_norm.weight\n"
            << "    //   blk.{i}.ffn_gate.weight, blk.{i}.ffn_up.weight, blk.{i}.ffn_down.weight\n"
            << "}\n\n"
            << "/* The first imported-model header included in a translation unit claims the\n"
            << "   generic `imported_model` alias, so single-model programs compile unchanged\n"
            << "   whatever the model-specific namespace is. Programs embedding several models\n"
            << "   include several generated headers and use the explicit namespaces. */\n"
            << "#ifndef DLIB_IMPORTED_MODEL_ALIAS_DEFINED\n"
            << "#define DLIB_IMPORTED_MODEL_ALIAS_DEFINED\n"
            << "namespace imported_model = " << id << ";\n"
            << (vs ? "/* A macro as well as a constant: code that names the tower's types cannot be\n"
                     "   compiled at all against a text-only header, and the preprocessor is what\n"
                     "   keeps it out. HAS_VISION serves the runtime tests, this serves the\n"
                     "   compiler. */\n"
                     "#define DLIB_IMPORTED_MODEL_HAS_VISION 1\n" : "")
            << "#endif\n"
            << "\n#endif // " << guard << "\n";

        out.flush();
        if (!out) throw std::runtime_error("emit_header: failed writing " + path);
    }
}

#endif // DLIB_GGUF_MODEL_SPEC_H_
