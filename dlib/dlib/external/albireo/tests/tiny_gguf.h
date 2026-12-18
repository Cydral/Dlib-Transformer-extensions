// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TESTS_TINY_GGUF_H_
#define ALBIREO_TESTS_TINY_GGUF_H_

/*
    A GGUF file of a tiny model of the qwen3 architecture, written in memory, for the tests
    that load models: two layers of width 64, a byte-level vocabulary with the control
    tokens of ChatML, a chat template naming them (by default that of a model whose
    reasoning a request switches, or the one given to build()), and weights in single
    precision drawn from a fixed sequence.  The file computes nothing meaningful, and loads
    and runs as a published model does.  experts() gives each layer a mixture of experts in
    place of its feed-forward block (the qwen3moe architecture).  merged_split() adds the
    keys that llama.cpp leaves in a model it merged from its parts back into one file.

    Every field of the header is recorded with its offset, its size and a label, so that a
    test can damage one field at a time and check that the loader refuses the file.

    build_hybrid() writes a tiny model of the olala architecture instead: four layers of
    width 64, two Mamba-3 layers with several inputs and outputs and two differential
    attentions, each followed by a mixture of experts in a latent space beside a shared
    expert, with the same vocabulary.  latent() widens that latent space and
    compact_experts() stores the experts in Q8_0 and the exit of the latent space in BF16,
    for the tests of the devices, which read these formats in place.

    build_qwen4() writes a tiny model of the qwen4exp architecture (Qwen4): four layers of
    width 64 in four hyper-connections, gated delta nets in layers 0 and 2 and attentions with
    an indexer in layers 1 and 3, whose queries read every position up to position 18 and
    the four best groups of four positions beyond, the per-layer embeddings of the n-grams in
    layer 1, and mixtures of experts beside a shared expert, with the same vocabulary and the
    hash multipliers of Qwen4-35B-A3B.  build_qwen4_parts() writes the same model in three
    parts, as llama.cpp splits a model: the metadata, the tensors of the first two layers,
    then the others.
*/

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace albireo_test
{

    struct gguf_field
    {
        std::string label;   // "kv qwen3.block_count", "dims token_embd.weight", ...
        size_t offset = 0;
        size_t size = 0;
    };

    struct tiny_gguf
    {
        std::vector<unsigned char> bytes;
        std::vector<gguf_field> fields;
        size_t header_end = 0;   // first byte of the tensor data

        const gguf_field* find(const std::string& label) const
        {
            for (const auto& f : fields)
                if (f.label == label) return &f;
            return nullptr;
        }

        // A copy with the field of the given label set to value (little endian, truncated
        // to the size of the field).
        std::vector<unsigned char> with(const std::string& label, uint64_t value) const
        {
            std::vector<unsigned char> b = bytes;
            const gguf_field* f = find(label);
            if (f)
                for (size_t i = 0; i < f->size; ++i) b[f->offset + i] = static_cast<unsigned char>(value >> (8 * i));
            return b;
        }

        bool save(const std::string& path, const std::vector<unsigned char>& b) const
        {
            std::FILE* f = std::fopen(path.c_str(), "wb");
            if (!f) return false;
            const bool ok = b.empty() || std::fwrite(b.data(), 1, b.size(), f) == b.size();
            return std::fclose(f) == 0 && ok;
        }
    };

    class tiny_gguf_writer
    {
    public:
        // The width of the heads, 16 by default; 32 gives rows of whole groups of 8-bit keys and values.
        tiny_gguf_writer& head_dim(long hd)
        {
            head_dim_ = hd;
            return *this;
        }

        /*
            The control tokens of the channels of Olala in the vocabulary, in the place of padding
            tokens: with build_hybrid(), whose template names them, the model takes the channels
            format.
        */
        tiny_gguf_writer& channel_tokens(bool on)
        {
            channel_tokens_ = on;
            return *this;
        }

        // Biases of the queries, keys and values in every layer, as the models of Qwen2 have.
        tiny_gguf_writer& biases(bool on)
        {
            biases_ = on;
            return *this;
        }

        // A mixture of count experts in every layer, of which used answer a token, each of width 20.
        tiny_gguf_writer& experts(long count, long used)
        {
            experts_ = count;
            experts_used_ = used;
            return *this;
        }

        /*
            The keys that llama.cpp leaves in a model it merged from its parts back into one
            file, as in Qwen2.5 Coder 7B of Qwen: split.no and split.count at 0 in 16 bits, and
            split.tensors.count in 32 bits.
        */
        tiny_gguf_writer& merged_split(bool on)
        {
            merged_ = on;
            return *this;
        }

        // The width of the latent space of the experts of the hybrid decoder, 16 by default.
        tiny_gguf_writer& latent(long width)
        {
            latent_ = width;
            return *this;
        }

        /*
            The experts of the hybrid decoder in Q8_0 and the exit of their latent space in BF16,
            as the files of the family keep them, instead of single precision.  Their rows then
            hold whole groups of 32 values: a latent space and experts of a multiple of 32.
        */
        tiny_gguf_writer& compact_experts(bool on)
        {
            compact_ = on;
            return *this;
        }

        // The chat template of a model whose reasoning a request switches.
        static std::string switchable_template()
        {
            return "{%- if tools %}<tool_call>{%- endif %}{{- '<|im_start|>' + message.role + '\\n' }}"
                "{%- if enable_thinking is defined %}<think>{%- endif %}";
        }

        // The chat template of a model that reasons before every answer, as the thinking variants of Qwen3-VL.
        static std::string thinking_template()
        {
            return "{%- for message in messages %}{{- '<|im_start|>' + message.role + '\\n' + message.content + "
                "'<|im_end|>\\n' }}{%- endfor %}{%- if add_generation_prompt %}"
                "{{- '<|im_start|>assistant\\n<think>\\n' }}{%- endif %}";
        }

        tiny_gguf build(const std::string& chat_template = switchable_template())
        {
            out_ = tiny_gguf();
            const long d = 64, ff = 128, heads = 4, kv_heads = 2, layers = 2;
            const long hd = head_dim_;
            // A width no vector of the kernels divides.
            const long expert_ff = 20;
            const std::string arch = experts_ > 0 ? "qwen3moe" : "qwen3";
            std::vector<std::string> tokens;
            std::vector<int32_t> types;
            const long vocab = vocabulary(tokens, types, channel_tokens_);

            std::vector<tensor> list;
            list.push_back({ "token_embd.weight", { uint64_t(d), uint64_t(vocab) } });
            for (long l = 0; l < layers; ++l)
            {
                const std::string p = "blk." + std::to_string(l) + ".";
                list.push_back({ p + "attn_norm.weight", { uint64_t(d) } });
                list.push_back({ p + "attn_q.weight", { uint64_t(d), uint64_t(heads * hd) } });
                list.push_back({ p + "attn_k.weight", { uint64_t(d), uint64_t(kv_heads * hd) } });
                list.push_back({ p + "attn_v.weight", { uint64_t(d), uint64_t(kv_heads * hd) } });
                list.push_back({ p + "attn_output.weight", { uint64_t(heads * hd), uint64_t(d) } });
                if (biases_)
                {
                    list.push_back({ p + "attn_q.bias", { uint64_t(heads * hd) } });
                    list.push_back({ p + "attn_k.bias", { uint64_t(kv_heads * hd) } });
                    list.push_back({ p + "attn_v.bias", { uint64_t(kv_heads * hd) } });
                }
                list.push_back({ p + "attn_q_norm.weight", { uint64_t(hd) } });
                list.push_back({ p + "attn_k_norm.weight", { uint64_t(hd) } });
                list.push_back({ p + "ffn_norm.weight", { uint64_t(d) } });
                if (experts_ > 0)
                {
                    const uint64_t n = static_cast<uint64_t>(experts_);
                    list.push_back({ p + "ffn_gate_inp.weight", { uint64_t(d), n }, 0.0f, 4.0f });
                    list.push_back({ p + "ffn_gate_exps.weight", { uint64_t(d), uint64_t(expert_ff), n } });
                    list.push_back({ p + "ffn_up_exps.weight", { uint64_t(d), uint64_t(expert_ff), n } });
                    list.push_back({ p + "ffn_down_exps.weight", { uint64_t(expert_ff), uint64_t(d), n } });
                    continue;
                }
                list.push_back({ p + "ffn_gate.weight", { uint64_t(d), uint64_t(ff) } });
                list.push_back({ p + "ffn_up.weight", { uint64_t(d), uint64_t(ff) } });
                list.push_back({ p + "ffn_down.weight", { uint64_t(ff), uint64_t(d) } });
            }
            list.push_back({ "output_norm.weight", { uint64_t(d) } });

            u32(0x46554747u);
            u32(3);
            field("tensor_count", 8);
            u64(list.size());
            field("kv_count", 8);
            const size_t kv_count_at = out_.bytes.size();
            u64(0);
            uint64_t kv = 0;
            kv_str("general.architecture", arch); ++kv;
            kv_str("general.name", "tiny"); ++kv;
            kv_u64(arch + ".block_count", layers); ++kv;
            kv_u64(arch + ".context_length", 4096); ++kv;
            kv_u64(arch + ".embedding_length", d); ++kv;
            kv_u64(arch + ".feed_forward_length", ff); ++kv;
            kv_u64(arch + ".attention.head_count", heads); ++kv;
            kv_u64(arch + ".attention.head_count_kv", kv_heads); ++kv;
            kv_u64(arch + ".attention.key_length", hd); ++kv;
            kv_u64(arch + ".attention.value_length", hd); ++kv;
            kv_u64(arch + ".rope.dimension_count", hd); ++kv;
            kv_f32(arch + ".attention.layer_norm_rms_epsilon", 1e-6f); ++kv;
            kv_f32(arch + ".rope.freq_base", 1000000.0f); ++kv;
            if (experts_ > 0)
            {
                kv_u64(arch + ".expert_count", static_cast<uint64_t>(experts_)); ++kv;
                kv_u64(arch + ".expert_used_count", static_cast<uint64_t>(experts_used_)); ++kv;
                kv_u64(arch + ".expert_feed_forward_length", expert_ff); ++kv;
            }
            kv_u64("general.alignment", 32); ++kv;
            kv_str("tokenizer.ggml.model", "gpt2"); ++kv;
            kv_str("tokenizer.ggml.pre", "qwen2"); ++kv;
            kv_strings("tokenizer.ggml.tokens", tokens); ++kv;
            kv_ints("tokenizer.ggml.token_type", types); ++kv;
            kv_strings("tokenizer.ggml.merges", { "\xc4\xa0 t", "h e" }); ++kv;
            kv_u64("tokenizer.ggml.eos_token_id", 258); ++kv;
            kv_u64("tokenizer.ggml.bos_token_id", 256); ++kv;
            kv_u64("tokenizer.ggml.add_bos_token", 0); ++kv;
            kv_str("tokenizer.chat_template", chat_template); ++kv;
            if (merged_)
            {
                kv_u16("split.no", 0); ++kv;
                kv_u16("split.count", 0); ++kv;
                kv_i32("split.tensors.count", static_cast<int32_t>(list.size())); ++kv;
            }
            for (size_t i = 0; i < 8; ++i) out_.bytes[kv_count_at + i] = static_cast<unsigned char>(kv >> (8 * i));

            write_tensors(list);
            return out_;
        }

        /*
            A model of the olala architecture.  The values of its vectors stand around those of
            a trained model: scales and factors around one, steps of the states below one.
        */
        tiny_gguf build_hybrid()
        {
            out_ = tiny_gguf();
            const long d = 64, layers = 4;
            const long ssm_heads = 8, ssm_hd = 16, state = 16, rank = 2, angles = 4;
            const long heads = 8, kv_heads = 2, hd = 32, tpa = 2, signal = heads - kv_heads;
            const long experts = 8, used = 2, hidden = 32, latent = latent_, shared = 48;
            const std::string types = "MVMV";
            std::vector<std::string> tokens;
            std::vector<int32_t> token_types;
            const long vocab = vocabulary(tokens, token_types, channel_tokens_);

            auto u = [](long v) { return static_cast<uint64_t>(v); };
            std::vector<tensor> list;
            // The hidden states have a length of one: an output matrix of this size gives logits of a few units.
            list.push_back({ "output.weight", { u(d), u(vocab) }, 0.0f, 8.0f });
            list.push_back({ "token_embd.weight", { u(d), u(vocab) } });
            for (long l = 0; l < layers; ++l)
            {
                const std::string p = "blk." + std::to_string(l) + ".";
                list.push_back({ p + "geo_mixer_scale", { 1 }, 1.0f, 0.2f });
                list.push_back({ p + "geo_mixer_bias", { 1 }, 0.02f, 0.02f });
                list.push_back({ p + "geo_mlp_scale", { 1 }, 1.0f, 0.2f });
                list.push_back({ p + "geo_mlp_bias", { 1 }, 0.02f, 0.02f });
                if (types[static_cast<size_t>(l)] == 'M')
                {
                    list.push_back({ p + "ssm_in.weight", { u(d), u(ssm_heads * (2 * ssm_hd + 3)) }, 0.0f, 0.8f });
                    list.push_back({ p + "ssm_in_dyn.weight", { u(d), u(2 * rank * state + angles) }, 0.0f, 0.8f });
                    list.push_back({ p + "attn_output.weight", { u(ssm_heads * ssm_hd), u(d) } });
                    list.push_back({ p + "ssm_b_norm.weight", { u(state) }, 1.0f, 0.2f });
                    list.push_back({ p + "ssm_c_norm.weight", { u(state) }, 1.0f, 0.2f });
                    list.push_back({ p + "ssm_b_bias", { u(state), u(rank), u(ssm_heads) }, 1.0f, 0.6f });
                    list.push_back({ p + "ssm_c_bias", { u(state), u(rank), u(ssm_heads) }, 1.0f, 0.6f });
                    list.push_back({ p + "ssm_dt_bias", { u(ssm_heads) }, -1.0f, 1.0f });
                    list.push_back({ p + "ssm_d", { u(ssm_heads) }, 1.0f, 0.6f });
                    list.push_back({ p + "ssm_mimo_x", { u(ssm_hd), u(rank), u(ssm_heads) }, 0.5f, 0.4f });
                    list.push_back({ p + "ssm_mimo_z", { u(ssm_hd), u(rank), u(ssm_heads) }, 1.0f, 0.6f });
                    list.push_back({ p + "ssm_mimo_o", { u(ssm_hd), u(rank), u(ssm_heads) }, 0.5f, 0.4f });
                }
                else
                {
                    list.push_back({ p + "attn_q.weight", { u(d), u(heads * hd) }, 0.0f, 0.8f });
                    list.push_back({ p + "attn_wa_k.weight", { u(d), u(kv_heads * tpa) }, 0.0f, 1.6f });
                    list.push_back({ p + "attn_wb_k.weight", { u(d), u(tpa * hd) }, 0.0f, 1.6f });
                    list.push_back({ p + "attn_wa_v.weight", { u(d), u(kv_heads * tpa) }, 0.0f, 1.6f });
                    list.push_back({ p + "attn_wb_v.weight", { u(d), u(tpa * hd) }, 0.0f, 1.6f });
                    list.push_back({ p + "attn_shift_k.weight", { u(d), u(kv_heads) }, 0.0f, 1.6f });
                    list.push_back({ p + "attn_shift_v.weight", { u(d), u(kv_heads) }, 0.0f, 1.6f });
                    list.push_back({ p + "attn_lambda.weight", { u(d), u(kv_heads) }, 0.0f, 1.6f });
                    list.push_back({ p + "attn_gate.weight", { u(d), u(signal * hd) }, 0.0f, 0.8f });
                    list.push_back({ p + "attn_output.weight", { u(signal * hd), u(d) } });
                    list.push_back({ p + "attn_q_norm.weight", { u(hd) }, 1.0f, 0.2f });
                    list.push_back({ p + "attn_k_norm.weight", { u(hd) }, 1.0f, 0.2f });
                    list.push_back({ p + "attn_softmax_scaler", { u(heads) }, 2.0f, 2.0f });
                }
                list.push_back({ p + "ffn_gate_inp.weight", { u(d), u(experts) }, 0.0f, 4.0f });
                list.push_back({ p + "exp_probs_b", { u(experts) }, 0.0f, 0.1f });
                list.push_back({ p + "ffn_latent_down.weight", { u(d), u(latent) }, 0.0f, 0.8f });
                list.push_back({ p + "ffn_latent_up.weight", { u(latent), u(d) } });
                if (compact_) list.back().type = type_bf16;
                list.push_back({ p + "ffn_up_exps.weight", { u(latent), u(hidden), u(experts) }, 0.0f, 0.8f });
                if (compact_) list.back().type = type_q8_0;
                list.push_back({ p + "ffn_down_exps.weight", { u(hidden), u(latent), u(experts) } });
                if (compact_) list.back().type = type_q8_0;
                list.push_back({ p + "ffn_up_shexp.weight", { u(d), u(shared) }, 0.0f, 0.8f });
                list.push_back({ p + "ffn_down_shexp.weight", { u(shared), u(d) } });
            }

            u32(0x46554747u);
            u32(3);
            field("tensor_count", 8);
            u64(list.size());
            field("kv_count", 8);
            const size_t kv_count_at = out_.bytes.size();
            u64(0);
            uint64_t kv = 0;
            kv_str("general.architecture", "olala"); ++kv;
            kv_str("general.name", "tiny hybrid"); ++kv;
            kv_u64("olala.block_count", layers); ++kv;
            kv_u64("olala.context_length", 4096); ++kv;
            kv_u64("olala.embedding_length", d); ++kv;
            kv_u64("olala.feed_forward_length", 0); ++kv;
            kv_u64("olala.attention.head_count", heads); ++kv;
            kv_u64("olala.attention.head_count_kv", kv_heads); ++kv;
            kv_u64("olala.attention.key_length", hd); ++kv;
            kv_u64("olala.attention.value_length", hd); ++kv;
            kv_f32("olala.attention.layer_norm_rms_epsilon", 1e-6f); ++kv;
            kv_u64("olala.attention.sliding_window", 2048); ++kv;
            kv_f32("olala.attn_logit_softcapping", 2.0f); ++kv;
            kv_u64("olala.expert_count", experts); ++kv;
            kv_u64("olala.expert_used_count", used); ++kv;
            kv_u64("olala.expert_feed_forward_length", hidden); ++kv;
            kv_u64("olala.expert_shared_feed_forward_length", shared); ++kv;
            kv_u64("olala.expert_shared_count", 1); ++kv;
            kv_f32("olala.expert_weights_scale", 2.45f); ++kv;
            kv_u64("olala.expert_gating_func", 2); ++kv;
            kv_u64("olala.moe_latent_size", latent); ++kv;
            kv_u64("olala.ssm.inner_size", ssm_heads * ssm_hd); ++kv;
            kv_u64("olala.ssm.state_size", state); ++kv;
            kv_u64("olala.ssm.group_count", 1); ++kv;
            kv_u64("olala.mamba_mimo_dim", rank); ++kv;
            kv_u64("olala.mamba_headdim", ssm_hd); ++kv;
            kv_u64("olala.num_signal_heads", signal); ++kv;
            kv_u64("olala.num_noise_heads", kv_heads); ++kv;
            kv_u64("olala.tpa_rank", tpa); ++kv;
            kv_u64("olala.num_rope_angles", angles); ++kv;
            kv_str("olala.layer_types", types); ++kv;
            kv_f32("olala.gate_bias", 1.15f); ++kv;
            kv_u64("olala.gate_attn", 1); ++kv;
            kv_u64("olala.geodesic_update", 1); ++kv;
            kv_u64("olala.final_norm", 0); ++kv;
            kv_str("tokenizer.ggml.model", "gpt2"); ++kv;
            kv_str("tokenizer.ggml.pre", "qwen2"); ++kv;
            kv_strings("tokenizer.ggml.tokens", tokens); ++kv;
            kv_ints("tokenizer.ggml.token_type", token_types); ++kv;
            kv_strings("tokenizer.ggml.merges", { "\xc4\xa0 t", "h e" }); ++kv;
            kv_u64("tokenizer.ggml.eos_token_id", 258); ++kv;
            kv_u64("tokenizer.ggml.add_bos_token", 0); ++kv;
            // The words of the template that tell the format and its capabilities: channels, effort, tools.
            kv_str("tokenizer.chat_template", "{%- if tools %}{%- endif %}Reasoning effort: {{ reasoning_effort }}"
                "{{- '<|im_start|>' + message.role + '<|channel_start|>' }}"); ++kv;
            for (size_t i = 0; i < 8; ++i) out_.bytes[kv_count_at + i] = static_cast<unsigned char>(kv >> (8 * i));
            write_tensors(list);
            return out_;
        }

        tiny_gguf build_qwen4()
        {
            return qwen4_part(0, 1);
        }

        std::vector<tiny_gguf> build_qwen4_parts()
        {
            std::vector<tiny_gguf> parts;
            for (int k = 0; k < 3; ++k) parts.push_back(qwen4_part(k, 3));
            return parts;
        }

    private:
        /*
            Part part of parts of the tiny Qwen4: with one part, the whole model; with three, the
            metadata alone, then the tensors of the first two layers, then the others.  The values
            of the tensors follow one sequence across the parts, so that the parts hold the values
            of the whole model.
        */
        tiny_gguf qwen4_part(int part, int parts)
        {
            out_ = tiny_gguf();
            const long d = 64, layers = 4, streams = 4, S = streams * d, rank = 16;
            const long heads = 4, kv_heads = 2, hd = 32, rope = 8;
            const long ih = 2, id = 16, budget = 16, group = 4;
            const long key_heads = 2, value_heads = 4, sd = 16, conv = 4;
            const long kd = key_heads * sd, vd = value_heads * sd, channels = 2 * kd + vd;
            const long experts = 8, used = 2, hidden = 32, shared = 64;
            const long ngram = 3, per_ngram = 2, ple_heads = (ngram - 1) * per_ngram, ple_dim = 16;
            const std::vector<uint64_t> sizes = { 97, 101, 103, 107 };
            const std::vector<uint64_t> offsets = { 0, 97, 198, 301 };
            const std::string types = "GAGA";
            std::vector<std::string> tokens;
            std::vector<int32_t> token_types;
            const long vocab = vocabulary(tokens, token_types, channel_tokens_);

            auto u = [](long v) { return static_cast<uint64_t>(v); };
            std::vector<tensor> list;
            auto add = [&](const std::string& name, const std::vector<uint64_t>& shape, float c, float sp, uint32_t t) {
                list.push_back({ name, shape, c, sp });
                list.back().type = t;
            };
            add("token_embd.weight", { u(d), u(vocab) }, 0.0f, 0.4f, type_f32);
            add("output.weight", { u(d), u(vocab) }, 0.0f, 2.0f, type_f32);
            add("output_hc_norm.weight", { u(S) }, 1.0f, 0.2f, type_f32);
            add("output_hc_down.weight", { u(S), u(rank) }, 0.0f, 0.4f, type_bf16);
            add("output_hc_up.weight", { u(rank), u(S) }, 0.0f, 0.4f, type_bf16);
            add("per_layer_token_embd.weight", { u(ple_dim), offsets.back() + sizes.back() }, 0.0f, 0.8f, type_bf16);
            for (long l = 0; l < layers; ++l)
            {
                const std::string p = "blk." + std::to_string(l) + ".";
                for (const char* k : { "attn", "ffn" })
                {
                    const bool second = std::string(k) == "ffn";
                    add(p + "hc_" + k + "_norm.weight", { u(S) }, 1.0f, 0.2f, type_f32);
                    add(p + "hc_" + k + "_down_inject.weight", { u(S), u(rank + streams) }, 0.0f, 0.4f,
                        second ? type_bf16 : type_q8_0);
                    add(p + "hc_" + k + "_up.weight", { u(rank), u(S) }, 0.0f, 0.4f, second ? type_bf16 : type_f32);
                }
                if (types[static_cast<size_t>(l)] == 'G')
                {
                    add(p + "attn_qkv_gate.weight", { u(d), u(channels + vd) }, 0.0f, 0.4f, type_q8_0);
                    add(p + "ssm_beta_alpha.weight", { u(d), u(2 * value_heads) }, 0.0f, 0.4f, type_bf16);
                    add(p + "ssm_conv1d.weight", { u(conv), u(channels) }, 0.0f, 0.8f, type_f32);
                    add(p + "ssm_a", { u(value_heads) }, -1.0f, 1.0f, type_f32);
                    add(p + "ssm_dt.bias", { u(value_heads) }, 0.5f, 1.0f, type_f32);
                    add(p + "ssm_norm.weight", { u(sd) }, 1.0f, 0.2f, type_f32);
                    add(p + "ssm_out.weight", { u(vd), u(d) }, 0.0f, 0.4f, type_q8_0);
                }
                else
                {
                    add(p + "attn_q.weight", { u(d), u(2 * heads * hd) }, 0.0f, 0.4f, type_q8_0);
                    add(p + "attn_k.weight", { u(d), u(kv_heads * hd) }, 0.0f, 0.4f, type_q8_0);
                    add(p + "attn_v.weight", { u(d), u(kv_heads * hd) }, 0.0f, 0.4f, type_q8_0);
                    add(p + "attn_output.weight", { u(heads * hd), u(d) }, 0.0f, 0.4f, type_q8_0);
                    add(p + "attn_q_norm.weight", { u(hd) }, 1.0f, 0.2f, type_f32);
                    add(p + "attn_k_norm.weight", { u(hd) }, 1.0f, 0.2f, type_f32);
                    add(p + "indexer.q_proj.weight", { u(d), u(ih * id) }, 0.0f, 0.8f, type_bf16);
                    add(p + "indexer.k_proj.weight", { u(d), u(id) }, 0.0f, 0.8f, type_bf16);
                    add(p + "indexer.q_norm.weight", { u(id) }, 1.0f, 0.2f, type_f32);
                    add(p + "indexer.k_norm.weight", { u(id) }, 1.0f, 0.2f, type_f32);
                }
                if (l == 1)
                {
                    add(p + "ple_key.weight", { u(ple_heads * ple_dim), u(S) }, 0.0f, 0.4f, type_q8_0);
                    add(p + "ple_value.weight", { u(ple_heads * ple_dim), u(d) }, 0.0f, 0.4f, type_q8_0);
                    add(p + "ple_norm_key.weight", { u(S) }, 1.0f, 0.2f, type_f32);
                    add(p + "ple_norm_query.weight", { u(S) }, 1.0f, 0.2f, type_f32);
                    add(p + "ple_norm_conv.weight", { u(S) }, 1.0f, 0.2f, type_f32);
                    add(p + "ple_conv1d.weight", { u(conv), u(S) }, 0.0f, 0.8f, type_bf16);
                }
                add(p + "ffn_gate_inp.weight", { u(d), u(experts) }, 0.0f, 4.0f, type_f32);
                add(p + "ffn_gate_exps.weight", { u(d), u(hidden), u(experts) }, 0.0f, 0.4f, type_q8_0);
                add(p + "ffn_up_exps.weight", { u(d), u(hidden), u(experts) }, 0.0f, 0.4f, type_q8_0);
                add(p + "ffn_down_exps.weight", { u(hidden), u(d), u(experts) }, 0.0f, 0.4f, type_q8_0);
                add(p + "ffn_gate_inp_shexp.weight", { u(d) }, 0.0f, 0.8f, type_f32);
                add(p + "ffn_gate_shexp.weight", { u(d), u(shared) }, 0.0f, 0.4f, type_q8_0);
                add(p + "ffn_up_shexp.weight", { u(d), u(shared) }, 0.0f, 0.4f, type_q8_0);
                add(p + "ffn_down_shexp.weight", { u(shared), u(d) }, 0.0f, 0.4f, type_q8_0);
            }
            // The tensors of the part: all of them, or none in the first of three, then the first two layers.
            const size_t first_others = static_cast<size_t>(std::find_if(list.begin(), list.end(),
                [](const tensor& t) { return t.name.compare(0, 6, "blk.2.") == 0; }) - list.begin());
            std::vector<tensor> mine;
            if (parts == 1) mine = list;
            else if (part == 1) mine.assign(list.begin(), list.begin() + static_cast<std::ptrdiff_t>(first_others));
            else if (part == 2) mine.assign(list.begin() + static_cast<std::ptrdiff_t>(first_others), list.end());

            u32(0x46554747u);
            u32(3);
            field("tensor_count", 8);
            u64(mine.size());
            field("kv_count", 8);
            const size_t kv_count_at = out_.bytes.size();
            u64(0);
            uint64_t kv = 0;
            if (part == 0)
            {
                const std::string a = "qwen4exp.";
                kv_str("general.architecture", "qwen4exp"); ++kv;
                kv_str("general.name", "tiny qwen4"); ++kv;
                kv_u64(a + "block_count", layers); ++kv;
                kv_u64(a + "context_length", 4096); ++kv;
                kv_u64(a + "embedding_length", d); ++kv;
                kv_u64(a + "attention.head_count", heads); ++kv;
                kv_u64(a + "attention.head_count_kv", kv_heads); ++kv;
                kv_u64(a + "attention.key_length", hd); ++kv;
                kv_u64(a + "attention.value_length", hd); ++kv;
                kv_f32(a + "attention.layer_norm_rms_epsilon", 1e-6f); ++kv;
                kv_f32(a + "rope.freq_base", 10000000.0f); ++kv;
                kv_u64(a + "rope.dimension_count", rope); ++kv;
                kv_ints(a + "rope.dimension_sections", { 2, 1, 1, 0 }); ++kv;
                kv_u64(a + "expert_count", experts); ++kv;
                kv_u64(a + "expert_used_count", used); ++kv;
                kv_u64(a + "expert_feed_forward_length", hidden); ++kv;
                kv_u64(a + "expert_shared_feed_forward_length", shared); ++kv;
                kv_u64(a + "ssm.conv_kernel", conv); ++kv;
                kv_u64(a + "ssm.state_size", sd); ++kv;
                kv_u64(a + "ssm.group_count", key_heads); ++kv;
                kv_u64(a + "ssm.time_step_rank", value_heads); ++kv;
                kv_u64(a + "ssm.inner_size", vd); ++kv;
                kv_bools(a + "attention.recurrent_layers", { true, false, true, false }); ++kv;
                kv_u64(a + "full_attention_interval", 2); ++kv;
                kv_u64(a + "hyper_connection.count", streams); ++kv;
                kv_u64(a + "hyper_connection.low_rank", rank); ++kv;
                kv_u64(a + "attention.indexer.head_count", ih); ++kv;
                kv_u64(a + "attention.indexer.key_length", id); ++kv;
                kv_u64(a + "attention.indexer.top_k", budget); ++kv;
                kv_ints(a + "attention.compress_ratios", { 0, static_cast<int32_t>(group), 0,
                    static_cast<int32_t>(group) }); ++kv;
                kv_ints(a + "ple.layers", { 1 }); ++kv;
                kv_u64(a + "ple.ngram_size", ngram); ++kv;
                kv_u64(a + "ple.heads_per_ngram", per_ngram); ++kv;
                kv_u64(a + "ple.conv_kernel", conv); ++kv;
                kv_u64(a + "ple.eos_token_id", 256); ++kv;
                kv_u64(a + "ple.image_token_id", 257); ++kv;
                kv_u64(a + "embedding_length_per_layer_input", ple_dim); ++kv;
                kv_u64s(a + "ple.layer_multipliers", { 23703573157769ull, 20109073645365ull, 8052911324071ull }); ++kv;
                kv_u64s(a + "ple.head_offsets", offsets); ++kv;
                kv_u64s(a + "ple.head_vocab_sizes", sizes); ++kv;
                kv_str("tokenizer.ggml.model", "gpt2"); ++kv;
                kv_str("tokenizer.ggml.pre", "qwen4"); ++kv;
                kv_strings("tokenizer.ggml.tokens", tokens); ++kv;
                kv_ints("tokenizer.ggml.token_type", token_types); ++kv;
                kv_strings("tokenizer.ggml.merges", { "\xc4\xa0 t", "h e" }); ++kv;
                kv_u64("tokenizer.ggml.eos_token_id", 258); ++kv;
                kv_u64("tokenizer.ggml.add_bos_token", 0); ++kv;
                // The words of the template that tell the format of Qwen4.
                kv_str("tokenizer.chat_template", "{%- set reasoning_effort = 'high' %}"
                    "{{- '<|im_start|>system\\nReasoning effort is set to ' + reasoning_effort + '.' }}"); ++kv;
            }
            if (parts > 1)
            {
                kv_u64("split.no", static_cast<uint64_t>(part)); ++kv;
                kv_u64("split.count", static_cast<uint64_t>(parts)); ++kv;
                kv_u64("split.tensors.count", list.size()); ++kv;
            }
            for (size_t i = 0; i < 8; ++i) out_.bytes[kv_count_at + i] = static_cast<unsigned char>(kv >> (8 * i));
            // The values of the second part continue the sequence of those of the first.
            uint32_t state = 12345;
            if (part == 2)
            {
                tiny_gguf kept = out_;
                std::vector<tensor> before(list.begin(), list.begin() + static_cast<std::ptrdiff_t>(first_others));
                out_ = tiny_gguf();
                write_tensors(before, state, true);
                out_ = kept;
            }
            write_tensors(mine, state, true);
            return out_;
        }

        long head_dim_ = 16;
        bool channel_tokens_ = false;
        bool biases_ = false;
        long experts_ = 0;
        long experts_used_ = 0;
        long latent_ = 16;
        bool compact_ = false;
        bool merged_ = false;

        // The types of the tensors, numbered as GGUF numbers them.
        static const uint32_t type_f32 = 0;
        static const uint32_t type_q8_0 = 8;
        static const uint32_t type_bf16 = 30;

        /*
            A tensor, in single precision unless its type says otherwise.  Its values are drawn
            around center, spread wide; without them, a vector holds ones (a norm) and the other
            tensors, biases included, values around zero.
        */
        struct tensor
        {
            tensor(const std::string& n, const std::vector<uint64_t>& shape, float c = 0.0f, float s = -1.0f)
                : name(n), dims(shape), center(c), spread(s) {}
            std::string name;
            std::vector<uint64_t> dims;
            float center;
            float spread;
            uint32_t type = 0;
        };

        // The bytes of n values of a tensor of the given type.
        static uint64_t value_bytes(uint32_t type, uint64_t n)
        {
            if (type == type_q8_0) return n / 32 * 34;
            if (type == type_bf16) return n * 2;
            return n * 4;
        }

        // The largest half precision value at or below a positive float, 0 below the normal halves.
        static uint16_t half_below(float f)
        {
            uint32_t bits;
            std::memcpy(&bits, &f, 4);
            const int exponent = static_cast<int>((bits >> 23) & 0xFF) - 127 + 15;
            if (exponent <= 0) return 0;
            if (exponent >= 31) return 0x7BFF;
            return static_cast<uint16_t>((static_cast<uint32_t>(exponent) << 10) | ((bits & 0x7FFFFFu) >> 13));
        }

        static float half_value(uint16_t h)
        {
            if (h == 0) return 0.0f;
            const uint32_t bits = ((static_cast<uint32_t>(h >> 10) - 15 + 127) << 23)
                | (static_cast<uint32_t>(h & 0x3FF) << 13);
            float f;
            std::memcpy(&f, &bits, 4);
            return f;
        }

        // Appends n values in the encoding of the type of their tensor.
        void write_values(uint32_t type, const std::vector<float>& values)
        {
            if (type == type_bf16)
            {
                for (float v : values)
                {
                    uint32_t bits;
                    std::memcpy(&bits, &v, 4);
                    out_.bytes.push_back(static_cast<unsigned char>((bits >> 16) & 0xFF));
                    out_.bytes.push_back(static_cast<unsigned char>(bits >> 24));
                }
                return;
            }
            if (type == type_q8_0)
            {
                // Groups of 32 values: a scale in half precision, then the values as multiples of it.
                for (size_t g = 0; g + 32 <= values.size(); g += 32)
                {
                    float largest = 0.0f;
                    for (size_t i = 0; i < 32; ++i)
                        largest = std::max(largest, values[g + i] < 0 ? -values[g + i] : values[g + i]);
                    // The next half above the scale, so that no value needs more than 127 steps.
                    uint16_t h = half_below(largest / 127.0f);
                    if (largest > 0.0f) ++h;
                    // The smallest normal half at least: the readers take the lower ones for subnormals.
                    if (largest > 0.0f && h < 0x0400) h = 0x0400;
                    const float scale = half_value(h);
                    out_.bytes.push_back(static_cast<unsigned char>(h & 0xFF));
                    out_.bytes.push_back(static_cast<unsigned char>(h >> 8));
                    for (size_t i = 0; i < 32; ++i)
                    {
                        const float steps = scale > 0.0f ? values[g + i] / scale : 0.0f;
                        const int q = static_cast<int>(steps < 0 ? steps - 0.5f : steps + 0.5f);
                        out_.bytes.push_back(static_cast<unsigned char>(static_cast<int8_t>(q)));
                    }
                }
                return;
            }
            for (float v : values)
            {
                unsigned char b[4];
                std::memcpy(b, &v, 4);
                out_.bytes.insert(out_.bytes.end(), b, b + 4);
            }
        }

        // The byte-level vocabulary with its control tokens, padded to a multiple of 32; returns its size.
        static long vocabulary(std::vector<std::string>& tokens, std::vector<int32_t>& types, bool channels)
        {
            tokens = byte_tokens();
            types.assign(tokens.size(), 1);
            const char* control[] = { "<|endoftext|>", "<|im_start|>", "<|im_end|>" };
            const char* user_defined[] = { "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
                "<think>", "</think>" };
            for (const char* t : control) { tokens.push_back(t); types.push_back(3); }
            for (const char* t : user_defined) { tokens.push_back(t); types.push_back(4); }
            if (channels)
                for (const char* t : { "<|channel_start|>", "<|channel_end|>", "<|content|>" })
                {
                    tokens.push_back(t);
                    types.push_back(3);
                }
            while (tokens.size() % 32 != 0)
            {
                tokens.push_back("[PAD" + std::to_string(tokens.size()) + "]");
                types.push_back(5);
            }
            return static_cast<long>(tokens.size());
        }

        // The descriptions of the tensors, which end the header, then their values.
        void write_tensors(const std::vector<tensor>& list)
        {
            uint32_t state = 12345;
            write_tensors(list, state, false);
        }

        /*
            The same with the values drawn from state on, which ends after the last of them, and with
            the end of the file aligned as llama.cpp aligns it when aligned is true.
        */
        void write_tensors(const std::vector<tensor>& list, uint32_t& state, bool aligned)
        {
            uint64_t offset = 0;
            std::vector<uint64_t> offsets;
            for (const auto& t : list)
            {
                str(t.name, "name " + t.name);
                field("ndim " + t.name, 4);
                u32(static_cast<uint32_t>(t.dims.size()));
                for (size_t k = 0; k < t.dims.size(); ++k)
                {
                    field("dim" + std::to_string(k) + " " + t.name, 8);
                    u64(t.dims[k]);
                }
                field("type " + t.name, 4);
                u32(t.type);
                field("offset " + t.name, 8);
                u64(offset);
                offsets.push_back(offset);
                uint64_t n = 1;
                for (uint64_t x : t.dims) n *= x;
                offset += (value_bytes(t.type, n) + 31) / 32 * 32;
            }
            while (out_.bytes.size() % 32 != 0) out_.bytes.push_back(0);
            out_.header_end = out_.bytes.size();
            for (size_t i = 0; i < list.size(); ++i)
            {
                while (out_.bytes.size() < out_.header_end + offsets[i]) out_.bytes.push_back(0);
                uint64_t n = 1;
                for (uint64_t x : list[i].dims) n *= x;
                // The vectors are norms, of ones, except the biases.
                const bool norm = list[i].dims.size() == 1 && list[i].name.find(".bias") == std::string::npos;
                const bool given = list[i].spread >= 0.0f;
                const float center = given ? list[i].center : norm ? 1.0f : 0.0f;
                const float spread = given ? list[i].spread : norm ? 0.0f : 0.4f;
                std::vector<float> values(static_cast<size_t>(n));
                for (uint64_t k = 0; k < n; ++k)
                {
                    state = state * 1664525u + 1013904223u;
                    values[static_cast<size_t>(k)] = center + (static_cast<float>(state >> 8) / 16777216.0f - 0.5f)
                        * spread;
                }
                write_values(list[i].type, values);
            }
            if (aligned)
                while (out_.bytes.size() % 32 != 0) out_.bytes.push_back(0);
        }


        static std::vector<std::string> byte_tokens()
        {
            // The printable bytes stand for themselves; the others take the code points
            // from 256 on, as in the byte-level vocabularies of GPT-2.
            std::vector<std::string> t(256);
            int extra = 0;
            for (int b = 0; b < 256; ++b)
            {
                const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
                const int cp = printable ? b : 256 + extra++;
                std::string s;
                if (cp < 0x80) s += static_cast<char>(cp);
                else
                {
                    s += static_cast<char>(0xC0 | (cp >> 6));
                    s += static_cast<char>(0x80 | (cp & 0x3F));
                }
                t[static_cast<size_t>(b)] = s;
            }
            return t;
        }

        void field(const std::string& label, size_t size)
        {
            gguf_field f;
            f.label = label;
            f.offset = out_.bytes.size();
            f.size = size;
            out_.fields.push_back(f);
        }
        void u32(uint32_t v)
        {
            for (int i = 0; i < 4; ++i) out_.bytes.push_back(static_cast<unsigned char>(v >> (8 * i)));
        }
        void u64(uint64_t v)
        {
            for (int i = 0; i < 8; ++i) out_.bytes.push_back(static_cast<unsigned char>(v >> (8 * i)));
        }
        void str(const std::string& s, const std::string& label)
        {
            field("length " + label, 8);
            u64(s.size());
            out_.bytes.insert(out_.bytes.end(), s.begin(), s.end());
        }
        void key(const std::string& k, uint32_t type)
        {
            str(k, "key " + k);
            field("vtype " + k, 4);
            u32(type);
        }
        void kv_u64(const std::string& k, uint64_t v)
        {
            key(k, 10);
            field("kv " + k, 8);
            u64(v);
        }
        void kv_u16(const std::string& k, uint16_t v)
        {
            key(k, 2);
            field("kv " + k, 2);
            out_.bytes.push_back(static_cast<unsigned char>(v & 0xFF));
            out_.bytes.push_back(static_cast<unsigned char>(v >> 8));
        }
        void kv_i32(const std::string& k, int32_t v)
        {
            key(k, 5);
            field("kv " + k, 4);
            u32(static_cast<uint32_t>(v));
        }
        void kv_f32(const std::string& k, float v)
        {
            key(k, 6);
            field("kv " + k, 4);
            uint32_t bits;
            std::memcpy(&bits, &v, 4);
            u32(bits);
        }
        void kv_str(const std::string& k, const std::string& v)
        {
            key(k, 8);
            str(v, "value " + k);
        }
        void kv_strings(const std::string& k, const std::vector<std::string>& v)
        {
            key(k, 9);
            field("element type " + k, 4);
            u32(8);
            field("count " + k, 8);
            u64(v.size());
            for (size_t i = 0; i < v.size(); ++i) str(v[i], k + "[" + std::to_string(i) + "]");
        }
        void kv_u64s(const std::string& k, const std::vector<uint64_t>& v)
        {
            key(k, 9);
            field("element type " + k, 4);
            u32(10);
            field("count " + k, 8);
            u64(v.size());
            for (uint64_t x : v) u64(x);
        }
        void kv_bools(const std::string& k, const std::vector<bool>& v)
        {
            key(k, 9);
            field("element type " + k, 4);
            u32(7);
            field("count " + k, 8);
            u64(v.size());
            for (bool x : v) out_.bytes.push_back(x ? 1 : 0);
        }
        void kv_ints(const std::string& k, const std::vector<int32_t>& v)
        {
            key(k, 9);
            field("element type " + k, 4);
            u32(5);
            field("count " + k, 8);
            u64(v.size());
            for (int32_t x : v) u32(static_cast<uint32_t>(x));
        }

        tiny_gguf out_;
    };

}

#endif // ALBIREO_TESTS_TINY_GGUF_H_
