// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

/*
    The forward pass of Qwen4 (model_config::qwen4()) on the processor, as member functions of
    cpu_runtime: the hyper-connections around each block, the gated delta nets, the attentions
    with their indexer, the per-layer embeddings of the n-grams and the shared expert beside
    the mixture of experts.  The numerical path follows the reference implementation of
    Qwen4-35B-A3B, with the weights as llama.cpp converts them: the weights of the norms that
    the reference stores as offsets from one include that one, the value heads of a gated delta
    net come in the order of their key heads repeated (value head j reads key head j modulo the
    key heads), and the projections of a gated delta net hold the queries, keys, values and
    output gates in one matrix, and the inputs of its decay and of its update rate in another.
*/

#include "cpu_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace albireo
{

    namespace
    {
        inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }
        inline float silu_f(float x) { return x / (1.0f + std::exp(-x)); }
        inline double softplus_d(double x) { return x > 20.0 ? x : std::log1p(std::exp(x)); }

        // y = x / rms(x) * w over each group of width values of a row of n values.
        void grouped_norm(const float* x, const float* w, float* y, long n, long width, float eps)
        {
            for (long g = 0; g < n; g += width)
            {
                const float ss = qk_dot_f32(x + g, x + g, width);
                const float s = 1.0f / std::sqrt(ss / static_cast<float>(width) + eps);
                for (long i = 0; i < width; ++i) y[g + i] = x[g + i] * s * w[g + i];
            }
        }
    }

    // Loading

    void cpu_runtime::load_qwen4_layer(const model_file& f, long i)
    {
        const std::string p = "blk." + std::to_string(i) + ".";
        layer& L = layers_[static_cast<size_t>(i)];
        const long d = cfg_.d_model;
        const long S = cfg_.stream_width();
        const long H = cfg_.hc_streams;
        const long rank = cfg_.hc_rank;
        if (kv_layers_.empty()) kv_layers_.assign(static_cast<size_t>(cfg_.n_layers), -1);
        state_offsets_.resize(static_cast<size_t>(cfg_.n_layers));
        state_offsets_[static_cast<size_t>(i)] = state_floats_;

        // The reads and writes of the hyper-connections around the mixer (0) and the experts (1).
        const char* names[2] = { "attn", "ffn" };
        for (int k = 0; k < 2; ++k)
        {
            const std::string h = p + "hc_" + names[k];
            L.hc_norm[k] = f.floats(h + "_norm.weight", static_cast<size_t>(S));
            L.hc_down[k] = f.matrix(h + "_down_inject.weight", rank + H, S);
            L.hc_up[k] = f.matrix(h + "_up.weight", S, rank);
        }

        if (cfg_.layer_types[static_cast<size_t>(i)] == 'G')
        {
            const long VH = cfg_.gdn_value_heads;
            const long D = cfg_.gdn_head_dim;
            const long vd = cfg_.gdn_value_dim();
            const long channels = 2 * cfg_.gdn_key_dim() + vd;
            // The rows of the queries, keys and values, then those of the output gates.
            L.gdn_in = f.matrix(p + "attn_qkv_gate.weight", channels + vd, d);
            // The rows of the update rates, then those of the decays.
            L.gdn_ba = f.matrix(p + "ssm_beta_alpha.weight", 2 * VH, d);
            L.gdn_conv = f.floats(p + "ssm_conv1d.weight", static_cast<size_t>(channels * cfg_.gdn_conv));
            L.gdn_a = f.floats(p + "ssm_a", static_cast<size_t>(VH));
            L.gdn_dt_bias = f.floats(p + "ssm_dt.bias", static_cast<size_t>(VH));
            L.gdn_norm = f.floats(p + "ssm_norm.weight", static_cast<size_t>(D));
            L.wo = f.matrix(p + "ssm_out.weight", d, vd);
            // The inputs of the convolution for the tokens before the next one, and the states of the value heads.
            state_floats_ += static_cast<size_t>((cfg_.gdn_conv - 1) * channels)
                + static_cast<size_t>(VH) * static_cast<size_t>(D) * static_cast<size_t>(D);
        }
        else
        {
            const long hd = cfg_.head_dim;
            const long qd = cfg_.q_dim();
            const long kvd = cfg_.kv_dim();
            // The queries and the output gates of each head follow one another.
            L.wq = f.matrix(p + "attn_q.weight", 2 * qd, d);
            L.wk = f.matrix(p + "attn_k.weight", kvd, d);
            L.wv = f.matrix(p + "attn_v.weight", kvd, d);
            L.wo = f.matrix(p + "attn_output.weight", d, qd);
            L.q_norm = f.floats(p + "attn_q_norm.weight", static_cast<size_t>(hd));
            L.k_norm = f.floats(p + "attn_k_norm.weight", static_cast<size_t>(hd));
            L.index_q = f.matrix(p + "indexer.q_proj.weight", cfg_.index_heads * cfg_.index_dim, d);
            L.index_k = f.matrix(p + "indexer.k_proj.weight", cfg_.index_dim, d);
            L.index_q_norm = f.floats(p + "indexer.q_norm.weight", static_cast<size_t>(cfg_.index_dim));
            L.index_k_norm = f.floats(p + "indexer.k_norm.weight", static_cast<size_t>(cfg_.index_dim));
            long used = 0;
            for (long v : kv_layers_) used += v >= 0 ? 1 : 0;
            kv_layers_[static_cast<size_t>(i)] = used;
            // The keys of the indexer of the group the sequence has not completed.
            state_floats_ += static_cast<size_t>(cfg_.index_group * cfg_.index_dim);
        }

        if (i == cfg_.ple_layer)
        {
            const long E = cfg_.ple_heads() * cfg_.ple_dim;
            L.ple_key = f.matrix(p + "ple_key.weight", S, E);
            L.ple_value = f.matrix(p + "ple_value.weight", d, E);
            L.ple_norm_key = f.floats(p + "ple_norm_key.weight", static_cast<size_t>(S));
            L.ple_norm_query = f.floats(p + "ple_norm_query.weight", static_cast<size_t>(S));
            L.ple_norm_conv = f.floats(p + "ple_norm_conv.weight", static_cast<size_t>(S));
            L.ple_conv = f.floats(p + "ple_conv1d.weight", static_cast<size_t>(S * cfg_.ple_conv));
            // The inputs of the dilated convolution for the tokens before the next one, then these tokens.
            ple_state_offset_ = state_floats_;
            state_floats_ += static_cast<size_t>((cfg_.ple_conv - 1) * cfg_.ple_ngram * S)
                + static_cast<size_t>(cfg_.ple_ngram - 1);
        }

        const long n_exp = cfg_.n_experts;
        const long df = cfg_.d_ffn_expert;
        const long ds = cfg_.d_ffn_shared;
        L.router = f.matrix(p + "ffn_gate_inp.weight", n_exp, d);
        for (long e = 0; e < n_exp; ++e)
        {
            L.e_gate.push_back(f.expert_matrix(p + "ffn_gate_exps.weight", df, d, e, n_exp));
            L.e_up.push_back(f.expert_matrix(p + "ffn_up_exps.weight", df, d, e, n_exp));
            L.e_down.push_back(f.expert_matrix(p + "ffn_down_exps.weight", d, df, e, n_exp));
        }
        L.shared_gate = f.matrix(p + "ffn_gate_shexp.weight", ds, d);
        L.shared_up = f.matrix(p + "ffn_up_shexp.weight", ds, d);
        L.shared_down = f.matrix(p + "ffn_down_shexp.weight", d, ds);
        L.shared_router = f.floats(p + "ffn_gate_inp_shexp.weight", static_cast<size_t>(d));

        if (i + 1 == cfg_.n_layers)
        {
            // The last read of the hyper-connections, and the table of the per-layer embeddings.
            out_hc_norm_ = f.floats("output_hc_norm.weight", static_cast<size_t>(S));
            out_hc_down_ = f.matrix("output_hc_down.weight", rank, S);
            out_hc_up_ = f.matrix("output_hc_up.weight", S, rank);
            if (cfg_.ple_layer >= 0)
            {
                const tensor_view* t = f.find("per_layer_token_embd.weight");
                if (!t || t->dims.size() != 2 || static_cast<long>(t->dims[0]) != cfg_.ple_dim)
                    throw std::runtime_error("the model lacks the table of its per-layer embeddings");
                const uint64_t rows = t->dims[1];
                for (long h = 0; h < cfg_.ple_heads(); ++h)
                    if (cfg_.ple_head_offsets[static_cast<size_t>(h)] + cfg_.ple_head_sizes[static_cast<size_t>(h)]
                        > rows)
                        throw std::runtime_error("the n-gram heads of the model reach beyond the table of its "
                            "per-layer embeddings");
                if (rows > static_cast<uint64_t>(0x7fffffff))
                    throw std::runtime_error("the table of the per-layer embeddings holds too many rows");
                ple_table_ = f.matrix("per_layer_token_embd.weight", static_cast<long>(rows), cfg_.ple_dim);
            }
        }
    }

    // Building blocks

    void cpu_runtime::rotate_heads(float* rows, long n_rows, long n_heads, long head_dim)
    {
        const long half = cfg_.rope_dims / 2;
        auto one = [&](long t) {
            const float* c = rope_cos_.data() + positions_[static_cast<size_t>(t)] * half;
            const float* s = rope_sin_.data() + positions_[static_cast<size_t>(t)] * half;
            for (long h = 0; h < n_heads; ++h)
            {
                // The halves of the rotated values of the head, as the reference rotates them.
                float* x = rows + (t * n_heads + h) * head_dim;
                for (long i = 0; i < half; ++i)
                {
                    const float x0 = x[i], x1 = x[i + half];
                    x[i] = x0 * c[i] - x1 * s[i];
                    x[i + half] = x0 * s[i] + x1 * c[i];
                }
            }
        };
        if (n_rows >= 16)
            pool_.parallel_for(n_rows, [&](long t, int) { one(t); });
        else
            for (long t = 0; t < n_rows; ++t) one(t);
    }

    void cpu_runtime::hyper_read(const float* rows, long n, const std::vector<float>& norm, const weight_matrix& down,
        const weight_matrix& up, bool inject, float* mixed)
    {
        const long d = cfg_.d_model;
        const long S = cfg_.stream_width();
        const long H = cfg_.hc_streams;
        const long rank = cfg_.hc_rank;
        const long width = down.rows;
        const float eps = static_cast<float>(cfg_.rms_eps);
        const float inv = 1.0f / static_cast<float>(H);
        hn_.resize(static_cast<size_t>(n * S));
        hlo_.resize(static_cast<size_t>(n * width));
        hmix_.resize(static_cast<size_t>(n * S));
        if (inject) inject_.resize(static_cast<size_t>(n * H));

        // Each copy of the stream normalized on its own.
        pool_.parallel_for(n, [&](long t, int) {
            grouped_norm(rows + t * S, norm.data(), hn_.data() + t * S, S, d, eps);
        });
        product(down, hn_.data(), n, S, hlo_.data(), width);
        for (long t = 0; t < n; ++t)
        {
            float* lo = hlo_.data() + t * width;
            for (long k = 0; k < rank; ++k) lo[k] = silu_f(lo[k] * inv);
            if (inject)
                for (long s = 0; s < H; ++s)
                    inject_[static_cast<size_t>(t * H + s)] = 2.0f * sigmoid_f(lo[rank + s] * inv);
        }
        product(up, hlo_.data(), n, width, hmix_.data(), S);
        // The mean of the copies, each weighted by the sigmoids of its mix.
        pool_.parallel_for(n, [&](long t, int) {
            const float* m = hmix_.data() + t * S;
            const float* x = hn_.data() + t * S;
            float* out = mixed + t * d;
            for (long i = 0; i < d; ++i) out[i] = 0.0f;
            for (long s = 0; s < H; ++s)
                for (long i = 0; i < d; ++i) out[i] += sigmoid_f(m[s * d + i]) * x[s * d + i];
            for (long i = 0; i < d; ++i) out[i] *= inv;
        });
    }

    void cpu_runtime::hyper_write(const float* y, long T)
    {
        const long d = cfg_.d_model;
        const long S = cfg_.stream_width();
        const long H = cfg_.hc_streams;
        pool_.parallel_for(T, [&](long t, int) {
            float* x = hx_.data() + t * S;
            const float* yt = y + t * d;
            for (long s = 0; s < H; ++s)
            {
                const float w = inject_[static_cast<size_t>(t * H + s)];
                for (long i = 0; i < d; ++i) x[s * d + i] += w * yt[i];
            }
        });
    }

    // Per-layer embeddings of the n-grams

    void cpu_runtime::ngram_embedding(const forward_batch& batch)
    {
        const layer& L = layers_[static_cast<size_t>(cfg_.ple_layer)];
        const long T = static_cast<long>(batch.tokens.size());
        const long d = cfg_.d_model;
        const long S = cfg_.stream_width();
        const long H = cfg_.hc_streams;
        const long n = cfg_.ple_ngram;
        const long per = cfg_.ple_heads_per_ngram;
        const long heads = cfg_.ple_heads();
        const long pd = cfg_.ple_dim;
        const long E = heads * pd;
        const long K = cfg_.ple_conv;
        const long dilation = n;
        const long kept = (K - 1) * dilation;
        const float eps = static_cast<float>(cfg_.rms_eps);

        // The rows of the table each token reads: its n-grams hashed into each head.
        std::vector<int64_t> ids(static_cast<size_t>(T * n));
        for (const auto& s : batch.segments)
        {
            float* state = recurrent_[static_cast<size_t>(s.sequence)].live.values.data() + ple_state_offset_
                + static_cast<size_t>(kept * S);
            // The tokens before the segment, the last one first; an empty sequence reads ends of text.
            std::vector<int64_t> before(static_cast<size_t>(n - 1));
            const bool fresh = sequences_[static_cast<size_t>(s.sequence)]->length == 0;
            for (long k = 0; k < n - 1; ++k)
                before[static_cast<size_t>(k)] = fresh ? cfg_.ple_eos : static_cast<int64_t>(state[n - 2 - k]);
            for (long j = 0; j < s.count; ++j)
            {
                const long t = s.start + j;
                int64_t* id = ids.data() + t * n;
                id[0] = batch.tokens[static_cast<size_t>(t)];
                // The tokens before an end of text read as ends of text.
                bool ended = false;
                for (long k = 1; k < n; ++k)
                {
                    const int64_t prev = before[static_cast<size_t>(k - 1)];
                    ended = ended || prev == cfg_.ple_eos;
                    id[k] = ended ? cfg_.ple_eos : prev;
                }
                for (long k = n - 2; k > 0; --k) before[static_cast<size_t>(k)] = before[static_cast<size_t>(k - 1)];
                before[0] = id[0];
            }
            // The tokens the next pass reads before its own, the oldest first.
            if (s.count > 0)
                for (long k = 0; k < n - 1; ++k) state[n - 2 - k] = static_cast<float>(before[static_cast<size_t>(k)]);
        }
        window_.resize(static_cast<size_t>(T * E));
        pool_.parallel_for(T, [&](long t, int) {
            const int64_t* id = ids.data() + t * n;
            for (long g = 2; g <= n; ++g)
            {
                uint64_t mixed = static_cast<uint64_t>(id[0]) * cfg_.ple_multipliers[0];
                for (long k = 1; k < g; ++k)
                    mixed ^= static_cast<uint64_t>(id[k]) * cfg_.ple_multipliers[static_cast<size_t>(k)];
                for (long h = (g - 2) * per; h < (g - 1) * per; ++h)
                {
                    const uint64_t row = mixed % cfg_.ple_head_sizes[static_cast<size_t>(h)]
                        + cfg_.ple_head_offsets[static_cast<size_t>(h)];
                    const uint8_t* src = ple_table_.data + static_cast<size_t>(row) * ple_table_.row_bytes;
                    qk_dequantize_row(ple_table_.type, src, window_.data() + t * E + h * pd, pd);
                }
            }
        });

        // The keys of the copies of the stream, the value they share, and their gates.
        aligned_floats& keys = hmix_;
        aligned_floats& queries = hn_;
        keys.resize(static_cast<size_t>(T * S));
        queries.resize(static_cast<size_t>(T * S));
        shared_y_.resize(static_cast<size_t>(T * d));
        product(L.ple_key, window_.data(), T, E, keys.data(), S);
        product(L.ple_value, window_.data(), T, E, shared_y_.data(), d);
        conv_.resize(static_cast<size_t>(T * S));
        const float root = std::sqrt(static_cast<float>(d));
        pool_.parallel_for(T, [&](long t, int) {
            float* k = keys.data() + t * S;
            float* q = queries.data() + t * S;
            grouped_norm(k, L.ple_norm_key.data(), k, S, d, eps);
            grouped_norm(hx_.data() + t * S, L.ple_norm_query.data(), q, S, d, eps);
            float* g = conv_.data() + t * S;
            const float* v = shared_y_.data() + t * d;
            for (long s = 0; s < H; ++s)
            {
                float gate = qk_dot_f32(k + s * d, q + s * d, d) / root;
                const float mag = std::sqrt(std::max(std::fabs(gate), 1e-6f));
                gate = gate > 0.0f ? mag : gate < 0.0f ? -mag : 0.0f;
                const float w = sigmoid_f(gate);
                for (long i = 0; i < d; ++i) g[s * d + i] = w * v[i];
            }
        });

        // The gated values, normalized, through the dilated convolution of each sequence.
        aligned_floats& normed = hlo_;
        normed.resize(static_cast<size_t>(T * S));
        pool_.parallel_for(T, [&](long t, int) {
            grouped_norm(conv_.data() + t * S, L.ple_norm_conv.data(), normed.data() + t * S, S, d, eps);
        });
        for (const auto& s : batch.segments)
        {
            if (s.count == 0) continue;
            float* history = recurrent_[static_cast<size_t>(s.sequence)].live.values.data() + ple_state_offset_;
            const long rows = kept + s.count;
            window_.resize(static_cast<size_t>(rows * S));
            std::copy(history, history + kept * S, window_.data());
            std::copy(normed.data() + s.start * S, normed.data() + (s.start + s.count) * S, window_.data() + kept * S);
            const long blocks = (S + 255) / 256;
            pool_.parallel_for(blocks, [&](long b, int) {
                const long c0 = b * 256;
                const long c1 = std::min(S, c0 + 256);
                for (long j = 0; j < s.count; ++j)
                {
                    float* x = hx_.data() + (s.start + j) * S;
                    const float* g = conv_.data() + (s.start + j) * S;
                    for (long c = c0; c < c1; ++c)
                    {
                        float acc = 0.0f;
                        for (long k = 0; k < K; ++k)
                            acc += L.ple_conv[static_cast<size_t>(c * K + k)]
                                * window_[static_cast<size_t>((j + k * dilation) * S + c)];
                        x[c] += g[c] + silu_f(acc);
                    }
                }
            });
            std::copy(window_.data() + s.count * S, window_.data() + rows * S, history);
        }
    }

    // Gated delta nets

    void cpu_runtime::gated_delta_net(long li, const forward_batch& batch)
    {
        const layer& L = layers_[static_cast<size_t>(li)];
        const long T = static_cast<long>(batch.tokens.size());
        const long d = cfg_.d_model;
        const long KH = cfg_.gdn_key_heads;
        const long VH = cfg_.gdn_value_heads;
        const long D = cfg_.gdn_head_dim;
        const long kd = cfg_.gdn_key_dim();
        const long vd = cfg_.gdn_value_dim();
        const long C = 2 * kd + vd;
        const long width = C + vd;
        const long K = cfg_.gdn_conv;
        const float eps = static_cast<float>(cfg_.rms_eps);
        const size_t offset = state_offsets_[static_cast<size_t>(li)];

        proj_.resize(static_cast<size_t>(T * width));
        product(L.gdn_in, u_.data(), T, d, proj_.data(), width);
        dyn_.resize(static_cast<size_t>(T * 2 * VH));
        product(L.gdn_ba, u_.data(), T, d, dyn_.data(), 2 * VH);

        // The causal convolution of the queries, keys and values of each sequence, then SiLU.
        conv_.resize(static_cast<size_t>(T * C));
        for (const auto& s : batch.segments)
        {
            if (s.count == 0) continue;
            float* history = recurrent_[static_cast<size_t>(s.sequence)].live.values.data() + offset;
            const long rows = K - 1 + s.count;
            window_.resize(static_cast<size_t>(rows * C));
            std::copy(history, history + (K - 1) * C, window_.data());
            for (long j = 0; j < s.count; ++j)
                std::copy(proj_.data() + (s.start + j) * width, proj_.data() + (s.start + j) * width + C,
                    window_.data() + (K - 1 + j) * C);
            const long blocks = (C + 255) / 256;
            pool_.parallel_for(blocks, [&](long b, int) {
                const long c0 = b * 256;
                const long c1 = std::min(C, c0 + 256);
                for (long j = 0; j < s.count; ++j)
                {
                    float* out = conv_.data() + (s.start + j) * C;
                    for (long c = c0; c < c1; ++c)
                    {
                        float acc = 0.0f;
                        for (long k = 0; k < K; ++k)
                            acc += L.gdn_conv[static_cast<size_t>(c * K + k)]
                                * window_[static_cast<size_t>((j + k) * C + c)];
                        out[c] = silu_f(acc);
                    }
                }
            });
            std::copy(window_.data() + s.count * C, window_.data() + rows * C, history);
        }

        // The queries and keys of each key head on the unit sphere, the queries scaled by the root of their width.
        const float q_scale = 1.0f / std::sqrt(static_cast<float>(D));
        pool_.parallel_for(T, [&](long t, int) {
            float* row = conv_.data() + t * C;
            for (long h = 0; h < KH; ++h)
            {
                float* q = row + h * D;
                float* k = row + kd + h * D;
                qk_scale(q, q_scale / std::sqrt(qk_dot_f32(q, q, D) + 1e-6f), D);
                qk_scale(k, 1.0f / std::sqrt(qk_dot_f32(k, k, D) + 1e-6f), D);
            }
        });

        /*
            The delta rule of each value head, token after token: the state decays, the value the
            state gives for the key is replaced by the value of the token at the update rate, and
            the query reads the state.  The state of a head holds D rows of D values, the row of
            each dimension of the keys.
        */
        ctx_.resize(static_cast<size_t>(T * vd));
        const long segments = static_cast<long>(batch.segments.size());
        pool_.parallel_for(segments * VH, [&](long item, int thread) {
            const auto& s = batch.segments[static_cast<size_t>(item / VH)];
            const long h = item % VH;
            if (s.count == 0) return;
            float* state = recurrent_[static_cast<size_t>(s.sequence)].live.values.data() + offset
                + static_cast<size_t>((K - 1) * C) + static_cast<size_t>(h) * static_cast<size_t>(D * D);
            float* memory = gdn_work_[static_cast<size_t>(thread)].data();
            float* delta = memory + D;
            const long kh = h % KH;
            const double A = L.gdn_a[static_cast<size_t>(h)];
            const double bias = L.gdn_dt_bias[static_cast<size_t>(h)];
            for (long j = 0; j < s.count; ++j)
            {
                const long t = s.start + j;
                const float* row = conv_.data() + t * C;
                const float* q = row + kh * D;
                const float* k = row + kd + kh * D;
                const float* v = row + 2 * kd + h * D;
                const float* ba = dyn_.data() + t * 2 * VH;
                const float beta = sigmoid_f(ba[h]);
                const float decay = static_cast<float>(std::exp(A * softplus_d(ba[VH + h] + bias)));
                for (long e = 0; e < D; ++e) memory[e] = 0.0f;
                for (long i = 0; i < D; ++i)
                {
                    float* si = state + i * D;
                    const float ki = k[i];
                    for (long e = 0; e < D; ++e)
                    {
                        si[e] *= decay;
                        memory[e] += si[e] * ki;
                    }
                }
                for (long e = 0; e < D; ++e) delta[e] = (v[e] - memory[e]) * beta;
                float* o = ctx_.data() + t * vd + h * D;
                for (long e = 0; e < D; ++e) o[e] = 0.0f;
                for (long i = 0; i < D; ++i)
                {
                    float* si = state + i * D;
                    const float ki = k[i];
                    const float qi = q[i];
                    for (long e = 0; e < D; ++e)
                    {
                        si[e] += ki * delta[e];
                        o[e] += si[e] * qi;
                    }
                }
            }
        });

        // The output of each value head normalized, gated by the sigmoids of its gate, then projected.
        pool_.parallel_for(T, [&](long t, int) {
            const float* z = proj_.data() + t * width + C;
            for (long h = 0; h < VH; ++h)
            {
                float* o = ctx_.data() + t * vd + h * D;
                const float scale = 1.0f / std::sqrt(qk_dot_f32(o, o, D) / static_cast<float>(D) + eps);
                for (long e = 0; e < D; ++e)
                    o[e] = o[e] * scale * L.gdn_norm[static_cast<size_t>(e)] * sigmoid_f(z[h * D + e]);
            }
        });
        tmp_.resize(static_cast<size_t>(T * d));
        product(L.wo, ctx_.data(), T, vd, tmp_.data(), d);
    }

    // Attention with an indexer

    void cpu_runtime::indexed_attention(long li, const forward_batch& batch)
    {
        const layer& L = layers_[static_cast<size_t>(li)];
        const long T = static_cast<long>(batch.tokens.size());
        const long d = cfg_.d_model;
        const long hd = cfg_.head_dim;
        const long NH = cfg_.n_heads;
        const long KVH = cfg_.n_kv_heads;
        const long qd = cfg_.q_dim();
        const long kvd = cfg_.kv_dim();
        const long IH = cfg_.index_heads;
        const long ID = cfg_.index_dim;
        const long G = cfg_.index_group;
        const float eps = static_cast<float>(cfg_.rms_eps);
        const long a = kv_layers_[static_cast<size_t>(li)];

        proj_.resize(static_cast<size_t>(T * 2 * qd));
        product(L.wq, u_.data(), T, d, proj_.data(), 2 * qd);
        k_.resize(static_cast<size_t>(T * kvd));
        product(L.wk, u_.data(), T, d, k_.data(), kvd);
        v_.resize(static_cast<size_t>(T * kvd));
        product(L.wv, u_.data(), T, d, v_.data(), kvd);
        index_q_.resize(static_cast<size_t>(T * IH * ID));
        product(L.index_q, u_.data(), T, d, index_q_.data(), IH * ID);
        index_k_.resize(static_cast<size_t>(T * ID));
        product(L.index_k, u_.data(), T, d, index_k_.data(), ID);

        // The queries and the output gates of each head, which follow one another in the projection.
        q_.resize(static_cast<size_t>(T * qd));
        gate_.resize(static_cast<size_t>(T * qd));
        for (long t = 0; t < T; ++t)
            for (long h = 0; h < NH; ++h)
            {
                const float* src = proj_.data() + t * 2 * qd + h * 2 * hd;
                std::copy(src, src + hd, q_.data() + t * qd + h * hd);
                std::copy(src + hd, src + 2 * hd, gate_.data() + t * qd + h * hd);
            }
        rms_norm_rows(q_.data(), L.q_norm.data(), q_.data(), T * NH, hd, eps);
        rms_norm_rows(k_.data(), L.k_norm.data(), k_.data(), T * KVH, hd, eps);
        rotate_heads(q_.data(), T, NH, hd);
        rotate_heads(k_.data(), T, KVH, hd);
        store_keys_values(a, batch);

        // The queries of the indexer, and the groups of its keys the tokens of the pass complete.
        rms_norm_rows(index_q_.data(), L.index_q_norm.data(), index_q_.data(), T * IH, ID, eps);
        rotate_heads(index_q_.data(), T, IH, ID);
        const size_t offset = state_offsets_[static_cast<size_t>(li)];
        const long half = cfg_.rope_dims / 2;
        for (const auto& s : batch.segments)
        {
            recurrent_sequence& r = recurrent_[static_cast<size_t>(s.sequence)];
            float* tail = r.live.values.data() + offset;
            std::vector<float>& groups = r.groups[static_cast<size_t>(a)];
            for (long j = 0; j < s.count; ++j)
            {
                const long t = s.start + j;
                const long p = positions_[static_cast<size_t>(t)];
                std::copy(index_k_.data() + t * ID, index_k_.data() + (t + 1) * ID, tail + (p % G) * ID);
                if (p % G != G - 1) continue;
                // The mean of the keys of the group, normalized, rotated at the first position of the group.
                if (static_cast<long>(groups.size()) != p / G * ID)
                    throw std::logic_error("cpu_runtime: the groups of an indexer do not follow its sequence");
                groups.resize(groups.size() + static_cast<size_t>(ID));
                float* key = groups.data() + groups.size() - static_cast<size_t>(ID);
                for (long e = 0; e < ID; ++e)
                {
                    float sum = 0.0f;
                    for (long m = 0; m < G; ++m) sum += tail[m * ID + e];
                    key[e] = sum / static_cast<float>(G);
                }
                rms_norm_rows(key, L.index_k_norm.data(), key, 1, ID, eps);
                const long first = p - G + 1;
                const float* c = rope_cos_.data() + first * half;
                const float* sn = rope_sin_.data() + first * half;
                for (long i = 0; i < half; ++i)
                {
                    const float x0 = key[i], x1 = key[i + half];
                    key[i] = x0 * c[i] - x1 * sn[i];
                    key[i + half] = x0 * sn[i] + x1 * c[i];
                }
            }
        }

        // The tokens that read every position before them, and those that read the groups their indexer selects.
        ctx_.resize(static_cast<size_t>(T * qd));
        const long last_dense = cfg_.index_budget + G - 2;
        dense_batch_.tokens = batch.tokens;
        dense_batch_.segments = batch.segments;
        sparse_tokens_.clear();
        bool dense = false;
        for (auto& s : dense_batch_.segments)
        {
            long n = 0;
            while (n < s.count && positions_[static_cast<size_t>(s.start + n)] <= last_dense) ++n;
            for (long j = n; j < s.count; ++j) sparse_tokens_.push_back(s.start + j);
            s.count = n;
            dense = dense || n > 0;
        }
        if (dense) attention(a, dense_batch_, positions_);
        if (!sparse_tokens_.empty()) sparse_attention(li, batch);

        // The output of each head gated by the sigmoids of its gate, then projected.
        pool_.parallel_for(T, [&](long t, int) {
            float* o = ctx_.data() + t * qd;
            const float* g = gate_.data() + t * qd;
            for (long e = 0; e < qd; ++e) o[e] *= sigmoid_f(g[e]);
        });
        tmp_.resize(static_cast<size_t>(T * d));
        product(L.wo, ctx_.data(), T, qd, tmp_.data(), d);
    }

    void cpu_runtime::sparse_attention(long li, const forward_batch& batch)
    {
        const long hd = cfg_.head_dim;
        const long KVH = cfg_.n_kv_heads;
        const long qd = cfg_.q_dim();
        const long rep = cfg_.n_heads / KVH;
        const long IH = cfg_.index_heads;
        const long ID = cfg_.index_dim;
        const long G = cfg_.index_group;
        const long chosen = cfg_.index_budget / G;
        const long B = kv_.block_positions();
        const long scales_per_row = hd / kv_q8_group;
        const long a = kv_layers_[static_cast<size_t>(li)];
        const float scale = cfg_.attention_scale > 0.0
            ? static_cast<float>(cfg_.attention_scale)
            : 1.0f / std::sqrt(static_cast<float>(hd));
        const float score_scale = 1.0f / std::sqrt(static_cast<float>(ID));
        const long n = static_cast<long>(sparse_tokens_.size());
        token_sequences_.resize(batch.tokens.size());
        for (const auto& s : batch.segments)
            for (long j = 0; j < s.count; ++j) token_sequences_[static_cast<size_t>(s.start + j)] = s.sequence;
        for (long t : sparse_tokens_)
        {
            const recurrent_sequence& r = recurrent_[static_cast<size_t>(token_sequences_[static_cast<size_t>(t)])];
            const long complete = (positions_[static_cast<size_t>(t)] + 1) / G;
            if (static_cast<long>(r.groups[static_cast<size_t>(a)].size()) < complete * ID)
                throw std::logic_error("cpu_runtime: an indexer lacks the groups of its sequence");
        }

        /*
            The groups each token selects: the complete groups before it with the best scores, the sum
            over the heads of the indexer of the positive parts of the products of its queries with the
            compressed keys, ties going to the earlier group; then in the order of the positions.
        */
        if (static_cast<long>(selected_groups_.size()) < n) selected_groups_.resize(static_cast<size_t>(n));
        pool_.parallel_for(n, [&](long i, int) {
            const long t = sparse_tokens_[static_cast<size_t>(i)];
            const long p = positions_[static_cast<size_t>(t)];
            const std::vector<float>& groups = recurrent_[static_cast<size_t>(token_sequences_[static_cast<size_t>(t)])]
                .groups[static_cast<size_t>(a)];
            const long nb = (p + 1) / G;
            std::vector<float> scores(static_cast<size_t>(nb));
            const float* q = index_q_.data() + t * IH * ID;
            for (long b = 0; b < nb; ++b)
            {
                float sum = 0.0f;
                for (long h = 0; h < IH; ++h) sum += std::max(0.0f, qk_dot_f32(q + h * ID, groups.data() + b * ID, ID));
                scores[static_cast<size_t>(b)] = sum * score_scale;
            }
            std::vector<long>& picked = selected_groups_[static_cast<size_t>(i)];
            picked.resize(static_cast<size_t>(nb));
            for (long b = 0; b < nb; ++b) picked[static_cast<size_t>(b)] = b;
            const long k = std::min(chosen, nb);
            auto better = [&](long x, long y) {
                const float sx = scores[static_cast<size_t>(x)], sy = scores[static_cast<size_t>(y)];
                return sx > sy || (sx == sy && x < y);
            };
            if (k < nb) std::nth_element(picked.begin(), picked.begin() + k, picked.end(), better);
            picked.resize(static_cast<size_t>(k));
            std::sort(picked.begin(), picked.end());
        });

        // The attention of each token and key/value head over its runs of positions.
        pool_.parallel_for(n * KVH, [&](long item, int thread) {
            const long i = item / KVH;
            const long kvh = item % KVH;
            const long t = sparse_tokens_[static_cast<size_t>(i)];
            const long p = positions_[static_cast<size_t>(t)];
            const int sequence = token_sequences_[static_cast<size_t>(t)];
            const kv_sequence& seq = *sequences_[static_cast<size_t>(sequence)];
            kv_pool& kv = pool_of(sequence);
            const bool q8 = kv.format() == kv_format::q8;
            attention_work& w = attention_work_[static_cast<size_t>(thread)];
            const long h0 = kvh * rep;
            for (long r = 0; r < rep; ++r)
            {
                const float* src = q_.data() + t * qd + (h0 + r) * hd;
                float* dst = w.q.data() + r * hd;
                for (long e = 0; e < hd; ++e) dst[e] = src[e] * scale;
                if (q8) qk_rotate_row(dst, hd);
            }
            std::fill(w.o.begin(), w.o.begin() + rep * hd, 0.0f);
            std::fill(w.max.begin(), w.max.begin() + rep, -INFINITY);
            std::fill(w.sum.begin(), w.sum.begin() + rep, 0.0f);

            // The positions [first, first + m) of one block.
            auto read = [&](long first_position, long m) {
                const int block = seq.blocks[static_cast<size_t>(first_position / B)];
                const long first = first_position % B;
                if (q8)
                    qk_attention_scores_q8(w.q.data(), rep,
                        reinterpret_cast<const int8_t*>(kv.keys(block, a, kvh)) + first * hd,
                        kv.key_scales(block, a, kvh) + first * scales_per_row, m, hd, w.s.data(), B, w.scratch.data());
                else
                    qk_attention_scores(w.q.data(), rep,
                        reinterpret_cast<const uint16_t*>(kv.keys(block, a, kvh)) + first * hd, m, hd,
                        w.s.data(), B, w.scratch.data());
                for (long r = 0; r < rep; ++r)
                {
                    float* sr = w.s.data() + r * B;
                    const float old = w.max[static_cast<size_t>(r)];
                    const float mx = std::max(old, qk_max(sr, m));
                    const float added = qk_exp_shift_sum(sr, mx, m);
                    if (mx != old && w.sum[static_cast<size_t>(r)] > 0.0f)
                    {
                        const float shrink = std::exp(old - mx);
                        w.sum[static_cast<size_t>(r)] *= shrink;
                        qk_scale(w.o.data() + r * hd, shrink, hd);
                    }
                    w.max[static_cast<size_t>(r)] = mx;
                    w.sum[static_cast<size_t>(r)] += added;
                }
                if (q8)
                    qk_attention_values_q8(w.s.data(), B, rep,
                        reinterpret_cast<const int8_t*>(kv.values(block, a, kvh)) + first * hd,
                        kv.value_scales(block, a, kvh) + first * scales_per_row, m, hd, w.o.data(), w.scratch.data());
                else
                    qk_attention_values(w.s.data(), B, rep,
                        reinterpret_cast<const uint16_t*>(kv.values(block, a, kvh)) + first * hd, m, hd,
                        w.o.data(), w.scratch.data());
            };
            // A run of consecutive positions, block after block.
            auto run = [&](long begin, long end) {
                while (begin < end)
                {
                    const long m = std::min(end - begin, B - begin % B);
                    read(begin, m);
                    begin += m;
                }
            };
            const std::vector<long>& picked = selected_groups_[static_cast<size_t>(i)];
            long begin = -1, end = -1;
            for (long b : picked)
            {
                if (b * G == end)
                {
                    end += G;
                    continue;
                }
                if (begin >= 0) run(begin, end);
                begin = b * G;
                end = begin + G;
            }
            if (begin >= 0) run(begin, end);
            // The group the sequence has not completed, up to the token.
            const long tail = (p + 1) / G * G;
            if (tail <= p) run(tail, p + 1);

            for (long r = 0; r < rep; ++r)
            {
                const float inv = 1.0f / w.sum[static_cast<size_t>(r)];
                const float* src = w.o.data() + r * hd;
                float* dst = ctx_.data() + t * qd + (h0 + r) * hd;
                for (long e = 0; e < hd; ++e) dst[e] = src[e] * inv;
            }
        });
    }

    // Shared expert

    void cpu_runtime::shared_expert(const layer& L, long T)
    {
        const long d = cfg_.d_model;
        const long ds = cfg_.d_ffn_shared;
        gate_.resize(static_cast<size_t>(T * ds));
        up_.resize(static_cast<size_t>(T * ds));
        shared_y_.resize(static_cast<size_t>(T * d));
        product(L.shared_gate, xn_.data(), T, d, gate_.data(), ds);
        product(L.shared_up, xn_.data(), T, d, up_.data(), ds);
        qk_silu_mul(gate_.data(), up_.data(), T * ds);
        product(L.shared_down, gate_.data(), T, ds, shared_y_.data(), d);
        pool_.parallel_for(T, [&](long t, int) {
            const float w = sigmoid_f(qk_dot_f32(L.shared_router.data(), xn_.data() + t * d, d));
            const float* y = shared_y_.data() + t * d;
            float* out = tmp_.data() + t * d;
            for (long i = 0; i < d; ++i) out[i] += w * y[i];
        });
    }

    // The forward pass

    void cpu_runtime::run_qwen4(const forward_batch& batch, std::vector<float>& logits)
    {
        const long T = static_cast<long>(batch.tokens.size());
        if (T == 0) { logits.clear(); return; }
        if (!batch.positions.empty() || !batch.embedding_rows.empty())
            throw std::runtime_error("cpu_runtime: this model reads tokens of text only");
        const long d = cfg_.d_model;
        const long S = cfg_.stream_width();
        const long B = kv_.block_positions();
        if (scratch_.empty()) scratch_.resize(1);

        // Positions of the tokens, which continue their sequences and the states of their layers.
        positions_.assign(static_cast<size_t>(T), 0);
        long span = 0;
        for (const auto& s : batch.segments)
        {
            kv_sequence& seq = *sequences_.at(static_cast<size_t>(s.sequence));
            if (static_cast<long>(seq.blocks.size()) * B < seq.length + s.count)
                throw std::runtime_error("cpu_runtime: sequence storage was not reserved");
            if (s.count > 0 && pool_of(s.sequence).shared(seq.blocks[static_cast<size_t>(seq.length / B)]))
                throw std::runtime_error("cpu_runtime: a sequence would write in a block other sequences hold");
            const recurrent_sequence& r = recurrent_.at(static_cast<size_t>(s.sequence));
            if (r.live.length != seq.length)
                throw std::logic_error("cpu_runtime: the states of a sequence stand at another length than its keys");
            for (long j = 0; j < s.count; ++j) positions_[static_cast<size_t>(s.start + j)] = seq.length + j;
            span = std::max(span, seq.length + s.count);
        }
        ensure_rope(span);

        // The embeddings, copied into each copy of the residual stream.
        hx_.resize(static_cast<size_t>(T * S));
        for (long t = 0; t < T; ++t)
        {
            const int id = batch.tokens[static_cast<size_t>(t)];
            if (id < 0 || id >= cfg_.vocab) throw std::runtime_error("token identifier out of range");
            float* x = hx_.data() + t * S;
            const uint8_t* row = token_embd_.data + static_cast<size_t>(id) * token_embd_.row_bytes;
            qk_dequantize_row(token_embd_.type, row, x, d);
            for (long s = 1; s < cfg_.hc_streams; ++s) std::copy(x, x + d, x + s * d);
        }

        u_.resize(static_cast<size_t>(T * d));
        xn_.resize(static_cast<size_t>(T * d));
        for (long li = 0; li < cfg_.n_layers; ++li)
        {
            const layer& L = layers_[static_cast<size_t>(li)];
            if (li == cfg_.ple_layer) ngram_embedding(batch);
            hyper_read(hx_.data(), T, L.hc_norm[0], L.hc_down[0], L.hc_up[0], true, u_.data());
            if (cfg_.layer_types[static_cast<size_t>(li)] == 'G') gated_delta_net(li, batch);
            else indexed_attention(li, batch);
            hyper_write(tmp_.data(), T);
            hyper_read(hx_.data(), T, L.hc_norm[1], L.hc_down[1], L.hc_up[1], true, xn_.data());
            moe_ffn(L, T);
            shared_expert(L, T);
            hyper_write(tmp_.data(), T);
        }

        for (const auto& s : batch.segments)
        {
            sequences_[static_cast<size_t>(s.sequence)]->length += s.count;
            recurrent_sequence& r = recurrent_[static_cast<size_t>(s.sequence)];
            const long start = r.live.length;
            r.live.length += s.count;
            if (s.count < 2 && !s.prompt)
            {
                // A generated token: the next prompt saves states of its own.
                r.reading = -1;
                r.own = false;
                continue;
            }
            // A pass of the prompt the pass before was reading, or the first one of another prompt.
            if (r.reading != start) r.own = false;
            r.reading = r.live.length;
            // A lone token saves no state: the one of the chunk before it stays that of its prompt.
            if (s.count < 2) continue;
            // The end of a chunk of a prompt: its state replaces the one of the chunk before it.
            if (r.own && !r.saved.empty()) r.saved.pop_back();
            else if (r.saved.size() >= saved_states) r.saved.erase(r.saved.begin());
            r.saved.push_back(r.live);
            r.own = true;
        }

        // The last read of the hyper-connections gives the hidden states of the requested rows.
        const long R = static_cast<long>(batch.logit_rows.size());
        window_.resize(static_cast<size_t>(R * S));
        for (long r = 0; r < R; ++r)
        {
            const float* x = hx_.data() + batch.logit_rows[static_cast<size_t>(r)] * S;
            std::copy(x, x + S, window_.data() + r * S);
        }
        hidden_out_.resize(static_cast<size_t>(R * d));
        if (R > 0) hyper_read(window_.data(), R, out_hc_norm_, out_hc_down_, out_hc_up_, false, hidden_out_.data());
        if (batch.hidden_only)
        {
            logits.clear();
            return;
        }
        logits.resize(static_cast<size_t>(R) * static_cast<size_t>(cfg_.vocab));
        if (R > 0) product(output_, hidden_out_.data(), R, d, logits.data(), cfg_.vocab);
    }

}
