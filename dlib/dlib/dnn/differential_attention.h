// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef DLIB_DNN_DIFFERENTIAL_ATTENTION_H_
#define DLIB_DNN_DIFFERENTIAL_ATTENTION_H_

#include "differential_attention_abstract.h"
#include "network_context.h"
#include "layers.h"
#include "utilities.h"
#include "../cuda/tensor_tools.h"
#include "../rand.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace dlib
{

// ----------------------------------------------------------------------------------------

    template <
        long EMBEDDING_DIM_,
        long NUM_HEADS_,
        long NUM_KV_HEADS_,
        long HEAD_DIM_,
        long TPA_RANK_
        >
    class differential_attention_
    {
    public:
        static constexpr long EMBEDDING_DIM = EMBEDDING_DIM_;
        static constexpr long NUM_HEADS = NUM_HEADS_;
        static constexpr long NUM_KV_HEADS = NUM_KV_HEADS_;
        static constexpr long HEAD_DIM = HEAD_DIM_;
        static constexpr long TPA_RANK = TPA_RANK_;
        // The heads that read one key and value head: the signal heads, then the noise head.
        static constexpr long GROUP = NUM_HEADS_ / NUM_KV_HEADS_;
        static constexpr long SIGNAL_HEADS = NUM_KV_HEADS_ * (NUM_HEADS_ / NUM_KV_HEADS_ - 1);
        static constexpr long Q_DIM = NUM_HEADS_ * HEAD_DIM_;
        static constexpr long KV_DIM = NUM_KV_HEADS_ * HEAD_DIM_;
        static constexpr long OUT_DIM = SIGNAL_HEADS * HEAD_DIM_;

        static_assert(EMBEDDING_DIM_ > 0 && HEAD_DIM_ > 0 && TPA_RANK_ > 0, "invalid sizes of the attention");
        static_assert(NUM_KV_HEADS_ > 0 && NUM_HEADS_ % NUM_KV_HEADS_ == 0,
            "NUM_HEADS must be a multiple of NUM_KV_HEADS");
        static_assert(NUM_HEADS_ / NUM_KV_HEADS_ >= 2, "a group holds a noise head and at least one signal head");

        differential_attention_(
        ) :
            learning_rate_multiplier(1),
            weight_decay_multiplier(1),
            eps(1e-6),
            attention_scale(1.0f / std::sqrt(static_cast<float>(HEAD_DIM_))),
            softcap(0),
            window(0),
            gate_bias(0)
        {
        }

        double get_learning_rate_multiplier() const { return learning_rate_multiplier; }
        double get_weight_decay_multiplier() const { return weight_decay_multiplier; }
        void set_learning_rate_multiplier(double val) { learning_rate_multiplier = val; }
        void set_weight_decay_multiplier(double val) { weight_decay_multiplier = val; }

        double get_eps() const { return eps; }
        void set_eps(double val)
        {
            DLIB_CASSERT(val > 0);
            eps = val;
        }
        float get_attention_scale() const { return attention_scale; }
        void set_attention_scale(float val) { attention_scale = val; }
        float get_softcap() const { return softcap; }
        void set_softcap(float val)
        {
            DLIB_CASSERT(val >= 0);
            softcap = val;
        }
        long get_window() const { return window; }
        void set_window(long val)
        {
            DLIB_CASSERT(val >= 0);
            window = val;
        }
        float get_gate_bias() const { return gate_bias; }
        void set_gate_bias(float val) { gate_bias = val; }

        // Where the blocks lie in the parameters, for the loaders of trained weights.
        static constexpr size_t wq_offset() { return 0; }
        static constexpr size_t wa_k_offset() { return wq_offset() + static_cast<size_t>(EMBEDDING_DIM_ * Q_DIM); }
        static constexpr size_t wb_k_offset()
        {
            return wa_k_offset() + static_cast<size_t>(EMBEDDING_DIM_ * NUM_KV_HEADS_ * TPA_RANK_);
        }
        static constexpr size_t wa_v_offset()
        {
            return wb_k_offset() + static_cast<size_t>(EMBEDDING_DIM_ * TPA_RANK_ * HEAD_DIM_);
        }
        static constexpr size_t wb_v_offset()
        {
            return wa_v_offset() + static_cast<size_t>(EMBEDDING_DIM_ * NUM_KV_HEADS_ * TPA_RANK_);
        }
        static constexpr size_t shift_k_offset()
        {
            return wb_v_offset() + static_cast<size_t>(EMBEDDING_DIM_ * TPA_RANK_ * HEAD_DIM_);
        }
        static constexpr size_t shift_v_offset()
        {
            return shift_k_offset() + static_cast<size_t>(EMBEDDING_DIM_ * NUM_KV_HEADS_);
        }
        static constexpr size_t noise_offset()
        {
            return shift_v_offset() + static_cast<size_t>(EMBEDDING_DIM_ * NUM_KV_HEADS_);
        }
        static constexpr size_t gate_offset()
        {
            return noise_offset() + static_cast<size_t>(EMBEDDING_DIM_ * NUM_KV_HEADS_);
        }
        static constexpr size_t wo_offset() { return gate_offset() + static_cast<size_t>(EMBEDDING_DIM_ * OUT_DIM); }
        static constexpr size_t gamma_q_offset() { return wo_offset() + static_cast<size_t>(OUT_DIM * EMBEDDING_DIM_); }
        static constexpr size_t gamma_k_offset() { return gamma_q_offset() + static_cast<size_t>(HEAD_DIM_); }
        static constexpr size_t scaler_offset() { return gamma_k_offset() + static_cast<size_t>(HEAD_DIM_); }
        static constexpr size_t parameter_count() { return scaler_offset() + static_cast<size_t>(NUM_HEADS_); }

        void reset_kv_cache()
        {
            cache_len = 0;
        }
        long get_kv_cache_filled_len() const { return cache_len; }

        template <typename SUBNET>
        void setup (const SUBNET& sub)
        {
            const tensor& x = sub.get_output();
            DLIB_CASSERT(x.k() == 1 && x.nc() == EMBEDDING_DIM,
                "differential_attention expects an input of shape (batch, 1, tokens, " << EMBEDDING_DIM << ")");
            params.set_size(1, static_cast<long>(parameter_count()));
            dlib::rand rnd(std::rand());
            fill_block(rnd, wq_offset(), EMBEDDING_DIM, Q_DIM);
            fill_block(rnd, wa_k_offset(), EMBEDDING_DIM, NUM_KV_HEADS * TPA_RANK);
            fill_block(rnd, wb_k_offset(), EMBEDDING_DIM, TPA_RANK * HEAD_DIM);
            fill_block(rnd, wa_v_offset(), EMBEDDING_DIM, NUM_KV_HEADS * TPA_RANK);
            fill_block(rnd, wb_v_offset(), EMBEDDING_DIM, TPA_RANK * HEAD_DIM);
            fill_block(rnd, shift_k_offset(), EMBEDDING_DIM, NUM_KV_HEADS);
            fill_block(rnd, shift_v_offset(), EMBEDDING_DIM, NUM_KV_HEADS);
            fill_block(rnd, noise_offset(), EMBEDDING_DIM, NUM_KV_HEADS);
            fill_block(rnd, gate_offset(), EMBEDDING_DIM, OUT_DIM);
            fill_block(rnd, wo_offset(), OUT_DIM, EMBEDDING_DIM);
            float* p = params.host();
            std::fill(p + gamma_q_offset(), p + scaler_offset(), 1.0f);
            std::fill(p + scaler_offset(), p + parameter_count(), 1.0f);
        }

        template <typename SUBNET>
        void forward(const SUBNET& sub, resizable_tensor& output)
        {
            const tensor& x = sub.get_output();
            DLIB_CASSERT(x.k() == 1 && x.nc() == EMBEDDING_DIM);
            const auto mode = network_context::get_inference_mode();
            if (network_context::consume_kv_cache_clear_request()) reset_kv_cache();
            if (mode == network_context::inference_mode::incremental && x.num_samples() == 1 && x.nr() == 1
                && cache_len > 0)
            {
                forward_incremental(x, output);
                return;
            }
            forward_full(x, output, mode);
        }

        template <typename SUBNET>
        void backward(const tensor& gradient_input, SUBNET& sub, tensor& params_grad)
        {
            const tensor& x = sub.get_output();
            tensor& dx = sub.get_gradient_input();
            const long B = x.num_samples(), T = x.nr(), n = B * T;
            DLIB_CASSERT(gradient_input.num_samples() == B && gradient_input.nr() == T && saved_rows == n,
                "backward() must follow the forward() of its batch");
            params_grad = 0;
            auto x_rows = rows_of(const_cast<tensor&>(x), n, EMBEDDING_DIM);
            auto dx_rows = rows_of(dx, n, EMBEDDING_DIM);
            auto go_rows = rows_of(const_cast<tensor&>(gradient_input), n, EMBEDDING_DIM);

            // The output projection, then the gate of each value.
            gated_grad.set_size(B, 1, T, OUT_DIM);
            auto dgated_rows = rows_of(gated_grad, n, OUT_DIM);
            tt::gemm(0, dgated_rows, 1, go_rows, false, block(params, wo_offset(), OUT_DIM, EMBEDDING_DIM), true);
            auto dwo = block(params_grad, wo_offset(), OUT_DIM, EMBEDDING_DIM);
            tt::gemm(0, dwo, 1, rows_of(gated, n, OUT_DIM), true, go_rows, false);
            diff_flat_grad.copy_size(diff_flat);
            tt::multiply(false, diff_flat_grad, gated_grad, gate_act);
            gate_grad.copy_size(gate_pre);
            tt::multiply(false, gate_grad, gated_grad, diff_flat);
            tt::silu_gradient(gate_grad, gate_pre, gate_grad);
            project_back(x_rows, dx_rows, rows_of(gate_grad, n, OUT_DIM), params_grad, gate_offset(), OUT_DIM);

            // The differential heads and the share of the noise.
            diff_grad.copy_size(diff);
            tt::split_heads(false, diff_grad, diff_flat_grad);
            ctx_grad.copy_size(ctx);
            lambda_grad.copy_size(lambda);
            tt::differential_heads_gradient(ctx_grad, lambda_grad, diff_grad, ctx, lambda, GROUP);
            tt::sigmoid_gradient(lambda_grad, lambda, lambda_grad);
            project_back(x_rows, dx_rows, rows_of(lambda_grad, n, NUM_KV_HEADS), params_grad, noise_offset(),
                NUM_KV_HEADS);

            // The weights of the values, then the scores.
            attn_grad.copy_size(attn);
            tt::gemm(0, attn_grad, 1, ctx_grad, false, v_rep, true, operation_mode::PLANE_WISE);
            v_rep_grad.copy_size(v_rep);
            tt::gemm(0, v_rep_grad, 1, attn, true, ctx_grad, false, operation_mode::PLANE_WISE);
            masked_grad.copy_size(attn);
            masked_grad = 0;
            tt::softmax_gradient(masked_grad, attn, attn_grad, operation_mode::PLANE_WISE);
            tril_helper.backward(masked_grad, softcap > 0 ? capped : scores, capped_grad);
            if (softcap > 0)
            {
                // d tanh: the scores the cap bounds pass 1 - (capped/cap)^2 of their gradient.
                scores_grad.copy_size(capped);
                tt::multiply(false, scores_grad, capped, capped);
                tt::affine_transform(scores_grad, scores_grad, -1.0f / (softcap * softcap), 1.0f);
                tt::multiply(false, scores_grad, scores_grad, capped_grad);
            }
            const tensor& dscores = softcap > 0 ? static_cast<const tensor&>(scores_grad) : capped_grad;
            qs_grad.copy_size(qs);
            tt::gemm(0, qs_grad, attention_scale, dscores, false, k_rep, false, operation_mode::PLANE_WISE);
            k_rep_grad.copy_size(k_rep);
            tt::gemm(0, k_rep_grad, attention_scale, dscores, true, qs, false, operation_mode::PLANE_WISE);

            // The repeat of the key and value heads.
            kn_grad.set_size(B, NUM_KV_HEADS, T, HEAD_DIM);
            v4_grad.set_size(B, NUM_KV_HEADS, T, HEAD_DIM);
            kn_grad = 0;
            v4_grad = 0;
            for (long h = 0; h < NUM_HEADS; ++h)
            {
                tt::copy_tensor(true, kn_grad, static_cast<size_t>(h / GROUP), k_rep_grad, static_cast<size_t>(h), 1);
                tt::copy_tensor(true, v4_grad, static_cast<size_t>(h / GROUP), v_rep_grad, static_cast<size_t>(h), 1);
            }

            // The growth of the queries, then the norms of the queries and the keys.
            qn_grad.copy_size(qn);
            auto dscaler = block_vec(params_grad, scaler_offset(), NUM_HEADS);
            tt::scale_head_rows_gradient(qn_grad, dscaler, qs_grad, qn, block_vec(params, scaler_offset(), NUM_HEADS),
                reach);
            q4_grad.copy_size(q4);
            q4_grad = 0;
            auto dgamma_q = gamma(params_grad, gamma_q_offset());
            tt::rms_normalize_gradient(qn_grad, q_scale, q4, gamma(params, gamma_q_offset()), q4_grad, dgamma_q,
                dscale_tmp, true);
            k4_grad.copy_size(k4);
            k4_grad = 0;
            auto dgamma_k = gamma(params_grad, gamma_k_offset());
            tt::rms_normalize_gradient(kn_grad, k_scale, k4, gamma(params, gamma_k_offset()), k4_grad, dgamma_k,
                dscale_tmp, true);

            // The queries.
            q_flat_grad.set_size(B, 1, T, Q_DIM);
            tt::merge_heads(false, q_flat_grad, q4_grad);
            project_back(x_rows, dx_rows, rows_of(q_flat_grad, n, Q_DIM), params_grad, wq_offset(), Q_DIM);

            // The keys and the values: their shift, then their tensor products.
            backward_kv(x_rows, dx_rows, params_grad, k4_grad, k_raw, shift_k, ak, bk, shift_k_offset(), wa_k_offset(),
                wb_k_offset());
            backward_kv(x_rows, dx_rows, params_grad, v4_grad, v_raw, shift_v, av, bv, shift_v_offset(), wa_v_offset(),
                wb_v_offset());
        }

        const tensor& get_layer_params() const { return params; }
        tensor& get_layer_params() { return params; }

        inline dpoint map_input_to_output (const dpoint& p) const { return p; }
        inline dpoint map_output_to_input (const dpoint& p) const { return p; }

        // Drops what only lives between a forward pass and its backward pass, and the caches.
        void clean()
        {
            for (resizable_tensor* t : { &q_flat, &ak, &bk, &av, &bv, &k_raw, &v_raw, &shift_k, &shift_v, &k_shifted,
                &v_shifted, &q4, &k4, &v4, &qn, &kn, &q_scale, &k_scale, &qs, &k_rep, &v_rep, &scores, &capped, &masked,
                &attn, &ctx, &lambda, &diff, &diff_flat, &gate_pre, &gate_act, &gated, &starts, &reach,
                &gated_grad, &diff_flat_grad, &gate_grad, &diff_grad, &ctx_grad, &lambda_grad, &attn_grad,
                &v_rep_grad, &masked_grad, &capped_grad, &scores_grad, &qs_grad, &k_rep_grad, &kn_grad, &v4_grad,
                &qn_grad, &q4_grad, &k4_grad, &q_flat_grad, &shifted_grad, &raw_grad, &shift_grad, &a_grad, &b_grad,
                &dscale_tmp, &k_cache, &v_cache, &last_k, &last_v })
                t->clear();
            cache_len = 0;
            cache_cap = 0;
            saved_rows = 0;
        }

        friend void serialize(const differential_attention_& item, std::ostream& out)
        {
            serialize("differential_attention_", out);
            const long dims[5] = { EMBEDDING_DIM_, NUM_HEADS_, NUM_KV_HEADS_, HEAD_DIM_, TPA_RANK_ };
            for (long d : dims) serialize(d, out);
            serialize(item.params, out);
            serialize(item.eps, out);
            serialize(item.attention_scale, out);
            serialize(item.softcap, out);
            serialize(item.window, out);
            serialize(item.gate_bias, out);
            serialize(item.learning_rate_multiplier, out);
            serialize(item.weight_decay_multiplier, out);
            serialize(item.tril_helper, out);
        }

        friend void deserialize(differential_attention_& item, std::istream& in)
        {
            std::string version;
            deserialize(version, in);
            if (version != "differential_attention_")
                throw serialization_error("Unexpected version '" + version
                    + "' found while deserializing dlib::differential_attention_.");
            long dims[5];
            for (long& d : dims) deserialize(d, in);
            if (dims[0] != EMBEDDING_DIM_ || dims[1] != NUM_HEADS_ || dims[2] != NUM_KV_HEADS_ || dims[3] != HEAD_DIM_
                || dims[4] != TPA_RANK_)
                throw serialization_error("The geometry read does not match the type of dlib::differential_attention_");
            deserialize(item.params, in);
            deserialize(item.eps, in);
            deserialize(item.attention_scale, in);
            deserialize(item.softcap, in);
            deserialize(item.window, in);
            deserialize(item.gate_bias, in);
            deserialize(item.learning_rate_multiplier, in);
            deserialize(item.weight_decay_multiplier, in);
            deserialize(item.tril_helper, in);
            if (item.params.size() != 0 && item.params.size() != parameter_count())
                throw serialization_error("Wrong parameters found while deserializing dlib::differential_attention_");
            item.cache_len = 0;
            item.cache_cap = 0;
        }

        friend std::ostream& operator<<(std::ostream& out, const differential_attention_& item)
        {
            out << "differential_attention (heads=" << NUM_HEADS << ", kv_heads=" << NUM_KV_HEADS << ", head_dim="
                << HEAD_DIM << ", tpa_rank=" << TPA_RANK << ", softcap=" << item.softcap << ")"
                << " learning_rate_mult=" << item.learning_rate_multiplier
                << " weight_decay_mult=" << item.weight_decay_multiplier;
            return out;
        }

        friend void to_xml(const differential_attention_& item, std::ostream& out)
        {
            out << "<differential_attention heads='" << NUM_HEADS << "' kv_heads='" << NUM_KV_HEADS << "' head_dim='"
                << HEAD_DIM << "' tpa_rank='" << TPA_RANK << "' softcap='" << item.softcap << "' window='"
                << item.window << "' learning_rate_mult='" << item.learning_rate_multiplier
                << "' weight_decay_mult='" << item.weight_decay_multiplier << "'/>\n";
        }

    private:

        static alias_tensor_instance block(tensor& t, size_t offset, long rows, long cols)
        {
            alias_tensor a(rows, cols);
            return a(t, offset);
        }
        static alias_tensor_instance block_vec(tensor& t, size_t offset, long count)
        {
            alias_tensor a(1, count);
            return a(t, offset);
        }
        static alias_tensor_instance gamma(tensor& t, size_t offset)
        {
            alias_tensor a(1, 1, 1, HEAD_DIM_);
            return a(t, offset);
        }
        // The rows of a tensor whose last dimension holds width values.
        static alias_tensor_instance rows_of(tensor& t, long rows, long width)
        {
            alias_tensor a(rows, width);
            return a(t, 0);
        }

        // Glorot's uniform law for a matrix of fan_in x fan_out values.
        void fill_block(dlib::rand& rnd, size_t offset, long fan_in, long fan_out)
        {
            float* p = params.host() + offset;
            const float limit = std::sqrt(6.0f / static_cast<float>(fan_in + fan_out));
            for (long i = 0; i < fan_in * fan_out; ++i) p[i] = limit * (2 * rnd.get_random_float() - 1);
        }

        // dest = rows of x times the projection of width cols at offset.
        void project(const tensor& x_rows, tensor& dest_rows, size_t offset, long cols)
        {
            tt::gemm(0, dest_rows, 1, x_rows, false, block(params, offset, EMBEDDING_DIM, cols), false);
        }

        // The gradient of a projection of the rows of x: its weights, and what it adds to dx.
        void project_back(const tensor& x_rows, tensor& dx_rows, const tensor& dy_rows, tensor& params_grad,
            size_t offset, long cols)
        {
            auto dw = block(params_grad, offset, EMBEDDING_DIM, cols);
            tt::gemm(0, dw, 1, x_rows, true, dy_rows, false);
            tt::gemm(1, dx_rows, 1, dy_rows, false, block(params, offset, EMBEDDING_DIM, cols), true);
        }

        // The keys (or the values) of the rows of x, before and after their shift.
        void forward_kv(const tensor& x_rows, long B, long T, size_t a_offset, size_t b_offset, size_t shift_offset,
            resizable_tensor& a, resizable_tensor& b, resizable_tensor& raw, resizable_tensor& shift,
            resizable_tensor& shifted)
        {
            const long n = B * T;
            a.set_size(n, NUM_KV_HEADS * TPA_RANK);
            b.set_size(n, TPA_RANK * HEAD_DIM);
            project(x_rows, a, a_offset, NUM_KV_HEADS * TPA_RANK);
            project(x_rows, b, b_offset, TPA_RANK * HEAD_DIM);
            raw.set_size(B, 1, T, KV_DIM);
            tt::tensor_products(raw, a, b, NUM_KV_HEADS, TPA_RANK, 1.0f / TPA_RANK);
            shift.set_size(B, 1, T, NUM_KV_HEADS);
            auto shift_rows = rows_of(shift, n, NUM_KV_HEADS);
            project(x_rows, shift_rows, shift_offset, NUM_KV_HEADS);
            tt::sigmoid(shift, shift);
            shifted.copy_size(raw);
            tt::token_shift(shifted, raw, shift, starts);
        }

        void backward_kv(const tensor& x_rows, tensor& dx_rows, tensor& params_grad, const tensor& heads_grad,
            const tensor& raw, const tensor& shift, const tensor& a, const tensor& b, size_t shift_offset,
            size_t a_offset, size_t b_offset)
        {
            const long B = raw.num_samples(), T = raw.nr(), n = B * T;
            shifted_grad.set_size(B, 1, T, KV_DIM);
            tt::merge_heads(false, shifted_grad, heads_grad);
            raw_grad.copy_size(raw);
            shift_grad.copy_size(shift);
            tt::token_shift_gradient(raw_grad, shift_grad, shifted_grad, raw, shift, starts);
            tt::sigmoid_gradient(shift_grad, shift, shift_grad);
            project_back(x_rows, dx_rows, rows_of(shift_grad, n, NUM_KV_HEADS), params_grad, shift_offset,
                NUM_KV_HEADS);
            a_grad.copy_size(a);
            b_grad.copy_size(b);
            tt::tensor_products_gradient(a_grad, b_grad, raw_grad, a, b, NUM_KV_HEADS, TPA_RANK, 1.0f / TPA_RANK);
            project_back(x_rows, dx_rows, a_grad, params_grad, a_offset, NUM_KV_HEADS * TPA_RANK);
            project_back(x_rows, dx_rows, b_grad, params_grad, b_offset, TPA_RANK * HEAD_DIM);
        }

        // The logarithm of the positions a query sees, bounded by the window when there is one.
        float reach_of(long seen) const
        {
            if (window > 0) seen = std::min(seen, window);
            return static_cast<float>(std::log(static_cast<double>(std::max<long>(1, seen))));
        }

        void forward_full(const tensor& x, resizable_tensor& output, network_context::inference_mode mode)
        {
            const long B = x.num_samples(), T = x.nr(), n = B * T;
            auto x_rows = rows_of(const_cast<tensor&>(x), n, EMBEDDING_DIM);

            /* The first token of each sequence, after its padding, and the logarithm of the
               positions each query sees from there. */
            starts.set_size(B);
            reach.set_size(B * T);
            {
                float* s = starts.host_write_only();
                float* r = reach.host_write_only();
                for (long b = 0; b < B; ++b)
                {
                    const long pad = network_context::is_padding_set()
                        ? std::min(T, std::max<long>(0, network_context::get_padding_length(b))) : 0;
                    s[b] = static_cast<float>(pad);
                    for (long t = 0; t < T; ++t) r[b * T + t] = t >= pad ? reach_of(t - pad + 1) : 0.0f;
                }
            }

            q_flat.set_size(B, 1, T, Q_DIM);
            auto q_rows = rows_of(q_flat, n, Q_DIM);
            project(x_rows, q_rows, wq_offset(), Q_DIM);
            forward_kv(x_rows, B, T, wa_k_offset(), wb_k_offset(), shift_k_offset(), ak, bk, k_raw, shift_k, k_shifted);
            forward_kv(x_rows, B, T, wa_v_offset(), wb_v_offset(), shift_v_offset(), av, bv, v_raw, shift_v, v_shifted);

            q4.set_size(B, NUM_HEADS, T, HEAD_DIM);
            k4.set_size(B, NUM_KV_HEADS, T, HEAD_DIM);
            v4.set_size(B, NUM_KV_HEADS, T, HEAD_DIM);
            tt::split_heads(false, q4, q_flat);
            tt::split_heads(false, k4, k_shifted);
            tt::split_heads(false, v4, v_shifted);
            tt::rms_normalize(eps, qn, q_scale, q4, gamma(params, gamma_q_offset()), true);
            tt::rms_normalize(eps, kn, k_scale, k4, gamma(params, gamma_k_offset()), true);
            qs.copy_size(qn);
            tt::scale_head_rows(qs, qn, block_vec(params, scaler_offset(), NUM_HEADS), reach);

            if (mode == network_context::inference_mode::prefill) fill_cache(B, T);

            k_rep.set_size(B, NUM_HEADS, T, HEAD_DIM);
            v_rep.set_size(B, NUM_HEADS, T, HEAD_DIM);
            for (long h = 0; h < NUM_HEADS; ++h)
            {
                tt::copy_tensor(false, k_rep, static_cast<size_t>(h), kn, static_cast<size_t>(h / GROUP), 1);
                tt::copy_tensor(false, v_rep, static_cast<size_t>(h), v4, static_cast<size_t>(h / GROUP), 1);
            }
            scores.set_size(B, NUM_HEADS, T, T);
            tt::gemm(0, scores, attention_scale, qs, false, k_rep, true, operation_mode::PLANE_WISE);
            const tensor* bounded = &scores;
            if (softcap > 0)
            {
                capped.copy_size(scores);
                tt::affine_transform(capped, scores, 1.0f / softcap, 0.0f);
                tt::tanh(capped, capped);
                tt::affine_transform(capped, capped, softcap, 0.0f);
                bounded = &capped;
            }
            masked.copy_size(scores);
            tril_helper.forward(*bounded, masked);
            attn.copy_size(masked);
            tt::softmax(attn, masked, operation_mode::PLANE_WISE);
            ctx.set_size(B, NUM_HEADS, T, HEAD_DIM);
            tt::gemm(0, ctx, 1, attn, false, v_rep, false, operation_mode::PLANE_WISE);

            finish(x_rows, B, T, output);
            saved_rows = n;
        }

        /* The differential heads, the gate and the output projection, from ctx, for the rows of
           x_rows. */
        void finish(const tensor& x_rows, long B, long T, resizable_tensor& output)
        {
            const long n = B * T;
            lambda.set_size(B, 1, T, NUM_KV_HEADS);
            auto lambda_rows = rows_of(lambda, n, NUM_KV_HEADS);
            project(x_rows, lambda_rows, noise_offset(), NUM_KV_HEADS);
            tt::sigmoid(lambda, lambda);
            diff.set_size(B, SIGNAL_HEADS, T, HEAD_DIM);
            tt::differential_heads(diff, ctx, lambda, GROUP);
            diff_flat.set_size(B, 1, T, OUT_DIM);
            tt::merge_heads(false, diff_flat, diff);
            gate_pre.set_size(B, 1, T, OUT_DIM);
            auto gate_rows = rows_of(gate_pre, n, OUT_DIM);
            project(x_rows, gate_rows, gate_offset(), OUT_DIM);
            if (gate_bias != 0) tt::affine_transform(gate_pre, gate_pre, 1.0f, gate_bias);
            gate_act.copy_size(gate_pre);
            tt::silu(gate_act, gate_pre);
            gated.copy_size(gate_pre);
            tt::multiply(false, gated, gate_act, diff_flat);
            output.set_size(B, 1, T, EMBEDDING_DIM);
            auto out_rows = rows_of(output, n, EMBEDDING_DIM);
            tt::gemm(0, out_rows, 1, rows_of(gated, n, OUT_DIM), false,
                block(params, wo_offset(), OUT_DIM, EMBEDDING_DIM), false);
        }

        // Room in the caches for count positions, the positions already held kept.
        void reserve_cache(long count)
        {
            if (count <= cache_cap) return;
            const long asked = network_context::get_kv_cache_capacity();
            long cap = std::max<long>(count, std::max<long>(2 * cache_cap, asked > 0 ? asked : 256));
            resizable_tensor nk(1, NUM_KV_HEADS, cap, HEAD_DIM), nv(1, NUM_KV_HEADS, cap, HEAD_DIM);
            if (cache_len > 0)
            {
                tt::copy_tensor(false, nk, 0, 0, 0, k_cache, 0, 0, 0, NUM_KV_HEADS, static_cast<size_t>(cache_len),
                    HEAD_DIM);
                tt::copy_tensor(false, nv, 0, 0, 0, v_cache, 0, 0, 0, NUM_KV_HEADS, static_cast<size_t>(cache_len),
                    HEAD_DIM);
            }
            k_cache.swap(nk);
            v_cache.swap(nv);
            cache_cap = cap;
        }

        /* The prefill of one sequence: its normalized keys and its values after the shift, and
           the key and value of its last token before the shift, which the next token leans on. */
        void fill_cache(long B, long T)
        {
            DLIB_CASSERT(B == 1, "differential_attention: the prefill mode reads one sequence");
            const long pad = static_cast<long>(starts.host()[0]);
            const long held = T - pad;
            cache_len = 0;
            if (held <= 0) return;
            reserve_cache(held);
            tt::copy_tensor(false, k_cache, 0, 0, 0, kn, 0, static_cast<size_t>(pad), 0, NUM_KV_HEADS,
                static_cast<size_t>(held), HEAD_DIM);
            tt::copy_tensor(false, v_cache, 0, 0, 0, v4, 0, static_cast<size_t>(pad), 0, NUM_KV_HEADS,
                static_cast<size_t>(held), HEAD_DIM);
            last_k.set_size(1, 1, 1, KV_DIM);
            last_v.set_size(1, 1, 1, KV_DIM);
            tt::copy_tensor(false, last_k, 0, 0, 0, k_raw, 0, static_cast<size_t>(T - 1), 0, 1, 1, KV_DIM);
            tt::copy_tensor(false, last_v, 0, 0, 0, v_raw, 0, static_cast<size_t>(T - 1), 0, 1, 1, KV_DIM);
            cache_len = held;
        }

        // The shift of one token on the key or value of the token before, through a sequence of two.
        void shift_step(const tensor& x_rows, size_t a_offset, size_t b_offset, size_t shift_offset,
            resizable_tensor& last, resizable_tensor& shifted)
        {
            resizable_tensor a(1, NUM_KV_HEADS * TPA_RANK), b(1, TPA_RANK * HEAD_DIM), raw(1, 1, 1, KV_DIM);
            project(x_rows, a, a_offset, NUM_KV_HEADS * TPA_RANK);
            project(x_rows, b, b_offset, TPA_RANK * HEAD_DIM);
            tt::tensor_products(raw, a, b, NUM_KV_HEADS, TPA_RANK, 1.0f / TPA_RANK);
            resizable_tensor pair(1, 1, 2, KV_DIM), share(1, 1, 2, NUM_KV_HEADS), out(1, 1, 2, KV_DIM), first(1);
            tt::copy_tensor(false, pair, 0, 0, 0, last, 0, 0, 0, 1, 1, KV_DIM);
            tt::copy_tensor(false, pair, 0, 1, 0, raw, 0, 0, 0, 1, 1, KV_DIM);
            share = 0;
            alias_tensor one(1, NUM_KV_HEADS);
            auto second = one(share, static_cast<size_t>(NUM_KV_HEADS));
            project(x_rows, second, shift_offset, NUM_KV_HEADS);
            tt::sigmoid(share, share);
            first = 0;
            tt::token_shift(out, pair, share, first);
            shifted.set_size(1, 1, 1, KV_DIM);
            tt::copy_tensor(false, shifted, 0, 0, 0, out, 0, 1, 0, 1, 1, KV_DIM);
            memcpy(last, raw);
        }

        // One token after the cache: its keys and values join the cache, its query reads all of it.
        void forward_incremental(const tensor& x, resizable_tensor& output)
        {
            auto x_rows = rows_of(const_cast<tensor&>(x), 1, EMBEDDING_DIM);
            q_flat.set_size(1, 1, 1, Q_DIM);
            auto q_rows = rows_of(q_flat, 1, Q_DIM);
            project(x_rows, q_rows, wq_offset(), Q_DIM);
            shift_step(x_rows, wa_k_offset(), wb_k_offset(), shift_k_offset(), last_k, k_shifted);
            shift_step(x_rows, wa_v_offset(), wb_v_offset(), shift_v_offset(), last_v, v_shifted);
            q4.set_size(1, NUM_HEADS, 1, HEAD_DIM);
            k4.set_size(1, NUM_KV_HEADS, 1, HEAD_DIM);
            v4.set_size(1, NUM_KV_HEADS, 1, HEAD_DIM);
            tt::split_heads(false, q4, q_flat);
            tt::split_heads(false, k4, k_shifted);
            tt::split_heads(false, v4, v_shifted);
            tt::rms_normalize(eps, qn, q_scale, q4, gamma(params, gamma_q_offset()), true);
            tt::rms_normalize(eps, kn, k_scale, k4, gamma(params, gamma_k_offset()), true);

            reserve_cache(cache_len + 1);
            tt::copy_tensor(false, k_cache, 0, static_cast<size_t>(cache_len), 0, kn, 0, 0, 0, NUM_KV_HEADS, 1,
                HEAD_DIM);
            tt::copy_tensor(false, v_cache, 0, static_cast<size_t>(cache_len), 0, v4, 0, 0, 0, NUM_KV_HEADS, 1,
                HEAD_DIM);
            ++cache_len;
            const long L = cache_len;

            reach.set_size(1);
            reach.host_write_only()[0] = reach_of(L);
            qs.copy_size(qn);
            tt::scale_head_rows(qs, qn, block_vec(params, scaler_offset(), NUM_HEADS), reach);

            k_rep.set_size(1, NUM_HEADS, L, HEAD_DIM);
            v_rep.set_size(1, NUM_HEADS, L, HEAD_DIM);
            for (long h = 0; h < NUM_HEADS; ++h)
            {
                tt::copy_tensor(false, k_rep, static_cast<size_t>(h), 0, 0, k_cache, static_cast<size_t>(h / GROUP), 0,
                    0, 1, static_cast<size_t>(L), HEAD_DIM);
                tt::copy_tensor(false, v_rep, static_cast<size_t>(h), 0, 0, v_cache, static_cast<size_t>(h / GROUP), 0,
                    0, 1, static_cast<size_t>(L), HEAD_DIM);
            }
            scores.set_size(1, NUM_HEADS, 1, L);
            tt::gemm(0, scores, attention_scale, qs, false, k_rep, true, operation_mode::PLANE_WISE);
            if (softcap > 0)
            {
                tt::affine_transform(scores, scores, 1.0f / softcap, 0.0f);
                tt::tanh(scores, scores);
                tt::affine_transform(scores, scores, softcap, 0.0f);
            }
            attn.copy_size(scores);
            tt::softmax(attn, scores, operation_mode::PLANE_WISE);
            ctx.set_size(1, NUM_HEADS, 1, HEAD_DIM);
            tt::gemm(0, ctx, 1, attn, false, v_rep, false, operation_mode::PLANE_WISE);
            finish(x_rows, 1, 1, output);
            saved_rows = 0;
        }

        double learning_rate_multiplier;
        double weight_decay_multiplier;
        double eps;
        float attention_scale;
        float softcap;
        long window;
        float gate_bias;
        resizable_tensor params;
        layer_helper<tril_<0, neg_infinity_tag>> tril_helper;

        long saved_rows = 0;
        long cache_len = 0;
        long cache_cap = 0;
        resizable_tensor q_flat, ak, bk, av, bv, k_raw, v_raw, shift_k, shift_v, k_shifted, v_shifted;
        resizable_tensor q4, k4, v4, qn, kn, q_scale, k_scale, qs, k_rep, v_rep, scores, capped, masked, attn, ctx;
        resizable_tensor lambda, diff, diff_flat, gate_pre, gate_act, gated, starts, reach;
        resizable_tensor gated_grad, diff_flat_grad, gate_grad, diff_grad, ctx_grad, lambda_grad, attn_grad,
            v_rep_grad, masked_grad, capped_grad, scores_grad, qs_grad, k_rep_grad, kn_grad, v4_grad, qn_grad,
            q4_grad, k4_grad, q_flat_grad, shifted_grad, raw_grad, shift_grad, a_grad, b_grad, dscale_tmp;
        resizable_tensor k_cache, v_cache, last_k, last_v;
    };

    template <long EMBEDDING_DIM, long NUM_HEADS, long NUM_KV_HEADS, long HEAD_DIM, long TPA_RANK, typename SUBNET>
    using differential_attention = add_layer<differential_attention_<EMBEDDING_DIM, NUM_HEADS, NUM_KV_HEADS, HEAD_DIM,
        TPA_RANK>, SUBNET>;

// ----------------------------------------------------------------------------------------

}

#endif // DLIB_DNN_DIFFERENTIAL_ATTENTION_H_
