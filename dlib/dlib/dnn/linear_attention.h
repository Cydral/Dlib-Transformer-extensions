// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef DLIB_DNN_LINEAR_ATTENTION_H_
#define DLIB_DNN_LINEAR_ATTENTION_H_

#include "linear_attention_abstract.h"
#include "network_context.h"
#include "layers.h"
#include "../cuda/tensor_tools.h"
#include "../rand.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

namespace dlib
{

// ----------------------------------------------------------------------------------------

    namespace impl
    {
        // Values drawn uniformly in [-bound, bound] for the n values of t from offset.
        inline void fill_uniform(tensor& t, size_t offset, size_t n, double bound, dlib::rand& rnd)
        {
            float* p = t.host() + offset;
            for (size_t i = 0; i < n; ++i)
                p[i] = static_cast<float>(bound * (2 * rnd.get_random_double() - 1));
        }

        /* One value per row of B sequences of T steps: 0 for the steps the padding of the network context
           marks at the start of a sequence, 1 for the others.  False, mask untouched, when no sequence has
           padding. */
        inline bool padding_mask(long B, long T, resizable_tensor& mask)
        {
            if (!network_context::is_padding_set()) return false;
            std::vector<long> pads(static_cast<size_t>(B));
            bool any = false;
            for (long b = 0; b < B; ++b)
            {
                pads[static_cast<size_t>(b)] = std::min(T, network_context::get_padding_length(b));
                any = any || pads[static_cast<size_t>(b)] > 0;
            }
            if (!any) return false;
            mask.set_size(B * T);
            float* m = mask.host();
            for (long b = 0; b < B; ++b)
                for (long t = 0; t < T; ++t) m[b * T + t] = t < pads[static_cast<size_t>(b)] ? 0.0f : 1.0f;
            return true;
        }

        /* The last H steps of each sequence of the history followed by x, both of shape (B, 1, steps, C): what
           a causal convolution reads before the next steps.  An empty history counts as zeros. */
        inline void advance_history(resizable_tensor& history, const tensor& x, long H)
        {
            const long B = x.num_samples(), T = x.nr(), C = x.nc();
            if (H <= 0)
            {
                history.clear();
                return;
            }
            resizable_tensor next(B, 1, H, C);
            if (T >= H)
            {
                tt::copy_tensor(false, next, 0, 0, 0, x, 0, static_cast<size_t>(T - H), 0, 1,
                    static_cast<size_t>(H), static_cast<size_t>(C));
            }
            else
            {
                if (history.size() != 0)
                    tt::copy_tensor(false, next, 0, 0, 0, history, 0, static_cast<size_t>(T), 0, 1,
                        static_cast<size_t>(H - T), static_cast<size_t>(C));
                else
                    next = 0;
                tt::copy_tensor(false, next, 0, static_cast<size_t>(H - T), 0, x, 0, 0, 0, 1, static_cast<size_t>(T),
                    static_cast<size_t>(C));
            }
            history = next;
        }

        inline bool stateful_mode(network_context::inference_mode mode)
        {
            return mode == network_context::inference_mode::prefill
                || mode == network_context::inference_mode::incremental;
        }
    }

// ----------------------------------------------------------------------------------------

    template <long KERNEL_, long DILATION_ = 1, bool SILU_ = false>
    class causal_conv1d_
    {
    public:
        static constexpr long KERNEL = KERNEL_;
        static constexpr long DILATION = DILATION_;
        static constexpr bool SILU = SILU_;
        static_assert(KERNEL_ > 0, "The kernel of a causal convolution has at least one tap");
        static_assert(DILATION_ > 0, "The dilation of a causal convolution is at least 1");

        causal_conv1d_() : channels(0), learning_rate_multiplier(1), weight_decay_multiplier(1) {}

        long get_channels() const { return channels; }
        long history_length() const { return (KERNEL_ - 1) * DILATION_; }

        double get_learning_rate_multiplier() const { return learning_rate_multiplier; }
        double get_weight_decay_multiplier() const { return weight_decay_multiplier; }
        void set_learning_rate_multiplier(double val) { learning_rate_multiplier = val; }
        void set_weight_decay_multiplier(double val) { weight_decay_multiplier = val; }

        // The steps kept for the next call in the prefill and incremental modes.
        void reset_state() { history.clear(); }
        const tensor& get_history() const { return history; }

        inline dpoint map_input_to_output(const dpoint& p) const { return p; }
        inline dpoint map_output_to_input(const dpoint& p) const { return p; }

        template <typename SUBNET>
        void setup(const SUBNET& sub)
        {
            const tensor& x = sub.get_output();
            DLIB_CASSERT(x.k() == 1 && x.nc() > 0,
                "causal_conv1d expects tensors of shape (batch, 1, steps, channels)");
            channels = x.nc();
            params.set_size(1, 1, channels, KERNEL_);
            dlib::rand rnd(std::rand());
            impl::fill_uniform(params, 0, params.size(), 1.0 / std::sqrt(static_cast<double>(KERNEL_)), rnd);
        }

        template <typename SUBNET>
        void forward(const SUBNET& sub, resizable_tensor& output)
        {
            const tensor& x = sub.get_output();
            DLIB_CASSERT(x.k() == 1 && x.nc() == channels,
                "causal_conv1d expects tensors of shape (batch, 1, steps, " << channels << ")");
            const auto mode = network_context::get_inference_mode();
            const bool stateful = impl::stateful_mode(mode);
            if (network_context::consume_kv_cache_clear_request() || mode == network_context::inference_mode::prefill
                || (history.size() != 0 && history.num_samples() != x.num_samples()))
                history.clear();
            if (stateful && history.size() != 0) used_history = history;
            else used_history.clear();
            tt::causal_conv1d(output, x, params, DILATION_, SILU_, used_history);
            if (stateful) impl::advance_history(history, x, history_length());
        }

        template <typename SUBNET>
        void backward(const tensor& gradient_input, SUBNET& sub, tensor& params_grad)
        {
            tt::causal_conv1d_gradient(sub.get_gradient_input(), params_grad, gradient_input, sub.get_output(),
                params, DILATION_, SILU_, used_history);
        }

        void clean()
        {
            used_history.clear();
            history.clear();
        }

        const tensor& get_layer_params() const { return params; }
        tensor& get_layer_params() { return params; }

        friend void serialize(const causal_conv1d_& item, std::ostream& out)
        {
            serialize("causal_conv1d_", out);
            serialize(KERNEL_, out);
            serialize(DILATION_, out);
            serialize(SILU_, out);
            serialize(item.channels, out);
            serialize(item.params, out);
            serialize(item.learning_rate_multiplier, out);
            serialize(item.weight_decay_multiplier, out);
        }

        friend void deserialize(causal_conv1d_& item, std::istream& in)
        {
            std::string version;
            deserialize(version, in);
            if (version != "causal_conv1d_")
                throw serialization_error("Unexpected version '" + version
                    + "' found while deserializing dlib::causal_conv1d_.");
            long kernel = 0, dilation = 0;
            bool silu = false;
            deserialize(kernel, in);
            deserialize(dilation, in);
            deserialize(silu, in);
            if (kernel != KERNEL_ || dilation != DILATION_ || silu != SILU_)
                throw serialization_error("The causal_conv1d_ read has another kernel, dilation or activation.");
            deserialize(item.channels, in);
            deserialize(item.params, in);
            deserialize(item.learning_rate_multiplier, in);
            deserialize(item.weight_decay_multiplier, in);
            item.clean();
        }

        friend std::ostream& operator<<(std::ostream& out, const causal_conv1d_& item)
        {
            out << "causal_conv1d (kernel=" << KERNEL_ << ", dilation=" << DILATION_
                << ", silu=" << (SILU_ ? "true" : "false") << ", channels=" << item.channels << ")"
                << " learning_rate_mult=" << item.learning_rate_multiplier
                << " weight_decay_mult=" << item.weight_decay_multiplier;
            return out;
        }

        friend void to_xml(const causal_conv1d_& item, std::ostream& out)
        {
            out << "<causal_conv1d kernel='" << KERNEL_ << "' dilation='" << DILATION_
                << "' silu='" << (SILU_ ? "true" : "false") << "' channels='" << item.channels
                << "' learning_rate_mult='" << item.learning_rate_multiplier
                << "' weight_decay_mult='" << item.weight_decay_multiplier << "'>\n";
            out << mat(item.params);
            out << "</causal_conv1d>\n";
        }

    private:
        long channels;
        resizable_tensor params;
        resizable_tensor history;
        resizable_tensor used_history;
        double learning_rate_multiplier;
        double weight_decay_multiplier;
    };

    template <long KERNEL, long DILATION, bool SILU, typename SUBNET>
    using causal_conv1d = add_layer<causal_conv1d_<KERNEL, DILATION, SILU>, SUBNET>;

// ----------------------------------------------------------------------------------------

    enum class delta_output_gate
    {
        sigmoid,
        silu
    };

    template <long EMBEDDING_DIM_, long KEY_HEADS_, long KEY_DIM_, long VALUE_HEADS_, long VALUE_DIM_,
        long CONV_KERNEL_ = 4, delta_output_gate GATE_ = delta_output_gate::sigmoid>
    class gated_deltanet_
    {
    public:
        static constexpr long EMBEDDING_DIM = EMBEDDING_DIM_;
        static constexpr long KEY_HEADS = KEY_HEADS_;
        static constexpr long KEY_DIM = KEY_DIM_;
        static constexpr long VALUE_HEADS = VALUE_HEADS_;
        static constexpr long VALUE_DIM = VALUE_DIM_;
        static constexpr long CONV_KERNEL = CONV_KERNEL_;
        static constexpr delta_output_gate GATE = GATE_;
        // The width of the rows of queries, keys and values, and of the values of every head.
        static constexpr long CONV_CHANNELS = 2 * KEY_HEADS_ * KEY_DIM_ + VALUE_HEADS_ * VALUE_DIM_;
        static constexpr long VALUE_WIDTH = VALUE_HEADS_ * VALUE_DIM_;

        static_assert(EMBEDDING_DIM_ > 0 && KEY_HEADS_ > 0 && KEY_DIM_ > 0 && VALUE_HEADS_ > 0 && VALUE_DIM_ > 0,
            "The dimensions of a gated delta network are positive");
        static_assert(VALUE_HEADS_ % KEY_HEADS_ == 0, "Each key head serves the same number of value heads");
        static_assert(CONV_KERNEL_ > 0, "The short convolution has at least one tap");

        gated_deltanet_() :
            eps(1e-6),
            checkpoint_interval(32),
            has_checkpoints(false),
            has_mask(false),
            learning_rate_multiplier(1),
            weight_decay_multiplier(1)
        {
        }

        double get_eps() const { return eps; }
        void set_eps(double e) { DLIB_CASSERT(e > 0); eps = e; }

        /* The tokens between two states the forward pass of the training keeps for the backward pass, which
           computes the tokens between them again: memory against computation. */
        long get_checkpoint_interval() const { return checkpoint_interval; }
        void set_checkpoint_interval(long n) { DLIB_CASSERT(n > 0); checkpoint_interval = n; }

        double get_learning_rate_multiplier() const { return learning_rate_multiplier; }
        double get_weight_decay_multiplier() const { return weight_decay_multiplier; }
        void set_learning_rate_multiplier(double val) { learning_rate_multiplier = val; }
        void set_weight_decay_multiplier(double val) { weight_decay_multiplier = val; }

        // The state kept for the next call in the prefill and incremental modes.
        void reset_state()
        {
            state.clear();
            history.clear();
        }
        const tensor& get_state() const { return state; }
        const tensor& get_conv_history() const { return history; }

        inline dpoint map_input_to_output(const dpoint& p) const { return p; }
        inline dpoint map_output_to_input(const dpoint& p) const { return p; }

        /* The blocks of the parameters, for the loaders of trained weights; setup() has run.  Each projection
           is a matrix of its inputs by its outputs, the input rows multiplying it on the left. */
        alias_tensor_instance qkv_weights()
        {
            return alias_tensor(EMBEDDING_DIM_, CONV_CHANNELS)(params, offset_qkv());
        }
        alias_tensor_instance gate_weights() { return alias_tensor(EMBEDDING_DIM_, VALUE_WIDTH)(params, offset_z()); }
        alias_tensor_instance decay_weights()
        {
            return alias_tensor(EMBEDDING_DIM_, 2 * VALUE_HEADS_)(params, offset_ab());
        }
        alias_tensor_instance conv_weights()
        {
            return alias_tensor(CONV_CHANNELS, CONV_KERNEL_)(params, offset_conv());
        }
        alias_tensor_instance decay_rates() { return alias_tensor(1, VALUE_HEADS_)(params, offset_a_log()); }
        alias_tensor_instance step_biases() { return alias_tensor(1, VALUE_HEADS_)(params, offset_dt()); }
        alias_tensor_instance norm_weights() { return alias_tensor(1, 1, 1, VALUE_DIM_)(params, offset_norm()); }
        alias_tensor_instance output_weights()
        {
            return alias_tensor(VALUE_WIDTH, EMBEDDING_DIM_)(params, offset_out());
        }

        template <typename SUBNET>
        void setup(const SUBNET& sub)
        {
            const tensor& x = sub.get_output();
            DLIB_CASSERT(x.k() == 1 && x.nc() == EMBEDDING_DIM_,
                "gated_deltanet expects tensors of shape (batch, 1, tokens, " << EMBEDDING_DIM_ << ")");
            params.set_size(1, total_params());
            dlib::rand rnd(std::rand());
            const double inputs = 1.0 / std::sqrt(static_cast<double>(EMBEDDING_DIM_));
            impl::fill_uniform(params, offset_qkv(), EMBEDDING_DIM_ * CONV_CHANNELS, inputs, rnd);
            impl::fill_uniform(params, offset_z(), EMBEDDING_DIM_ * VALUE_WIDTH, inputs, rnd);
            impl::fill_uniform(params, offset_ab(), EMBEDDING_DIM_ * 2 * VALUE_HEADS_, inputs, rnd);
            impl::fill_uniform(params, offset_conv(), CONV_CHANNELS * CONV_KERNEL_,
                1.0 / std::sqrt(static_cast<double>(CONV_KERNEL_)), rnd);
            impl::fill_uniform(params, offset_out(), VALUE_WIDTH * EMBEDDING_DIM_,
                1.0 / std::sqrt(static_cast<double>(VALUE_WIDTH)), rnd);
            float* p = params.host();
            for (long h = 0; h < VALUE_HEADS_; ++h)
            {
                // Decay rates between 0.01 and 16, steps between 0.001 and 0.1 behind the softplus.
                p[offset_a_log() + h] = static_cast<float>(std::log(0.01 + 15.99 * rnd.get_random_double()));
                const double dt = std::max(1e-4, std::exp(std::log(1e-3) + rnd.get_random_double()
                    * (std::log(1e-1) - std::log(1e-3))));
                p[offset_dt() + h] = static_cast<float>(dt + std::log(-std::expm1(-dt)));
            }
            for (long d = 0; d < VALUE_DIM_; ++d) p[offset_norm() + d] = 0;
            reset_state();
        }

        template <typename SUBNET>
        void forward(const SUBNET& sub, resizable_tensor& output)
        {
            const tensor& x = sub.get_output();
            DLIB_CASSERT(x.k() == 1 && x.nc() == EMBEDDING_DIM_,
                "gated_deltanet expects tensors of shape (batch, 1, tokens, " << EMBEDDING_DIM_ << ")");
            const long B = x.num_samples(), T = x.nr(), N = B * T;
            const auto mode = network_context::get_inference_mode();
            const bool stateful = impl::stateful_mode(mode);
            if (network_context::consume_kv_cache_clear_request() || mode == network_context::inference_mode::prefill
                || (state.size() != 0 && state.num_samples() != B))
                reset_state();

            // The three projections of the input.
            auto xv = alias_tensor(N, EMBEDDING_DIM_)(x);
            qkv_pre.set_size(B, 1, T, CONV_CHANNELS);
            z.set_size(B, 1, T, VALUE_WIDTH);
            raw.set_size(B, 1, T, 2 * VALUE_HEADS_);
            auto qv = alias_tensor(N, CONV_CHANNELS)(qkv_pre);
            auto zv = alias_tensor(N, VALUE_WIDTH)(z);
            auto rv = alias_tensor(N, 2 * VALUE_HEADS_)(raw);
            tt::gemm(0, qv, 1, xv.get(), false, qkv_weights(), false);
            tt::gemm(0, zv, 1, xv.get(), false, gate_weights(), false);
            tt::gemm(0, rv, 1, xv.get(), false, decay_weights(), false);
            // The padding at the start of a sequence enters as zeros, which leave the state at zero.
            has_mask = impl::padding_mask(B, T, mask);
            if (has_mask)
            {
                tt::scale_rows(qv, qv, mask);
                tt::scale_rows(zv, zv, mask);
                tt::scale_rows(rv, rv, mask);
            }

            // The short convolution, its activation, and the gates of the recurrence.
            if (stateful && history.size() != 0) used_history = history;
            else used_history.clear();
            tt::causal_conv1d(qkv, qkv_pre, conv_weights(), 1, true, used_history);
            if (stateful) impl::advance_history(history, qkv_pre, CONV_KERNEL_ - 1);
            gates.copy_size(raw);
            tt::delta_rule_gates(gates, raw, decay_rates(), step_biases());

            // The recurrence, with the states the backward pass starts again from in training.
            has_checkpoints = mode == network_context::inference_mode::training;
            if (stateful && state.size() == 0)
            {
                state.set_size(B, VALUE_HEADS_, KEY_DIM_, VALUE_DIM_);
                state = 0;
            }
            tt::gated_delta_rule(core, stateful ? static_cast<tensor&>(state) : static_cast<tensor&>(no_state),
                checkpoints, qkv, gates, KEY_HEADS_, KEY_DIM_, VALUE_HEADS_, query_scale(), true,
                has_checkpoints ? checkpoint_interval : 0);

            // The normalization of each head, its gate, and the output projection.
            auto heads = alias_tensor(N, VALUE_HEADS_, 1, VALUE_DIM_)(core);
            // The weights of the normalization are kept as their differences from 1, which weight decay draws to 0.
            gamma.set_size(1, 1, 1, VALUE_DIM_);
            tt::affine_transform(gamma, norm_weights(), 1, 1);
            tt::rms_normalize(eps, normed, rms_scale, heads, gamma, true);
            act.copy_size(z);
            if (GATE_ == delta_output_gate::sigmoid) tt::sigmoid(act, z);
            else tt::silu(act, z);
            y.set_size(B, 1, T, VALUE_WIDTH);
            tt::multiply(false, y, alias_tensor(B, 1, T, VALUE_WIDTH)(normed), act);
            output.set_size(B, 1, T, EMBEDDING_DIM_);
            auto ov = alias_tensor(N, EMBEDDING_DIM_)(output);
            tt::gemm(0, ov, 1, alias_tensor(N, VALUE_WIDTH)(y), false, output_weights(), false);
        }

        template <typename SUBNET>
        void backward(const tensor& gradient_input, SUBNET& sub, tensor& params_grad)
        {
            DLIB_CASSERT(has_checkpoints,
                "gated_deltanet computes its gradients after a forward pass in the training mode");
            const tensor& x = sub.get_output();
            const long B = x.num_samples(), T = x.nr(), N = B * T;
            DLIB_CASSERT(gradient_input.num_samples() == B && gradient_input.nr() == T
                && gradient_input.nc() == EMBEDDING_DIM_);
            params_grad = 0;
            auto grad = [&](size_t offset, long rows, long cols) {
                return alias_tensor(rows, cols)(params_grad, offset);
            };
            auto xv = alias_tensor(N, EMBEDDING_DIM_)(x);
            auto gv = alias_tensor(N, EMBEDDING_DIM_)(gradient_input);

            // The output projection, then the gate and the normalization.
            auto yv = alias_tensor(N, VALUE_WIDTH)(y);
            auto dwo = grad(offset_out(), VALUE_WIDTH, EMBEDDING_DIM_);
            tt::gemm(0, dwo, 1, yv, true, gv.get(), false);
            dy.set_size(B, 1, T, VALUE_WIDTH);
            auto dyv = alias_tensor(N, VALUE_WIDTH)(dy);
            tt::gemm(0, dyv, 1, gv.get(), false, output_weights(), true);
            dnormed.copy_size(normed);
            auto dnormed_flat = alias_tensor(B, 1, T, VALUE_WIDTH)(dnormed);
            tt::multiply(false, dnormed_flat, dy, act);
            dz.copy_size(z);
            tt::multiply(false, dz, dy, alias_tensor(B, 1, T, VALUE_WIDTH)(normed));
            if (GATE_ == delta_output_gate::sigmoid) tt::sigmoid_gradient(dz, act, dz);
            else tt::silu_gradient(dz, z, dz);
            dcore.copy_size(core);
            dcore = 0;
            auto heads = alias_tensor(N, VALUE_HEADS_, 1, VALUE_DIM_)(core);
            auto dheads = alias_tensor(N, VALUE_HEADS_, 1, VALUE_DIM_)(dcore);
            auto dgamma = alias_tensor(1, 1, 1, VALUE_DIM_)(params_grad, offset_norm());
            tt::rms_normalize_gradient(dnormed, rms_scale, heads, gamma, dheads, dgamma, dscale, true);

            // The recurrence, its gates and the short convolution.
            dqkv.copy_size(qkv);
            dgates.copy_size(gates);
            tt::gated_delta_rule_gradient(dqkv, dgates, dcore, qkv, gates, checkpoints, KEY_HEADS_, KEY_DIM_,
                VALUE_HEADS_, query_scale(), true, checkpoint_interval);
            draw.copy_size(raw);
            auto da = alias_tensor(1, VALUE_HEADS_)(params_grad, offset_a_log());
            auto ddt = alias_tensor(1, VALUE_HEADS_)(params_grad, offset_dt());
            tt::delta_rule_gates_gradient(draw, da, ddt, dgates, raw, decay_rates(), step_biases());
            dqkv_pre.copy_size(qkv_pre);
            dqkv_pre = 0;
            auto dconv = alias_tensor(CONV_CHANNELS, CONV_KERNEL_)(params_grad, offset_conv());
            tt::causal_conv1d_gradient(dqkv_pre, dconv, dqkv, qkv_pre, conv_weights(), 1, true, used_history);

            // The three projections of the input.
            auto dqv = alias_tensor(N, CONV_CHANNELS)(dqkv_pre);
            auto dzv = alias_tensor(N, VALUE_WIDTH)(dz);
            auto drv = alias_tensor(N, 2 * VALUE_HEADS_)(draw);
            if (has_mask)
            {
                tt::scale_rows(dqv, dqv, mask);
                tt::scale_rows(dzv, dzv, mask);
                tt::scale_rows(drv, drv, mask);
            }
            auto dwqkv = grad(offset_qkv(), EMBEDDING_DIM_, CONV_CHANNELS);
            auto dwz = grad(offset_z(), EMBEDDING_DIM_, VALUE_WIDTH);
            auto dwab = grad(offset_ab(), EMBEDDING_DIM_, 2 * VALUE_HEADS_);
            tt::gemm(0, dwqkv, 1, xv.get(), true, dqv, false);
            tt::gemm(0, dwz, 1, xv.get(), true, dzv, false);
            tt::gemm(0, dwab, 1, xv.get(), true, drv, false);
            auto dx = alias_tensor(N, EMBEDDING_DIM_)(sub.get_gradient_input());
            tt::gemm(1, dx, 1, dqv, false, qkv_weights(), true);
            tt::gemm(1, dx, 1, dzv, false, gate_weights(), true);
            tt::gemm(1, dx, 1, drv, false, decay_weights(), true);
        }

        void clean()
        {
            for (resizable_tensor* t : { &qkv_pre, &qkv, &z, &raw, &gates, &core, &checkpoints, &normed, &rms_scale,
                &act, &y, &mask, &used_history, &dy, &dnormed, &dz, &dcore, &dscale, &dqkv, &dgates, &draw,
                &dqkv_pre })
                t->clear();
            has_checkpoints = false;
            reset_state();
        }

        const tensor& get_layer_params() const { return params; }
        tensor& get_layer_params() { return params; }

        friend void serialize(const gated_deltanet_& item, std::ostream& out)
        {
            serialize("gated_deltanet_", out);
            serialize(EMBEDDING_DIM_, out);
            serialize(KEY_HEADS_, out);
            serialize(KEY_DIM_, out);
            serialize(VALUE_HEADS_, out);
            serialize(VALUE_DIM_, out);
            serialize(CONV_KERNEL_, out);
            serialize(static_cast<int>(GATE_), out);
            serialize(item.params, out);
            serialize(item.eps, out);
            serialize(item.checkpoint_interval, out);
            serialize(item.learning_rate_multiplier, out);
            serialize(item.weight_decay_multiplier, out);
        }

        friend void deserialize(gated_deltanet_& item, std::istream& in)
        {
            std::string version;
            deserialize(version, in);
            if (version != "gated_deltanet_")
                throw serialization_error("Unexpected version '" + version
                    + "' found while deserializing dlib::gated_deltanet_.");
            long e = 0, kh = 0, kd = 0, vh = 0, vd = 0, kernel = 0;
            int gate = 0;
            deserialize(e, in);
            deserialize(kh, in);
            deserialize(kd, in);
            deserialize(vh, in);
            deserialize(vd, in);
            deserialize(kernel, in);
            deserialize(gate, in);
            if (e != EMBEDDING_DIM_ || kh != KEY_HEADS_ || kd != KEY_DIM_ || vh != VALUE_HEADS_ || vd != VALUE_DIM_
                || kernel != CONV_KERNEL_ || gate != static_cast<int>(GATE_))
                throw serialization_error("The gated_deltanet_ read has other dimensions or another gate.");
            deserialize(item.params, in);
            deserialize(item.eps, in);
            deserialize(item.checkpoint_interval, in);
            deserialize(item.learning_rate_multiplier, in);
            deserialize(item.weight_decay_multiplier, in);
            item.clean();
        }

        friend std::ostream& operator<<(std::ostream& out, const gated_deltanet_& item)
        {
            out << "gated_deltanet (embedding=" << EMBEDDING_DIM_ << ", key_heads=" << KEY_HEADS_
                << ", key_dim=" << KEY_DIM_ << ", value_heads=" << VALUE_HEADS_ << ", value_dim=" << VALUE_DIM_
                << ", conv_kernel=" << CONV_KERNEL_
                << ", gate=" << (GATE_ == delta_output_gate::sigmoid ? "sigmoid" : "silu")
                << ", eps=" << item.eps << ", checkpoint_interval=" << item.checkpoint_interval << ")"
                << " learning_rate_mult=" << item.learning_rate_multiplier
                << " weight_decay_mult=" << item.weight_decay_multiplier;
            return out;
        }

        friend void to_xml(const gated_deltanet_& item, std::ostream& out)
        {
            out << "<gated_deltanet embedding='" << EMBEDDING_DIM_ << "' key_heads='" << KEY_HEADS_
                << "' key_dim='" << KEY_DIM_ << "' value_heads='" << VALUE_HEADS_ << "' value_dim='" << VALUE_DIM_
                << "' conv_kernel='" << CONV_KERNEL_
                << "' gate='" << (GATE_ == delta_output_gate::sigmoid ? "sigmoid" : "silu")
                << "' eps='" << item.eps << "' checkpoint_interval='" << item.checkpoint_interval
                << "' learning_rate_mult='" << item.learning_rate_multiplier
                << "' weight_decay_mult='" << item.weight_decay_multiplier << "'>\n";
            out << mat(item.params);
            out << "</gated_deltanet>\n";
        }

    private:
        static float query_scale() { return static_cast<float>(1.0 / std::sqrt(static_cast<double>(KEY_DIM_))); }

        // The blocks of the parameters, in this order.
        static size_t offset_qkv() { return 0; }
        static size_t offset_z() { return offset_qkv() + static_cast<size_t>(EMBEDDING_DIM_) * CONV_CHANNELS; }
        static size_t offset_ab() { return offset_z() + static_cast<size_t>(EMBEDDING_DIM_) * VALUE_WIDTH; }
        static size_t offset_conv() { return offset_ab() + static_cast<size_t>(EMBEDDING_DIM_) * 2 * VALUE_HEADS_; }
        static size_t offset_a_log() { return offset_conv() + static_cast<size_t>(CONV_CHANNELS) * CONV_KERNEL_; }
        static size_t offset_dt() { return offset_a_log() + VALUE_HEADS_; }
        static size_t offset_norm() { return offset_dt() + VALUE_HEADS_; }
        static size_t offset_out() { return offset_norm() + VALUE_DIM_; }
        static size_t total_params() { return offset_out() + static_cast<size_t>(VALUE_WIDTH) * EMBEDDING_DIM_; }

        resizable_tensor params;
        double eps;
        long checkpoint_interval;

        // What the forward pass keeps for the backward pass.
        resizable_tensor qkv_pre, qkv, z, raw, gates, core, checkpoints, gamma, normed, rms_scale, act, y, mask;
        resizable_tensor used_history;
        bool has_checkpoints;
        bool has_mask;
        // What a sequence keeps between calls in the prefill and incremental modes.
        resizable_tensor state, history, no_state;
        // The buffers of the backward pass.
        resizable_tensor dy, dnormed, dz, dcore, dscale, dqkv, dgates, draw, dqkv_pre;

        double learning_rate_multiplier;
        double weight_decay_multiplier;
    };

    template <long EMBEDDING_DIM, long KEY_HEADS, long KEY_DIM, long VALUE_HEADS, long VALUE_DIM, typename SUBNET>
    using gated_deltanet = add_layer<gated_deltanet_<EMBEDDING_DIM, KEY_HEADS, KEY_DIM, VALUE_HEADS, VALUE_DIM>,
        SUBNET>;


// ----------------------------------------------------------------------------------------

    template <
        long EMBEDDING_DIM_,
        long HEADS_,
        long CHANNELS_,
        long STATE_,
        long RANK_,
        long ROTATED_
        >
    class mamba3_
    {
        static_assert(EMBEDDING_DIM_ > 0 && HEADS_ > 0 && CHANNELS_ > 0 && RANK_ > 0, "invalid mamba3_ geometry");
        static_assert(STATE_ >= 2 && STATE_ % 2 == 0, "the state of a channel holds an even number of values");
        static_assert(ROTATED_ >= 0 && ROTATED_ <= STATE_ / 2, "at most half the values of a state turn");

    public:
        static constexpr long EMBEDDING_DIM = EMBEDDING_DIM_;
        static constexpr long HEADS = HEADS_;
        static constexpr long CHANNELS = CHANNELS_;
        static constexpr long STATE = STATE_;
        static constexpr long RANK = RANK_;
        static constexpr long ROTATED = ROTATED_;
        // Per token: for each head, P gates, P inputs, a step, a decay and a trapezoid weight.
        static constexpr long HEAD_INPUTS = 2 * CHANNELS_ + 3;
        static constexpr long INPUTS = HEADS_ * HEAD_INPUTS;
        // Per token, shared by the heads: R input rows and R output rows of N values, then S turns.
        static constexpr long ROWS = 2 * RANK_ * STATE_;
        static constexpr long DYNAMICS = ROWS + ROTATED_;
        static constexpr long OUTPUTS = HEADS_ * CHANNELS_;
        static constexpr long STATE_SIZE = HEADS_ * ROTATED_ + HEADS_ * CHANNELS_ * STATE_ +
            HEADS_ * RANK_ * STATE_ + HEADS_ * CHANNELS_;

        explicit mamba3_(double eps_ = 1e-5, long checkpoint_interval_ = 32) :
            eps(eps_), checkpoint_interval(checkpoint_interval_), learning_rate_multiplier(1), weight_decay_multiplier(1)
        {
            DLIB_CASSERT(eps > 0 && checkpoint_interval > 0);
        }

        mamba3_(const mamba3_& item) :
            params(item.params), eps(item.eps), checkpoint_interval(item.checkpoint_interval),
            learning_rate_multiplier(item.learning_rate_multiplier), weight_decay_multiplier(item.weight_decay_multiplier)
        {
            // A copy keeps the parameters; the states of the sequences and what a pass kept start empty.
        }

        mamba3_& operator=(const mamba3_& item)
        {
            if (this == &item) return *this;
            params = item.params;
            eps = item.eps;
            checkpoint_interval = item.checkpoint_interval;
            learning_rate_multiplier = item.learning_rate_multiplier;
            weight_decay_multiplier = item.weight_decay_multiplier;
            reset_state();
            return *this;
        }

        double get_eps() const { return eps; }
        long get_checkpoint_interval() const { return checkpoint_interval; }
        double get_learning_rate_multiplier() const { return learning_rate_multiplier; }
        double get_weight_decay_multiplier() const { return weight_decay_multiplier; }
        void set_learning_rate_multiplier(double val) { learning_rate_multiplier = val; }
        void set_weight_decay_multiplier(double val) { weight_decay_multiplier = val; }

        void reset_state() { state.clear(); }
        const tensor& get_state() const { return state; }

        inline dpoint map_input_to_output(const dpoint& p) const { return p; }
        inline dpoint map_output_to_input(const dpoint& p) const { return p; }

        // The blocks of the parameters, in the layout tt::mamba3_step() reads; setup() has run.
        alias_tensor_instance input_weights() { return alias_tensor(EMBEDDING_DIM_, INPUTS)(params, offset_in()); }
        alias_tensor_instance dynamics_weights() { return alias_tensor(EMBEDDING_DIM_, DYNAMICS)(params, offset_dyn()); }
        alias_tensor_instance output_weights() { return alias_tensor(OUTPUTS, EMBEDDING_DIM_)(params, offset_out()); }
        alias_tensor_instance norm_weights() { return alias_tensor(1, 2 * STATE_)(params, offset_norms()); }
        alias_tensor_instance row_biases() { return alias_tensor(1, 2 * HEADS_ * RANK_ * STATE_)(params, offset_bias()); }
        alias_tensor_instance head_constants() { return alias_tensor(1, 2 * HEADS_)(params, offset_misc()); }
        alias_tensor_instance channel_factors() { return alias_tensor(1, 2 * HEADS_ * RANK_ * CHANNELS_)(params, offset_mxz()); }
        alias_tensor_instance output_factors() { return alias_tensor(1, HEADS_ * RANK_ * CHANNELS_)(params, offset_mo()); }

        template <typename SUBNET>
        void setup(const SUBNET& sub)
        {
            const tensor& x = sub.get_output();
            DLIB_CASSERT(x.k() == 1 && x.nc() == EMBEDDING_DIM_,
                "mamba3 expects tensors of shape (batch, 1, tokens, " << EMBEDDING_DIM_ << ")");
            params.set_size(1, total_params());
            dlib::rand rnd(std::rand());
            const double inputs = 1.0 / std::sqrt(static_cast<double>(EMBEDDING_DIM_));
            impl::fill_uniform(params, offset_in(), EMBEDDING_DIM_ * INPUTS, inputs, rnd);
            impl::fill_uniform(params, offset_dyn(), EMBEDDING_DIM_ * DYNAMICS, inputs, rnd);
            impl::fill_uniform(params, offset_out(), OUTPUTS * EMBEDDING_DIM_, 1.0 / std::sqrt(static_cast<double>(OUTPUTS)), rnd);
            float* p = params.host();
            for (long n = 0; n < 2 * STATE_; ++n) p[offset_norms() + n] = 1;
            for (long i = 0; i < 2 * HEADS_ * RANK_ * STATE_; ++i) p[offset_bias() + i] = 1;
            for (long h = 0; h < HEADS_; ++h)
            {
                // Steps between 0.001 and 0.1 behind the softplus, and a direct path of one.
                const double dt = std::exp(std::log(1e-3) + rnd.get_random_double() * (std::log(1e-1) - std::log(1e-3)));
                p[offset_misc() + h] = static_cast<float>(dt + std::log(-std::expm1(-dt)));
                p[offset_misc() + HEADS_ + h] = 1;
            }
            for (long i = 0; i < 2 * HEADS_ * RANK_ * CHANNELS_; ++i) p[offset_mxz() + i] = 1;
            for (long i = 0; i < HEADS_ * RANK_ * CHANNELS_; ++i) p[offset_mo() + i] = 1.0f / RANK_;
            reset_state();
        }

        template <typename SUBNET>
        void forward(const SUBNET& sub, resizable_tensor& output)
        {
            const tensor& x = sub.get_output();
            DLIB_CASSERT(x.k() == 1 && x.nc() == EMBEDDING_DIM_,
                "mamba3 expects tensors of shape (batch, 1, tokens, " << EMBEDDING_DIM_ << ")");
            const long B = x.num_samples(), T = x.nr(), NT = B * T;
            const auto mode = network_context::get_inference_mode();
            const bool stateful = impl::stateful_mode(mode);
            if (network_context::consume_kv_cache_clear_request() || mode == network_context::inference_mode::prefill
                || (state.size() != 0 && state.num_samples() != B))
                reset_state();

            // The two input projections; the padding at the start of a sequence enters as zeros, which
            // leave the states at zero and the angles where they are.
            auto xv = alias_tensor(NT, EMBEDDING_DIM_)(x);
            inp.set_size(B, 1, T, INPUTS);
            dyn.set_size(B, 1, T, DYNAMICS);
            auto iv = alias_tensor(NT, INPUTS)(inp);
            auto dv = alias_tensor(NT, DYNAMICS)(dyn);
            tt::gemm(0, iv, 1, xv.get(), false, input_weights(), false);
            tt::gemm(0, dv, 1, xv.get(), false, dynamics_weights(), false);
            has_mask = impl::padding_mask(B, T, mask);
            if (has_mask)
            {
                tt::scale_rows(iv, iv, mask);
                tt::scale_rows(dv, dv, mask);
            }

            /* The recurrence, through tt::mamba3_step(): in training it keeps the states at the start of every
               run of checkpoint_interval tokens for the backward pass; in the prefill and incremental modes the
               sequences continue from the states of the layer. */
            y.set_size(B, 1, T, OUTPUTS);
            trained = mode == network_context::inference_mode::training;
            if (stateful && !trained)
            {
                if (state.size() == 0)
                {
                    state.set_size(B, STATE_SIZE);
                    state = 0;
                }
                tt::mamba3_step(y, state, inp, dyn, norm_weights(), row_biases(), head_constants(), channel_factors(),
                    output_factors(), static_cast<float>(eps));
            }
            else
            {
                start.set_size(B, STATE_SIZE);
                start = 0;
                tt::mamba3_step(y, start, checkpoints, trained ? checkpoint_interval : 0, inp, dyn, norm_weights(),
                    row_biases(), head_constants(), channel_factors(), output_factors(), static_cast<float>(eps));
            }

            output.set_size(B, 1, T, EMBEDDING_DIM_);
            auto ov = alias_tensor(NT, EMBEDDING_DIM_)(output);
            tt::gemm(0, ov, 1, alias_tensor(NT, OUTPUTS)(y), false, output_weights(), false);
        }

        template <typename SUBNET>
        void backward(const tensor& gradient_input, SUBNET& sub, tensor& params_grad)
        {
            DLIB_CASSERT(trained, "mamba3: backward() needs a forward() in the training mode of network_context");
            const tensor& x = sub.get_output();
            const long B = x.num_samples(), T = x.nr(), NT = B * T;
            auto xv = alias_tensor(NT, EMBEDDING_DIM_)(x);
            params_grad = 0;

            // The output projection.
            auto gv = alias_tensor(NT, EMBEDDING_DIM_)(gradient_input);
            auto pg_out = alias_tensor(OUTPUTS, EMBEDDING_DIM_)(params_grad, offset_out());
            tt::gemm(0, pg_out, 1, alias_tensor(NT, OUTPUTS)(y), true, gv.get(), false);
            dy.set_size(B, 1, T, OUTPUTS);
            auto dyv = alias_tensor(NT, OUTPUTS)(dy);
            tt::gemm(0, dyv, 1, gv.get(), false, output_weights(), true);

            // The recurrence, back in time, run by run from the checkpoints of the forward pass.
            dinp.set_size(B, 1, T, INPUTS);
            ddyn.set_size(B, 1, T, DYNAMICS);
            auto g_norms = alias_tensor(1, 2 * STATE_)(params_grad, offset_norms());
            auto g_bias = alias_tensor(1, 2 * HEADS_ * RANK_ * STATE_)(params_grad, offset_bias());
            auto g_misc = alias_tensor(1, 2 * HEADS_)(params_grad, offset_misc());
            auto g_mxz = alias_tensor(1, 2 * HEADS_ * RANK_ * CHANNELS_)(params_grad, offset_mxz());
            auto g_mo = alias_tensor(1, HEADS_ * RANK_ * CHANNELS_)(params_grad, offset_mo());
            tt::mamba3_step_gradient(dinp, ddyn, g_norms, g_bias, g_misc, g_mxz, g_mo, dy, checkpoints,
                checkpoint_interval, inp, dyn, norm_weights(), row_biases(), head_constants(), channel_factors(),
                output_factors(), static_cast<float>(eps));

            // The input projections, through the mask of the padding.
            auto iv = alias_tensor(NT, INPUTS)(dinp);
            auto dv = alias_tensor(NT, DYNAMICS)(ddyn);
            if (has_mask)
            {
                tt::scale_rows(iv, iv, mask);
                tt::scale_rows(dv, dv, mask);
            }
            auto pg_in = alias_tensor(EMBEDDING_DIM_, INPUTS)(params_grad, offset_in());
            auto pg_dyn = alias_tensor(EMBEDDING_DIM_, DYNAMICS)(params_grad, offset_dyn());
            tt::gemm(0, pg_in, 1, xv.get(), true, iv, false);
            tt::gemm(0, pg_dyn, 1, xv.get(), true, dv, false);
            auto gx = alias_tensor(NT, EMBEDDING_DIM_)(sub.get_gradient_input());
            tt::gemm(1, gx, 1, iv, false, input_weights(), true);
            tt::gemm(1, gx, 1, dv, false, dynamics_weights(), true);
        }

        const tensor& get_layer_params() const { return params; }
        tensor& get_layer_params() { return params; }

        void clean()
        {
            inp.clear(); dyn.clear(); y.clear(); mask.clear(); checkpoints.clear(); start.clear();
            dy.clear(); dinp.clear(); ddyn.clear();
        }

        friend void serialize(const mamba3_& item, std::ostream& out)
        {
            serialize("mamba3_", out);
            serialize(EMBEDDING_DIM_, out);
            serialize(HEADS_, out);
            serialize(CHANNELS_, out);
            serialize(STATE_, out);
            serialize(RANK_, out);
            serialize(ROTATED_, out);
            serialize(item.params, out);
            serialize(item.eps, out);
            serialize(item.checkpoint_interval, out);
            serialize(item.learning_rate_multiplier, out);
            serialize(item.weight_decay_multiplier, out);
        }

        friend void deserialize(mamba3_& item, std::istream& in)
        {
            std::string version;
            deserialize(version, in);
            if (version != "mamba3_")
                throw serialization_error("Unexpected version '" + version + "' while deserializing mamba3_");
            long geometry[6] = { 0, 0, 0, 0, 0, 0 };
            for (long& g : geometry) deserialize(g, in);
            if (geometry[0] != EMBEDDING_DIM_ || geometry[1] != HEADS_ || geometry[2] != CHANNELS_ ||
                geometry[3] != STATE_ || geometry[4] != RANK_ || geometry[5] != ROTATED_)
                throw serialization_error("mamba3_: the layer was saved with another geometry");
            deserialize(item.params, in);
            deserialize(item.eps, in);
            deserialize(item.checkpoint_interval, in);
            deserialize(item.learning_rate_multiplier, in);
            deserialize(item.weight_decay_multiplier, in);
            if (item.params.size() != 0 && item.params.size() != total_params())
                throw serialization_error("mamba3_: wrong number of parameters");
            if (!(item.eps > 0) || item.checkpoint_interval <= 0)
                throw serialization_error("mamba3_: invalid settings");
            item.reset_state();
        }

        friend std::ostream& operator<<(std::ostream& out, const mamba3_& item)
        {
            out << "mamba3 (heads=" << HEADS_ << ", channels=" << CHANNELS_ << ", state=" << STATE_ << ", rank=" << RANK_
                << ", rotated=" << ROTATED_ << ")" << " learning_rate_mult=" << item.learning_rate_multiplier
                << " weight_decay_mult=" << item.weight_decay_multiplier;
            return out;
        }

        friend void to_xml(const mamba3_& item, std::ostream& out)
        {
            out << "<mamba3 heads='" << HEADS_ << "' channels='" << CHANNELS_ << "' state='" << STATE_ << "' rank='"
                << RANK_ << "' rotated='" << ROTATED_ << "' eps='" << item.eps << "'/>\n";
        }

    private:
        static size_t offset_in() { return 0; }
        static size_t offset_dyn() { return offset_in() + static_cast<size_t>(EMBEDDING_DIM_) * INPUTS; }
        static size_t offset_out() { return offset_dyn() + static_cast<size_t>(EMBEDDING_DIM_) * DYNAMICS; }
        static size_t offset_norms() { return offset_out() + static_cast<size_t>(OUTPUTS) * EMBEDDING_DIM_; }
        static size_t offset_bias() { return offset_norms() + 2 * STATE_; }
        static size_t offset_misc() { return offset_bias() + 2 * HEADS_ * RANK_ * STATE_; }
        static size_t offset_mxz() { return offset_misc() + 2 * HEADS_; }
        static size_t offset_mo() { return offset_mxz() + 2 * HEADS_ * RANK_ * CHANNELS_; }
        static size_t total_params() { return offset_mo() + HEADS_ * RANK_ * CHANNELS_; }

        resizable_tensor params;
        double eps;
        long checkpoint_interval;
        double learning_rate_multiplier;
        double weight_decay_multiplier;

        // What the forward pass keeps for the backward pass, and the state a pass starts from.
        resizable_tensor inp, dyn, y, mask, checkpoints, start;
        bool has_mask = false;
        bool trained = false;
        // What a sequence keeps between calls in the prefill and incremental modes.
        resizable_tensor state;
        // The buffers of the backward pass.
        resizable_tensor dy, dinp, ddyn;
    };

    template <long EMBEDDING_DIM, long HEADS, long CHANNELS, long STATE, long RANK, long ROTATED, typename SUBNET>
    using mamba3 = add_layer<mamba3_<EMBEDDING_DIM, HEADS, CHANNELS, STATE, RANK, ROTATED>, SUBNET>;

// ----------------------------------------------------------------------------------------

}

#endif // DLIB_DNN_LINEAR_ATTENTION_H_
