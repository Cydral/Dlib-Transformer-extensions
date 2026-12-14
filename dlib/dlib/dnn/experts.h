// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef DLIB_DNN_EXPERTS_H_
#define DLIB_DNN_EXPERTS_H_

#include "experts_abstract.h"
#include "core.h"
#include "network_context.h"
#include "../cuda/tensor_tools.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <vector>

namespace dlib
{

// ----------------------------------------------------------------------------------------

    enum class expert_gating
    {
        sigmoid,
        softmax
    };

    enum class expert_activation
    {
        squared_relu,
        swiglu
    };

// ----------------------------------------------------------------------------------------

    template <
        long EMBEDDING_DIM_,
        long NUM_EXPERTS_,
        long TOP_K_,
        long EXPERT_HIDDEN_,
        long LATENT_DIM_,
        expert_gating GATING_,
        expert_activation ACTIVATION_
        >
    class routed_experts_
    {
    public:
        static constexpr long EMBEDDING_DIM = EMBEDDING_DIM_;
        static constexpr long NUM_EXPERTS = NUM_EXPERTS_;
        static constexpr long TOP_K = TOP_K_;
        static constexpr long EXPERT_HIDDEN = EXPERT_HIDDEN_;
        static constexpr long LATENT_DIM = LATENT_DIM_;
        static constexpr expert_gating GATING = GATING_;
        static constexpr expert_activation ACTIVATION = ACTIVATION_;
        // The width the experts read and write: that of the latent space when there is one.
        static constexpr long EXPERT_DIM = LATENT_DIM_ > 0 ? LATENT_DIM_ : EMBEDDING_DIM_;
        static constexpr bool GATED = ACTIVATION_ == expert_activation::swiglu;
        // The matrices of an expert: up, the gate of a gated unit, then down.
        static constexpr long EXPERT_PARAMS = (GATED ? 3 : 2) * EXPERT_DIM * EXPERT_HIDDEN_;

        static_assert(EMBEDDING_DIM_ > 0 && NUM_EXPERTS_ > 0 && EXPERT_HIDDEN_ > 0, "invalid sizes of the experts");
        static_assert(TOP_K_ > 0 && TOP_K_ <= NUM_EXPERTS_ && TOP_K_ <= 64,
            "TOP_K must lie in [1, min(NUM_EXPERTS, 64)]");
        static_assert(NUM_EXPERTS_ <= 1024, "the router ranks at most 1024 experts");
        static_assert(LATENT_DIM_ >= 0, "LATENT_DIM is 0 or the width of the latent space");

        routed_experts_(
        ) :
            learning_rate_multiplier(1),
            weight_decay_multiplier(1),
            normalize(true),
            weights_scale(1),
            balance_loss_weight(0),
            bias_update_rate(0)
        {
        }

        double get_learning_rate_multiplier() const { return learning_rate_multiplier; }
        double get_weight_decay_multiplier() const { return weight_decay_multiplier; }
        void set_learning_rate_multiplier(double val) { learning_rate_multiplier = val; }
        void set_weight_decay_multiplier(double val) { weight_decay_multiplier = val; }

        bool get_normalize() const { return normalize; }
        void set_normalize(bool val) { normalize = val; }
        float get_weights_scale() const { return weights_scale; }
        void set_weights_scale(float val) { weights_scale = val; }

        double get_balance_loss_weight() const { return balance_loss_weight; }
        void set_balance_loss_weight(double val)
        {
            DLIB_CASSERT(val >= 0);
            balance_loss_weight = val;
        }

        double get_bias_update_rate() const { return bias_update_rate; }
        void set_bias_update_rate(double val)
        {
            DLIB_CASSERT(val >= 0);
            bias_update_rate = val;
        }

        const tensor& get_selection_bias() const { return selection_bias; }
        tensor& get_selection_bias()
        {
            if (selection_bias.size() == 0)
            {
                selection_bias.set_size(1, NUM_EXPERTS);
                selection_bias = 0;
            }
            return selection_bias;
        }

        // The share of the choices each expert received in the last pass.
        const std::vector<float>& get_load() const { return load; }

        /* The value of the loss that balances the experts, over the last pass: the weight times
           NUM_EXPERTS times the sum over the experts of their share of the choices and their mean
           score. Its gradient reached the router in the backward pass. */
        double get_balance_loss() const
        {
            if (scores.size() == 0 || load.empty()) return 0;
            const long n = scores.num_samples();
            const float* s = scores.host();
            double sum = 0;
            for (long e = 0; e < NUM_EXPERTS; ++e)
            {
                double mean = 0;
                for (long t = 0; t < n; ++t) mean += s[t * NUM_EXPERTS + e];
                sum += load[static_cast<size_t>(e)] * mean / std::max<long>(1, n);
            }
            return balance_loss_weight * NUM_EXPERTS * sum;
        }

        // Where the blocks lie in the parameters, for the loaders of trained weights.
        static constexpr size_t router_offset() { return 0; }
        static constexpr size_t latent_down_offset() { return static_cast<size_t>(EMBEDDING_DIM * NUM_EXPERTS); }
        static constexpr size_t latent_up_offset()
        {
            return latent_down_offset() + static_cast<size_t>(LATENT_DIM > 0 ? EMBEDDING_DIM * LATENT_DIM : 0);
        }
        static constexpr size_t experts_offset()
        {
            return latent_up_offset() + static_cast<size_t>(LATENT_DIM > 0 ? LATENT_DIM * EMBEDDING_DIM : 0);
        }
        static constexpr size_t expert_up_offset(long e)
        {
            return experts_offset() + static_cast<size_t>(e) * static_cast<size_t>(EXPERT_PARAMS);
        }
        static constexpr size_t expert_gate_offset(long e)
        {
            return expert_up_offset(e) + static_cast<size_t>(EXPERT_DIM * EXPERT_HIDDEN);
        }
        static constexpr size_t expert_down_offset(long e)
        {
            return expert_up_offset(e) + static_cast<size_t>((GATED ? 2 : 1) * EXPERT_DIM * EXPERT_HIDDEN);
        }
        static constexpr size_t parameter_count()
        {
            return experts_offset() + static_cast<size_t>(NUM_EXPERTS) * static_cast<size_t>(EXPERT_PARAMS);
        }

        template <typename SUBNET>
        void setup (const SUBNET& sub)
        {
            DLIB_CASSERT(sub.get_output().nc() == EMBEDDING_DIM,
                "routed_experts: the input has " << sub.get_output().nc() << " values per row, EMBEDDING_DIM is "
                << EMBEDDING_DIM);
            params.set_size(1, static_cast<long>(parameter_count()));
            dlib::rand rnd(std::rand());
            fill_block(rnd, router_offset(), EMBEDDING_DIM, NUM_EXPERTS);
            if (LATENT_DIM > 0)
            {
                fill_block(rnd, latent_down_offset(), EMBEDDING_DIM, LATENT_DIM);
                fill_block(rnd, latent_up_offset(), LATENT_DIM, EMBEDDING_DIM);
            }
            for (long e = 0; e < NUM_EXPERTS; ++e)
            {
                fill_block(rnd, expert_up_offset(e), EXPERT_DIM, EXPERT_HIDDEN);
                if (GATED) fill_block(rnd, expert_gate_offset(e), EXPERT_DIM, EXPERT_HIDDEN);
                fill_block(rnd, expert_down_offset(e), EXPERT_HIDDEN, EXPERT_DIM);
            }
            get_selection_bias();
        }

        template <typename SUBNET>
        void forward(const SUBNET& sub, resizable_tensor& output)
        {
            const tensor& x = sub.get_output();
            DLIB_CASSERT(x.nc() == EMBEDDING_DIM);
            const long n = static_cast<long>(x.size()) / EMBEDDING_DIM;
            const long m = n * TOP_K;
            output.copy_size(x);
            if (n == 0) return;
            get_selection_bias();

            alias_tensor rows_d(n, EMBEDDING_DIM);
            auto x_rows = rows_d(const_cast<tensor&>(x), 0);
            auto out_rows = rows_d(output, 0);

            // The router: a score of each expert for each row, then the choice of the TOP_K best.
            logits.set_size(n, NUM_EXPERTS);
            tt::gemm(0, logits, 1, x_rows, false, block(params, router_offset(), EMBEDDING_DIM, NUM_EXPERTS), false);
            scores.copy_size(logits);
            if (GATING == expert_gating::sigmoid) tt::sigmoid(scores, logits);
            else tt::softmax(scores, logits);
            picks.set_size(m);
            weights.set_size(m);
            tt::expert_select(picks, weights, scores, selection_bias, TOP_K, normalize, weights_scale);

            /* The one place the host waits for the device in this pass: the choices of the rows,
               m integers, from which the host sorts the rows by expert. The tensors of indices it
               writes go to the device on their first use there. */
            sort_choices(n);

            // What the experts read: the rows themselves, or their projection to the latent space.
            const tensor* expert_input = &x;
            if (LATENT_DIM > 0)
            {
                latent.set_size(n, EXPERT_DIM);
                tt::gemm(0, latent, 1, x_rows, false, block(params, latent_down_offset(), EMBEDDING_DIM, LATENT_DIM),
                    false);
                expert_input = &latent;
            }
            gathered.set_size(m, EXPERT_DIM);
            tt::gather_rows(gathered, *expert_input, sorted_rows);

            up.set_size(m, EXPERT_HIDDEN);
            if (GATED) gate.set_size(m, EXPERT_HIDDEN);
            for (long e = 0; e < NUM_EXPERTS; ++e)
            {
                const long c = counts[static_cast<size_t>(e)];
                if (c == 0) continue;
                const long first = offsets[static_cast<size_t>(e)];
                auto in_e = rows_view(gathered, first, c, EXPERT_DIM);
                auto up_e = rows_view(up, first, c, EXPERT_HIDDEN);
                tt::gemm(0, up_e, 1, in_e, false, block(params, expert_up_offset(e), EXPERT_DIM, EXPERT_HIDDEN), false);
                if (GATED)
                {
                    auto gate_e = rows_view(gate, first, c, EXPERT_HIDDEN);
                    tt::gemm(0, gate_e, 1, in_e, false, block(params, expert_gate_offset(e), EXPERT_DIM, EXPERT_HIDDEN),
                        false);
                }
            }
            activated.copy_size(up);
            if (GATED)
            {
                tt::silu(activated, gate);
                tt::multiply(false, activated, activated, up);
            }
            else
            {
                memcpy(activated, up);
                tt::squared_relu(activated);
            }
            produced.set_size(m, EXPERT_DIM);
            for (long e = 0; e < NUM_EXPERTS; ++e)
            {
                const long c = counts[static_cast<size_t>(e)];
                if (c == 0) continue;
                const long first = offsets[static_cast<size_t>(e)];
                auto act_e = rows_view(activated, first, c, EXPERT_HIDDEN);
                auto out_e = rows_view(produced, first, c, EXPERT_DIM);
                tt::gemm(0, out_e, 1, act_e, false, block(params, expert_down_offset(e), EXPERT_HIDDEN, EXPERT_DIM),
                    false);
            }

            // Back to the order of the rows, each row weighing the outputs of its experts.
            by_slot.set_size(m, EXPERT_DIM);
            tt::gather_rows(by_slot, produced, slot_positions);
            if (LATENT_DIM > 0)
            {
                mixed.set_size(n, EXPERT_DIM);
                tt::mix_rows(mixed, by_slot, weights, TOP_K);
                tt::gemm(0, out_rows, 1, mixed, false, block(params, latent_up_offset(), LATENT_DIM, EMBEDDING_DIM),
                    false);
            }
            else
            {
                tt::mix_rows(output, by_slot, weights, TOP_K);
            }
        }

        template <typename SUBNET>
        void backward(const tensor& gradient_input, SUBNET& sub, tensor& params_grad)
        {
            const tensor& x = sub.get_output();
            tensor& dx = sub.get_gradient_input();
            const long n = static_cast<long>(x.size()) / EMBEDDING_DIM;
            const long m = n * TOP_K;
            params_grad = 0;
            if (n == 0) return;
            DLIB_CASSERT(picks.size() == static_cast<size_t>(m), "backward() must follow the forward() of its batch");

            alias_tensor rows_d(n, EMBEDDING_DIM);
            auto x_rows = rows_d(const_cast<tensor&>(x), 0);
            auto dx_rows = rows_d(dx, 0);
            auto go_rows = rows_d(const_cast<tensor&>(gradient_input), 0);

            // The mixture, from the latent space back when there is one.
            const tensor* d_mixed = &gradient_input;
            if (LATENT_DIM > 0)
            {
                auto dw_up = block(params_grad, latent_up_offset(), LATENT_DIM, EMBEDDING_DIM);
                tt::gemm(0, dw_up, 1, mixed, true, go_rows, false);
                mixed_grad.set_size(n, EXPERT_DIM);
                tt::gemm(0, mixed_grad, 1, go_rows, false, block(params, latent_up_offset(), LATENT_DIM, EMBEDDING_DIM),
                    true);
                d_mixed = &mixed_grad;
            }
            by_slot_grad.copy_size(by_slot);
            weights_grad.copy_size(weights);
            tt::mix_rows_gradient(by_slot_grad, weights_grad, *d_mixed, by_slot, weights, TOP_K);
            produced_grad.copy_size(produced);
            tt::gather_rows(produced_grad, by_slot_grad, sorted_slots);

            // The second matrix of each expert, then its activation, then its first matrices.
            activated_grad.copy_size(activated);
            for (long e = 0; e < NUM_EXPERTS; ++e)
            {
                const long c = counts[static_cast<size_t>(e)];
                if (c == 0) continue;
                const long first = offsets[static_cast<size_t>(e)];
                auto act_e = rows_view(activated, first, c, EXPERT_HIDDEN);
                auto dout_e = rows_view(produced_grad, first, c, EXPERT_DIM);
                auto dact_e = rows_view(activated_grad, first, c, EXPERT_HIDDEN);
                auto dw_down = block(params_grad, expert_down_offset(e), EXPERT_HIDDEN, EXPERT_DIM);
                tt::gemm(0, dw_down, 1, act_e, true, dout_e, false);
                tt::gemm(0, dact_e, 1, dout_e, false, block(params, expert_down_offset(e), EXPERT_HIDDEN, EXPERT_DIM),
                    true);
            }
            up_grad.copy_size(up);
            if (GATED)
            {
                // activated = silu(gate)*up
                gate_grad.copy_size(gate);
                tt::silu(up_grad, gate);
                tt::multiply(false, up_grad, up_grad, activated_grad);
                tt::multiply(false, gate_grad, activated_grad, up);
                tt::silu_gradient(gate_grad, gate, gate_grad);
            }
            else
            {
                memcpy(up_grad, activated_grad);
                tt::squared_relu_gradient(up_grad, activated, up_grad);
            }
            gathered_grad.copy_size(gathered);
            for (long e = 0; e < NUM_EXPERTS; ++e)
            {
                const long c = counts[static_cast<size_t>(e)];
                if (c == 0) continue;
                const long first = offsets[static_cast<size_t>(e)];
                auto in_e = rows_view(gathered, first, c, EXPERT_DIM);
                auto din_e = rows_view(gathered_grad, first, c, EXPERT_DIM);
                auto dup_e = rows_view(up_grad, first, c, EXPERT_HIDDEN);
                auto dw_up = block(params_grad, expert_up_offset(e), EXPERT_DIM, EXPERT_HIDDEN);
                tt::gemm(0, dw_up, 1, in_e, true, dup_e, false);
                tt::gemm(0, din_e, 1, dup_e, false, block(params, expert_up_offset(e), EXPERT_DIM, EXPERT_HIDDEN),
                    true);
                if (GATED)
                {
                    auto dgate_e = rows_view(gate_grad, first, c, EXPERT_HIDDEN);
                    auto dw_gate = block(params_grad, expert_gate_offset(e), EXPERT_DIM, EXPERT_HIDDEN);
                    tt::gemm(0, dw_gate, 1, in_e, true, dgate_e, false);
                    tt::gemm(1, din_e, 1, dgate_e, false,
                        block(params, expert_gate_offset(e), EXPERT_DIM, EXPERT_HIDDEN), true);
                }
            }

            // The rows each expert read, added up row by row.
            input_grad.set_size(n, EXPERT_DIM);
            input_grad = 0;
            tt::scatter_add_rows(input_grad, gathered_grad, sorted_rows);
            if (LATENT_DIM > 0)
            {
                auto dw_down = block(params_grad, latent_down_offset(), EMBEDDING_DIM, LATENT_DIM);
                tt::gemm(0, dw_down, 1, x_rows, true, input_grad, false);
                tt::gemm(1, dx_rows, 1, input_grad, false,
                    block(params, latent_down_offset(), EMBEDDING_DIM, LATENT_DIM), true);
            }
            else
            {
                tt::add(dx_rows, dx_rows, input_grad);
            }

            // The router: the weights of the chosen experts, and the balance of the experts.
            scores_grad.copy_size(scores);
            tt::expert_select_gradient(scores_grad, weights_grad, scores, picks, balance, normalize, weights_scale);
            if (GATING == expert_gating::sigmoid) tt::sigmoid_gradient(scores_grad, scores, scores_grad);
            else tt::softmax_gradient(scores_grad, scores, scores_grad);
            auto dw_router = block(params_grad, router_offset(), EMBEDDING_DIM, NUM_EXPERTS);
            tt::gemm(0, dw_router, 1, x_rows, true, scores_grad, false);
            tt::gemm(1, dx_rows, 1, scores_grad, false, block(params, router_offset(), EMBEDDING_DIM, NUM_EXPERTS),
                true);

            // A training pass ends here: the selection bias follows the load of this batch.
            update_selection_bias(m);
        }

        const tensor& get_layer_params() const { return params; }
        tensor& get_layer_params() { return params; }

        inline dpoint map_input_to_output (const dpoint& p) const { return p; }
        inline dpoint map_output_to_input (const dpoint& p) const { return p; }

        // Drops what only lives between a forward pass and its backward pass.
        void clean()
        {
            logits.clear(); scores.clear(); picks.clear(); weights.clear();
            latent.clear(); gathered.clear(); up.clear(); gate.clear(); activated.clear();
            produced.clear(); by_slot.clear(); mixed.clear();
            sorted_rows.clear(); slot_positions.clear(); sorted_slots.clear(); balance.clear();
            mixed_grad.clear(); by_slot_grad.clear(); weights_grad.clear(); produced_grad.clear();
            activated_grad.clear(); up_grad.clear(); gate_grad.clear(); gathered_grad.clear();
            input_grad.clear(); scores_grad.clear();
        }

        friend void serialize(const routed_experts_& item, std::ostream& out)
        {
            serialize("routed_experts_", out);
            const long dims[5] = { EMBEDDING_DIM_, NUM_EXPERTS_, TOP_K_, EXPERT_HIDDEN_, LATENT_DIM_ };
            for (long d : dims) serialize(d, out);
            serialize(static_cast<int>(GATING_), out);
            serialize(static_cast<int>(ACTIVATION_), out);
            serialize(item.params, out);
            serialize(item.selection_bias, out);
            serialize(item.normalize, out);
            serialize(item.weights_scale, out);
            serialize(item.balance_loss_weight, out);
            serialize(item.bias_update_rate, out);
            serialize(item.learning_rate_multiplier, out);
            serialize(item.weight_decay_multiplier, out);
        }

        friend void deserialize(routed_experts_& item, std::istream& in)
        {
            std::string version;
            deserialize(version, in);
            if (version != "routed_experts_")
                throw serialization_error("Unexpected version '" + version
                    + "' found while deserializing dlib::routed_experts_.");
            long dims[5];
            int kinds[2];
            for (long& d : dims) deserialize(d, in);
            for (int& k : kinds) deserialize(k, in);
            if (dims[0] != EMBEDDING_DIM_ || dims[1] != NUM_EXPERTS_ || dims[2] != TOP_K_ || dims[3] != EXPERT_HIDDEN_
                || dims[4] != LATENT_DIM_ || kinds[0] != static_cast<int>(GATING_)
                || kinds[1] != static_cast<int>(ACTIVATION_))
                throw serialization_error(
                    "The geometry of the experts read does not match the type of dlib::routed_experts_");
            deserialize(item.params, in);
            deserialize(item.selection_bias, in);
            deserialize(item.normalize, in);
            deserialize(item.weights_scale, in);
            deserialize(item.balance_loss_weight, in);
            deserialize(item.bias_update_rate, in);
            deserialize(item.learning_rate_multiplier, in);
            deserialize(item.weight_decay_multiplier, in);
            if ((item.params.size() != 0 && item.params.size() != parameter_count())
                || (item.selection_bias.size() != 0 && item.selection_bias.size() != static_cast<size_t>(NUM_EXPERTS)))
                throw serialization_error("Wrong parameters found while deserializing dlib::routed_experts_");
        }

        friend std::ostream& operator<<(std::ostream& out, const routed_experts_& item)
        {
            out << "routed_experts (experts=" << NUM_EXPERTS << ", top_k=" << TOP_K << ", hidden=" << EXPERT_HIDDEN
                << ", latent=" << LATENT_DIM << ", gating=" << (GATING == expert_gating::sigmoid ? "sigmoid" : "softmax")
                << ", activation=" << (GATED ? "swiglu" : "squared_relu") << ")"
                << " learning_rate_mult=" << item.learning_rate_multiplier
                << " weight_decay_mult=" << item.weight_decay_multiplier;
            return out;
        }

        friend void to_xml(const routed_experts_& item, std::ostream& out)
        {
            out << "<routed_experts experts='" << NUM_EXPERTS << "' top_k='" << TOP_K << "' hidden='" << EXPERT_HIDDEN
                << "' latent='" << LATENT_DIM << "' gating='" << (GATING == expert_gating::sigmoid ? "sigmoid" : "softmax")
                << "' activation='" << (GATED ? "swiglu" : "squared_relu") << "' learning_rate_mult='"
                << item.learning_rate_multiplier << "' weight_decay_mult='" << item.weight_decay_multiplier << "'/>\n";
        }

    private:

        // A matrix of the parameters, or of their gradient, as a tensor of rows x cols.
        static alias_tensor_instance block(tensor& t, size_t offset, long rows, long cols)
        {
            alias_tensor a(rows, cols);
            return a(t, offset);
        }
        static alias_tensor_const_instance block(const tensor& t, size_t offset, long rows, long cols)
        {
            alias_tensor a(rows, cols);
            return a(t, offset);
        }

        // count rows of a tensor of rows of width values, from row first on.
        static alias_tensor_instance rows_view(tensor& t, long first, long count, long width)
        {
            alias_tensor a(count, width);
            return a(t, static_cast<size_t>(first) * static_cast<size_t>(width));
        }

        // Glorot's uniform law for a matrix of fan_in x fan_out values.
        void fill_block(dlib::rand& rnd, size_t offset, long fan_in, long fan_out)
        {
            float* p = params.host() + offset;
            const float limit = std::sqrt(6.0f / static_cast<float>(fan_in + fan_out));
            for (long i = 0; i < fan_in * fan_out; ++i) p[i] = limit * (2 * rnd.get_random_float() - 1);
        }

        /* The choices of the rows sorted by expert: for the position p of the sorted choices,
           the row it reads (sorted_rows), and for the choice s (row s/TOP_K, rank s%TOP_K) its
           position (slot_positions), with the inverse permutation (sorted_slots). */
        void sort_choices(long n)
        {
            const long m = n * TOP_K;
            const float* pk = picks.host();
            counts.assign(static_cast<size_t>(NUM_EXPERTS), 0);
            std::vector<int32_t> chosen(static_cast<size_t>(m));
            for (long s = 0; s < m; ++s)
            {
                int32_t e;
                std::memcpy(&e, pk + s, sizeof(e));
                DLIB_CASSERT(e >= 0 && e < NUM_EXPERTS, "a choice of the router names no expert");
                chosen[static_cast<size_t>(s)] = e;
                ++counts[static_cast<size_t>(e)];
            }
            offsets.assign(static_cast<size_t>(NUM_EXPERTS) + 1, 0);
            for (long e = 0; e < NUM_EXPERTS; ++e)
                offsets[static_cast<size_t>(e) + 1] = offsets[static_cast<size_t>(e)] + counts[static_cast<size_t>(e)];
            std::vector<long> next(offsets.begin(), offsets.end() - 1);
            sorted_rows.set_size(m);
            slot_positions.set_size(m);
            sorted_slots.set_size(m);
            float* rows = sorted_rows.host_write_only();
            float* positions = slot_positions.host_write_only();
            float* slots = sorted_slots.host_write_only();
            for (long s = 0; s < m; ++s)
            {
                const int32_t p = static_cast<int32_t>(next[static_cast<size_t>(chosen[static_cast<size_t>(s)])]++);
                const int32_t row = static_cast<int32_t>(s / TOP_K);
                const int32_t slot = static_cast<int32_t>(s);
                std::memcpy(rows + p, &row, sizeof(row));
                std::memcpy(positions + s, &p, sizeof(p));
                std::memcpy(slots + p, &slot, sizeof(slot));
            }
            load.assign(static_cast<size_t>(NUM_EXPERTS), 0.0f);
            for (long e = 0; e < NUM_EXPERTS; ++e)
                load[static_cast<size_t>(e)] =
                    static_cast<float>(counts[static_cast<size_t>(e)]) / static_cast<float>(m);
            /* The gradient of the loss that balances the experts with respect to each score: the
               weight times NUM_EXPERTS times the share of the expert, over the rows. */
            if (balance_loss_weight > 0)
            {
                balance.set_size(1, NUM_EXPERTS);
                float* b = balance.host_write_only();
                for (long e = 0; e < NUM_EXPERTS; ++e)
                    b[e] = static_cast<float>(balance_loss_weight * NUM_EXPERTS * load[static_cast<size_t>(e)] / n);
            }
            else
            {
                balance.clear();
            }
        }

        /* The balance of the experts without a loss: each pass in training moves the bias of the
           choice of every expert by bias_update_rate, up for the experts chosen less than the
           mean, down for the others. */
        void update_selection_bias(long m)
        {
            if (bias_update_rate <= 0) return;
            const double mean = static_cast<double>(m) / NUM_EXPERTS;
            float* b = selection_bias.host();
            for (long e = 0; e < NUM_EXPERTS; ++e)
            {
                const double c = counts[static_cast<size_t>(e)];
                if (c < mean) b[e] += static_cast<float>(bias_update_rate);
                else if (c > mean) b[e] -= static_cast<float>(bias_update_rate);
            }
        }

        double learning_rate_multiplier;
        double weight_decay_multiplier;
        bool normalize;
        float weights_scale;
        double balance_loss_weight;
        double bias_update_rate;
        resizable_tensor params;
        resizable_tensor selection_bias;

        std::vector<long> counts, offsets;
        std::vector<float> load;
        resizable_tensor logits, scores, picks, weights, latent, gathered, up, gate, activated, produced, by_slot;
        resizable_tensor mixed;
        resizable_tensor sorted_rows, slot_positions, sorted_slots, balance;
        resizable_tensor mixed_grad, by_slot_grad, weights_grad, produced_grad, activated_grad, up_grad, gate_grad,
            gathered_grad, input_grad, scores_grad;
    };

    template <long EMBEDDING_DIM, long NUM_EXPERTS, long TOP_K, long EXPERT_HIDDEN, long LATENT_DIM,
        expert_gating GATING, expert_activation ACTIVATION, typename SUBNET>
    using routed_experts = add_layer<routed_experts_<EMBEDDING_DIM, NUM_EXPERTS, TOP_K, EXPERT_HIDDEN, LATENT_DIM,
        GATING, ACTIVATION>, SUBNET>;

    // The experts of the hybrid decoders of the olala family: sigmoid router, latent space, squared ReLU.
    template <long EMBEDDING_DIM, long NUM_EXPERTS, long TOP_K, long EXPERT_HIDDEN, long LATENT_DIM, typename SUBNET>
    using latent_experts = routed_experts<EMBEDDING_DIM, NUM_EXPERTS, TOP_K, EXPERT_HIDDEN, LATENT_DIM,
        expert_gating::sigmoid, expert_activation::squared_relu, SUBNET>;

    // The experts of the qwen4 family: softmax router, gated linear units in the width of the model.
    template <long EMBEDDING_DIM, long NUM_EXPERTS, long TOP_K, long EXPERT_HIDDEN, typename SUBNET>
    using token_experts = routed_experts<EMBEDDING_DIM, NUM_EXPERTS, TOP_K, EXPERT_HIDDEN, 0,
        expert_gating::softmax, expert_activation::swiglu, SUBNET>;

// ----------------------------------------------------------------------------------------

}

#endif // DLIB_DNN_EXPERTS_H_
