// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#include <dlib/dnn.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include "tester.h"

/*
    Tests of the layers this library added to Dlib, beside those of dnn.cpp.

    test_layer() checks the gradients of a layer with respect to its input and its parameters
    against central differences of each value, on inputs of the shape the layer reads. It
    suits the layers whose parameters all move their output at a scale the differences of
    single precision resolve. For the attention, recurrent and mixture layers, whose
    parameters include some whose true gradient is null (the bias of the keys of an
    attention, for instance) or tiny, the gradients are checked instead along random
    directions: the derivative of dot(net(x), g) along a direction of the parameters of a
    layer, or of the input, against the same combination of the gradients the network
    computes, the directions taking all the values, then one half, then the other, then a
    tenth of them, then, within each block of parameters the layer names, eight random
    directions and the direction of the gradient of the block itself, so that an error
    confined to a block shows as well.

    A layer that trains part of itself during its backward pass, or draws noise, as moe_ and
    the transition network of adaptive_computation_time_ do, is checked by what it must keep:
    the same output for the same input, the same output after a serialization, finite values,
    and a loss that falls when it trains alone under the layer above it, held still, and does
    not when it is held still as well. modality_fusion_, whose encoder trains in its backward
    pass as well, is checked with that encoder still, then trained.

    The blocks are then run on fixed parameters and fixed inputs, drawn by dlib::rand, and the
    sums of their outputs and of the gradients of their inputs compared with those this test
    recorded on the host. Another processor, another compiler or a build with CUDA must give
    the same sums within the rounding of their arithmetic: this is the check, at the level of
    the layers, that the device runs the same blocks as the host. The parameters are chosen so
    that every choice of these blocks (the experts of a row, the step at which a position of
    the adaptive computation halts) stands far from a tie. The test logs the sums it finds,
    which is what to record again after a change that alters a block on purpose.

    Last, each block, a classifier of the layers of Dlib and the memory of n-grams included, is
    read from random or damaged bytes, which it refuses with a serialization_error or reads, never
    past the end of what it allocated, and a product whose sizes do not agree, as a layer whose
    parameters were altered would compute, is refused by a check of every build.
*/

namespace
{
    using namespace test;
    using namespace dlib;
    using namespace std;

    logger dlog("test.dnn_layers");

// ----------------------------------------------------------------------------------------

    void fill (
        tensor& t,
        dlib::rand& rnd,
        float lo = -1,
        float hi = 1
    )
    {
        float* p = t.host();
        for (size_t i = 0; i < t.size(); ++i)
            p[i] = lo + (hi - lo) * rnd.get_random_float();
    }

    double weighted_sum (
        const tensor& a,
        const tensor& b
    )
    {
        const float* x = a.host();
        const float* y = b.host();
        double s = 0;
        for (size_t i = 0; i < a.size(); ++i)
            s += static_cast<double>(x[i]) * y[i];
        return s;
    }

    // Resets the network context when it goes, so that a failure leaves no learning rate to the testers after.
    struct context_reset
    {
        ~context_reset() { network_context::reset(); }
    };

    // The network ready to take x: its input layer told the batch, its layers set up.
    template <typename NET>
    void prepare (
        NET& net,
        const resizable_tensor& x
    )
    {
        network_context::reset();
        const std::vector<resizable_tensor> one(1, x);
        resizable_tensor staged;
        net.to_tensor(one.begin(), one.end(), staged);
        net.forward(x);
    }

// ----------------------------------------------------------------------------------------

    template <typename LAYER>
    void check_layer (
        const std::string& name,
        LAYER l,
        long num_samples,
        long k,
        long nr,
        long nc
    )
    {
        print_spinner();
        network_context::reset();
        timpl::test_layer_params p;
        p.num_samples = num_samples;
        p.k = k;
        p.nr = nr;
        p.nc = nc;
        const auto res = test_layer(l, p);
        DLIB_TEST_MSG(res, name << ": " << res);
    }

    // The layers without parameters, or whose parameters scale their output directly.
    void test_layers_alone (
    )
    {
        check_layer("repeat_heads_<3>", repeat_heads_<3>(), 0, 0, 0, 0);
        check_layer("rms_norm_per_head_", rms_norm_per_head_(), 3, 4, 5, 6);
        check_layer("scale_weights_<16>", scale_weights_<16>(), 0, 0, 0, 0);
        check_layer("patch_pool_<3>", patch_pool_<3>(), 6, 5, 1, 1);
        check_layer("patch_positions_<3, 5>", patch_positions_<3, 5>(), 6, 5, 1, 1);
        check_layer("patch_sequence_", patch_sequence_(), 2, 3, 2, 2);
        check_layer("patch_shuffle_<2, 2>", patch_shuffle_<2, 2>(), 8, 3, 1, 1);
    }

// ----------------------------------------------------------------------------------------

    /*
        The directional derivatives of f = dot(net(x), g), along random directions of the
        parameters of each computational layer of net and of x, against the gradients the
        network computes. The directions take all the values, then one half, then the other,
        then a tenth of them, then, for the layer under test, within each block of parameters it
        names (ends: the offset at which each block ends in its parameters), eight random
        directions and the direction of the gradient the layer computes for the block. A
        direction has a norm of 1, and the steps go from 1e-4 to 1e-2: the smallest difference
        between the derivative found and the one expected, relative to the larger of the
        expected one, of a hundredth of the sum of its terms and of a hundredth of the norm of
        the gradient of the layer, must stay within tolerance. A gradient missing or of the
        wrong sign in a block whose gradient is not null fails, as does a gradient null over a
        whole tensor. An error of 5 % that scales a block fails once the block makes more than
        about two thousandths of the gradient of the layer, and one spread at random within the
        block almost always fails once the block makes a few percent of it; the smallest blocks,
        as the decay rates and the step biases of the delta network tested here, which make
        about five ten-thousandths of it, can hide either. The parameters the layer draws at
        its setup come from std::rand(), seeded here, so that a run checks the same values
        whatever the testers before it drew.
    */
    template <typename NET>
    void check_gradients (
        const std::string& name,
        NET& net,
        const resizable_tensor& x,
        dlib::rand& rnd,
        const std::vector<size_t>& ends = std::vector<size_t>(),
        double tolerance = 1e-2
    )
    {
        print_spinner();
        std::srand(2026);
        prepare(net, x);
        resizable_tensor g;
        g.copy_size(net.get_output());
        fill(g, rnd);
        net.forward(x);
        net.back_propagate_error(x, g);
        const resizable_tensor dx = net.get_final_data_gradient();
        std::vector<resizable_tensor> grads;
        visit_layer_parameter_gradients(net, [&](size_t i, tensor& t) {
            if (grads.size() <= i)
                grads.resize(i + 1);
            grads[i] = t;
        });
        std::vector<tensor*> params;
        visit_layer_parameters(net, [&](size_t i, tensor& t) {
            if (params.size() <= i)
                params.resize(i + 1, nullptr);
            params[i] = &t;
        });

        /*
            The derivative along d of f at the values of t, which it leaves as it found them. Each
            write asks t for its values again: a forward pass may have moved them to a device.
        */
        resizable_tensor probe_input = x;
        const auto derivative = [&](tensor& t, const std::vector<float>& d, bool input) {
            const std::vector<float> saved(t.host(), t.host() + d.size());
            const auto set = [&](float step) {
                float* v = t.host();
                for (size_t j = 0; j < d.size(); ++j)
                    v[j] = saved[j] + step * d[j];
            };
            const auto f = [&] { return weighted_sum(net.forward(input ? probe_input : x), g); };
            std::vector<double> found;
            for (float eps : {1e-4f, 3e-4f, 1e-3f, 3e-3f, 1e-2f})
            {
                set(eps);
                const double up = f();
                set(-eps);
                const double down = f();
                found.push_back((up - down) / (2 * eps));
            }
            std::copy(saved.begin(), saved.end(), t.host());
            return found;
        };
        /*
            The directions over all the values, its halves and a tenth, then, within each block,
            eight random ones and that of the gradient of the block, when it is not null.
        */
        const auto directions = [&](size_t n, const std::vector<size_t>& block_ends, const float* analytic) {
            std::vector<std::vector<float>> all(4, std::vector<float>(n, 0.0f));
            for (size_t j = 0; j < n; ++j)
            {
                const float v = static_cast<float>(rnd.get_random_gaussian());
                all[0][j] = v;
                all[j < n / 2 ? 1 : 2][j] = v;
                if (rnd.get_random_float() < 0.1f)
                    all[3][j] = v;
            }
            size_t begin = 0;
            for (size_t end : block_ends)
            {
                if (end > begin && end <= n)
                {
                    for (int k = 0; k < 8; ++k)
                    {
                        std::vector<float> d(n, 0.0f);
                        for (size_t j = begin; j < end; ++j)
                            d[j] = static_cast<float>(rnd.get_random_gaussian());
                        all.push_back(d);
                    }
                    std::vector<float> along(n, 0.0f);
                    bool null = true;
                    for (size_t j = begin; j < end; ++j)
                    {
                        along[j] = analytic[j];
                        null = null && analytic[j] == 0;
                    }
                    if (!null)
                        all.push_back(along);
                }
                begin = std::max(begin, end);
            }
            for (std::vector<float>& d : all)
            {
                double norm = 0;
                for (float v : d)
                    norm += static_cast<double>(v) * v;
                norm = std::sqrt(norm);
                if (norm > 0)
                    for (float& v : d)
                        v = static_cast<float>(v / norm);
            }
            return all;
        };
        const auto worst_error = [&](tensor& t, const tensor& analytic_tensor, bool input,
            const std::vector<size_t>& block_ends) {
            const size_t n = t.size();
            const resizable_tensor analytic_values = analytic_tensor;
            const float* analytic = analytic_values.host();
            double scale = 0;
            for (size_t j = 0; j < n; ++j)
                scale += static_cast<double>(analytic[j]) * analytic[j];
            scale = std::sqrt(scale);
            // A gradient null everywhere is a backward pass that wrote nothing: no layer tested here has one.
            if (scale == 0)
                return std::numeric_limits<double>::infinity();
            double worst = 0;
            for (const std::vector<float>& d : directions(n, block_ends, analytic))
            {
                double expected = 0, weight = 0;
                for (size_t j = 0; j < n; ++j)
                {
                    expected += static_cast<double>(d[j]) * analytic[j];
                    weight += std::abs(static_cast<double>(d[j]) * analytic[j]);
                }
                const double floor = std::max(1e-2 * weight, 1e-2 * scale);
                double best = std::numeric_limits<double>::infinity();
                for (double found : derivative(t, d, input))
                    best = std::min(best, std::abs(found - expected) / std::max(std::abs(expected), floor));
                worst = std::max(worst, best);
            }
            return worst;
        };

        for (size_t i = 0; i < params.size() && i < grads.size(); ++i)
        {
            if (!params[i] || params[i]->size() == 0 || grads[i].size() != params[i]->size())
                continue;
            const double err = worst_error(*params[i], grads[i], false, i == 0 ? ends : std::vector<size_t>());
            DLIB_TEST_MSG(err <= tolerance, name << ": the gradient of the parameters of computational layer " << i
                << " is off by " << err);
        }
        const double err = worst_error(probe_input, dx, true, std::vector<size_t>());
        DLIB_TEST_MSG(err <= tolerance, name << ": the gradient of the input is off by " << err);
    }

    /*
        The ends of the blocks of the parameters of a layer, from the offsets of its blocks in
        any order: sorted, without repeats, the size of its parameters last.
    */
    std::vector<size_t> block_ends (
        std::vector<size_t> offsets,
        size_t size
    )
    {
        offsets.push_back(size);
        std::sort(offsets.begin(), offsets.end());
        offsets.erase(std::unique(offsets.begin(), offsets.end()), offsets.end());
        std::vector<size_t> ends;
        for (size_t o : offsets)
            if (o > 0)
                ends.push_back(o);
        return ends;
    }

    // The offset of a view of the parameters of a layer in its parameters.
    size_t offset_of (
        const alias_tensor_instance& view,
        const tensor& params
    )
    {
        return static_cast<size_t>(view.host() - params.host());
    }

    template <typename SUBNET> using attention_of_patches = vision_attention<8, 2, 3, SUBNET>;
    template <typename SUBNET> using differential = differential_attention<16, 4, 2, 8, 2, SUBNET>;
    template <typename SUBNET> using delta_network = gated_deltanet<16, 2, 8, 2, 8, SUBNET>;
    template <typename SUBNET> using state_space = mamba3<16, 2, 4, 4, 2, 1, SUBNET>;
    template <typename SUBNET> using latent_mixture = latent_experts<16, 4, 2, 8, 8, SUBNET>;
    template <typename SUBNET> using token_mixture = token_experts<16, 4, 2, 8, SUBNET>;

    // The routed experts with their balance off: no loss beside the output, no selection bias that moves.
    template <typename NET>
    void without_balance (
        NET& net
    )
    {
        layer<0>(net).layer_details().set_balance_loss_weight(0);
        layer<0>(net).layer_details().set_bias_update_rate(0);
    }

    void test_layer_gradients (
        dlib::rand& rnd
    )
    {
        resizable_tensor patches(6, 8, 1, 1), tokens(2, 1, 6, 16);
        fill(patches, rnd);
        fill(tokens, rnd);
        {
            using layer_type = vision_attention_<8, 2, 3>;
            attention_of_patches<input_tensor> net;
            check_gradients("vision_attention_<8, 2, 3>", net, patches, rnd, block_ends({layer_type::wq_offset(),
                layer_type::wk_offset(), layer_type::wv_offset(), layer_type::wo_offset(), layer_type::bq_offset(),
                layer_type::bk_offset(), layer_type::bv_offset(), layer_type::bo_offset()},
                layer_type::parameter_count()));
        }
        {
            using layer_type = differential_attention_<16, 4, 2, 8, 2>;
            differential<input_tensor> net;
            check_gradients("differential_attention_<16, 4, 2, 8, 2>", net, tokens, rnd, block_ends({
                layer_type::wq_offset(), layer_type::wa_k_offset(), layer_type::wb_k_offset(),
                layer_type::wa_v_offset(), layer_type::wb_v_offset(), layer_type::shift_k_offset(),
                layer_type::shift_v_offset(), layer_type::noise_offset(), layer_type::gate_offset(),
                layer_type::wo_offset(), layer_type::gamma_q_offset(), layer_type::gamma_k_offset(),
                layer_type::scaler_offset()}, layer_type::parameter_count()));
        }
        {
            delta_network<input_tensor> net;
            std::srand(2026);
            prepare(net, tokens);
            auto& l = layer<0>(net).layer_details();
            const tensor& p = l.get_layer_params();
            const std::vector<size_t> ends = block_ends({offset_of(l.qkv_weights(), p),
                offset_of(l.gate_weights(), p), offset_of(l.decay_weights(), p), offset_of(l.conv_weights(), p),
                offset_of(l.decay_rates(), p), offset_of(l.step_biases(), p), offset_of(l.norm_weights(), p),
                offset_of(l.output_weights(), p)}, p.size());
            check_gradients("gated_deltanet_<16, 2, 8, 2, 8>", net, tokens, rnd, ends);
        }
        {
            state_space<input_tensor> net;
            std::srand(2026);
            prepare(net, tokens);
            auto& l = layer<0>(net).layer_details();
            const tensor& p = l.get_layer_params();
            const std::vector<size_t> ends = block_ends({offset_of(l.input_weights(), p),
                offset_of(l.dynamics_weights(), p), offset_of(l.output_weights(), p), offset_of(l.norm_weights(), p),
                offset_of(l.row_biases(), p), offset_of(l.head_constants(), p), offset_of(l.channel_factors(), p),
                offset_of(l.output_factors(), p)}, p.size());
            check_gradients("mamba3_<16, 2, 4, 4, 2, 1>", net, tokens, rnd, ends);
        }
        // The routers and latent projections, then the projections of each expert.
        const auto expert_ends = [](const auto& layer_details, long experts) {
            using layer_type = typename std::decay<decltype(layer_details)>::type;
            std::vector<size_t> offsets = {layer_type::router_offset(), layer_type::latent_down_offset(),
                layer_type::latent_up_offset(), layer_type::experts_offset()};
            for (long e = 0; e < experts; ++e)
            {
                offsets.push_back(layer_type::expert_up_offset(e));
                offsets.push_back(layer_type::expert_gate_offset(e));
                offsets.push_back(layer_type::expert_down_offset(e));
            }
            return block_ends(offsets, layer_type::parameter_count());
        };
        {
            latent_mixture<input_tensor> net;
            without_balance(net);
            check_gradients("latent_experts<16, 4, 2, 8, 8>", net, tokens, rnd,
                expert_ends(layer<0>(net).layer_details(), 4));
        }
        {
            token_mixture<input_tensor> net;
            without_balance(net);
            check_gradients("token_experts<16, 4, 2, 8>", net, tokens, rnd,
                expert_ends(layer<0>(net).layer_details(), 4));
        }
    }

// ----------------------------------------------------------------------------------------

    // The parameters of a network drawn in [lo, hi].
    template <typename NET>
    void draw_parameters (
        NET& net,
        dlib::rand& rnd,
        float lo,
        float hi
    )
    {
        visit_layer_parameters(net, [&](size_t, tensor& p) { fill(p, rnd, lo, hi); });
    }

    template <typename NET>
    resizable_tensor through (
        NET& net,
        const resizable_tensor& x
    )
    {
        resizable_tensor out = net.forward(x);
        return out;
    }

    template <typename NET>
    bool same_after_serialization (
        NET& net,
        const resizable_tensor& x
    )
    {
        const resizable_tensor before = through(net, x);
        std::ostringstream sout;
        serialize(net, sout);
        NET other;
        std::istringstream sin(sout.str());
        deserialize(other, sin);
        prepare(other, x);
        return max(abs(mat(through(other, x)) - mat(before))) < 1e-5;
    }

    using act_transition = ffn<gelu, 16, 2, input_tensor>;
    template <typename SUBNET> using act_block = act_steps<act_transition, 4, SUBNET>;
    using moe_expert = fc<16, relu<fc<16, tag10<input_tensor>>>>;
    using moe_gate = fc<4, tag10<input_tensor>>;
    template <typename MODE, typename SUBNET> using moe_block = moe<moe_expert, moe_gate, 4, 2, MODE, SUBNET>;

    /*
        Trains the block below the top layer of net, which trains itself in its backward pass, the
        top layer held still: the block takes block_rate from the network context, and the
        parameters its layers expose otherwise move by steps of gradient descent of rate, on the
        mean squared difference with target, so that the loss falls through the block alone.
        Returns the mean losses of the first ten steps and of the last ten, which the noise of a
        router makes less erratic than a single loss. The steps move every parameter a layer
        exposes, whatever its learning rate multiplier: a block held still is one that scales
        the gradients of its own parameters by its multiplier, as act_ does, or trains its
        subnetworks in its backward pass with it, as moe_ does.
    */
    template <typename NET>
    std::pair<double, double> train_block (
        NET& net,
        const resizable_tensor& x,
        const resizable_tensor& target,
        int steps,
        float rate,
        double block_rate
    )
    {
        const context_reset reset;
        network_context::set_learning_rate(block_rate);
        double first = 0, last = 0;
        const int tail = std::min(10, (steps + 1) / 2);
        for (int s = 0; s <= steps; ++s)
        {
            const tensor& out = net.forward(x);
            resizable_tensor g;
            g.copy_size(out);
            double loss = 0;
            for (size_t i = 0; i < out.size(); ++i)
            {
                const double d = out.host()[i] - target.host()[i];
                loss += d * d / out.size();
                g.host()[i] = static_cast<float>(2 * d / out.size());
            }
            if (s < tail)
                first += loss / tail;
            if (s > steps - tail)
                last += loss / tail;
            if (s == steps)
                break;
            net.back_propagate_error(x, g);
            std::vector<tensor*> params;
            visit_layer_parameters(net, [&](size_t i, tensor& t) {
                if (params.size() <= i)
                    params.resize(i + 1, nullptr);
                params[i] = &t;
            });
            visit_layer_parameter_gradients(net, [&](size_t i, tensor& t) {
                if (i != 0 && i < params.size() && params[i] && params[i]->size() == t.size() && t.size() != 0)
                {
                    float* p = params[i]->host();
                    const float* d = t.host();
                    for (size_t j = 0; j < t.size(); ++j)
                        p[j] -= rate * d[j];
                }
            });
        }
        return std::make_pair(first, last);
    }

    // The blocks that train part of themselves: what they keep, and a loss that falls.
    void test_stateful_blocks (
        dlib::rand& rnd
    )
    {
        print_spinner();
        // Data of their own, so that only the noise of the router, drawn from the clock, comes from outside.
        dlib::rand data(2031);
        resizable_tensor tokens(3, 1, 5, 16), target(3, 1, 5, 16);
        fill(tokens, data);
        fill(target, data, -0.5f, 0.5f);
        {
            act_block<input_tensor> net;
            prepare(net, tokens);
            const resizable_tensor a = through(net, tokens), b = through(net, tokens);
            DLIB_TEST(is_finite(mat(a)) && max(abs(mat(a) - mat(b))) == 0);
            DLIB_TEST(same_after_serialization(net, tokens));
        }
        // The block trains alone, then does not with its learning rate multiplier at 0, from the same parameters.
        for (bool still : {false, true})
        {
            linear<16, act_block<input_tensor>> net;
            std::srand(2026);
            prepare(net, tokens);
            if (still)
                layer<1>(net).layer_details().set_learning_rate_multiplier(0);
            const auto loss = train_block(net, tokens, target, 300, 0.05f, 0.01);
            dlog << LINFO << "adaptive computation" << (still ? " held still" : "") << ", loss " << loss.first
                << " then " << loss.second;
            if (still)
                DLIB_TEST_MSG(loss.second > 0.6 * loss.first, "an adaptive computation held still trains nothing: "
                    << loss.first << " then " << loss.second);
            else
                DLIB_TEST_MSG(std::isfinite(loss.second) && loss.second < 0.25 * loss.first, "an adaptive "
                    "computation trains itself: " << loss.first << " then " << loss.second);
        }

        resizable_tensor samples(6, 16, 1, 1), sample_target(6, 16, 1, 1);
        fill(samples, data);
        fill(sample_target, data, -0.5f, 0.5f);
        {
            moe_block<inference_mode_tag, input_tensor> net;
            prepare(net, samples);
            const resizable_tensor a = through(net, samples), b = through(net, samples);
            DLIB_TEST(is_finite(mat(a)) && max(abs(mat(a) - mat(b))) == 0);
            DLIB_TEST(same_after_serialization(net, samples));
        }
        // Training draws the noise of the router from the clock: the loss falls whatever it draws, and the means
        // of ten losses keep the loss of the block held still from drifting with it.
        for (bool still : {false, true})
        {
            fc<16, moe_block<training_mode_tag, input_tensor>> net;
            std::srand(2026);
            prepare(net, samples);
            if (still)
                layer<1>(net).layer_details().set_learning_rate_multiplier(0);
            const auto loss = train_block(net, samples, sample_target, 300, 0.05f, 0.01);
            dlog << LINFO << "mixture of experts" << (still ? " held still" : "") << ", loss " << loss.first
                << " then " << loss.second;
            if (still)
                DLIB_TEST_MSG(loss.second > 0.6 * loss.first, "a mixture of experts held still trains nothing: "
                    << loss.first << " then " << loss.second);
            else
                DLIB_TEST_MSG(std::isfinite(loss.second) && loss.second < 0.25 * loss.first, "a mixture of "
                    "experts trains itself: " << loss.first << " then " << loss.second);
        }
    }

// ----------------------------------------------------------------------------------------

    /*
        modality_fusion_ writes the rows its encoder makes of a payload over the positions the
        payload reserved and copies its input elsewhere: an empty slot leaves the stream and its
        gradient as they are, and the gradient of the rows written goes to the encoder rather than
        below. The context gives no learning rate first, a pass that trains nothing, so that the
        gradient the encoder keeps is compared with central differences; with one, the backward pass
        trains the encoder.
    */
    using fusion_encoder = fc<4, input_tensor>;
    template <typename SUBNET> using fusion = modality_fusion<fusion_encoder, modality_slot::vision, 2, 4, SUBNET>;

    void test_modality_fusion (
        dlib::rand& rnd
    )
    {
        print_spinner();
        fusion<input_tensor> net;
        resizable_tensor x(2, 1, 5, 4), g, payload(2, 3, 1, 1);
        fill(x, rnd);
        prepare(net, x);
        g.copy_size(net.get_output());
        fill(g, rnd);
        net.back_propagate_error(x, g);
        DLIB_TEST(max(abs(mat(net.get_output()) - mat(x))) == 0);
        DLIB_TEST(max(abs(mat(net.get_final_data_gradient()) - mat(g))) == 0);

        // A payload of the second sequence over its positions 1 and 3, in a context of no learning rate.
        const context_reset reset;
        network_context::set_learning_rate(0);
        fill(payload, rnd);
        const auto give = [&]() {
            modality_input in;
            in.payload = payload;
            in.positions = {1, 3};
            in.sequence = 1;
            network_context::set_modality_inputs(modality_slot::vision, std::vector<modality_input>(1, in));
        };
        give();
        net.forward(x);
        const tensor& rows = net.layer_details().get_encoder().get_output();
        const float* out = net.get_output().host();
        const float* in = x.host();
        double written = 0, copied = 0;
        for (long s = 0; s < 2; ++s)
        {
            for (long t = 0; t < 5; ++t)
            {
                const long row = s == 1 && t == 1 ? 0 : s == 1 && t == 3 ? 1 : -1;
                for (long c = 0; c < 4; ++c)
                {
                    const long at = (s * 5 + t) * 4 + c;
                    if (row < 0)
                        copied = std::max(copied, std::abs(static_cast<double>(out[at] - in[at])));
                    else
                        written = std::max(written, std::abs(static_cast<double>(out[at] - rows.host()[row * 4 + c])));
                }
            }
        }
        DLIB_TEST_MSG(written == 0 && copied == 0, written << " " << copied);
        net.back_propagate_error(x, g);
        const float* dx = net.get_final_data_gradient().host();
        double cleared = 0, passed = 0;
        for (long at = 0; at < static_cast<long>(g.size()); ++at)
        {
            const long t = (at / 4) % 5, s = at / 20;
            if (s == 1 && (t == 1 || t == 3))
                cleared = std::max(cleared, std::abs(static_cast<double>(dx[at])));
            else
                passed = std::max(passed, std::abs(static_cast<double>(dx[at] - g.host()[at])));
        }
        DLIB_TEST_MSG(cleared == 0 && passed == 0, cleared << " " << passed);

        // The gradient the encoder keeps against central differences of dot(net(x), g).
        std::vector<resizable_tensor> grads;
        visit_layer_parameter_gradients(net.layer_details().get_encoder(), [&](size_t, tensor& t) {
            grads.emplace_back();
            grads.back() = t;
        });
        double worst = 0, scale = 0;
        size_t which = 0;
        visit_layer_parameters(net.layer_details().get_encoder(), [&](size_t, tensor& p) {
            if (which >= grads.size())
                return;
            const resizable_tensor& grad = grads[which++];
            if (p.size() == 0 || grad.size() != p.size())
                return;
            for (size_t i = 0; i < p.size(); ++i)
            {
                const float keep = p.host()[i];
                const float h = 1e-2f;
                p.host()[i] = keep + h;
                give();
                net.forward(x);
                const double plus = weighted_sum(net.get_output(), g);
                p.host()[i] = keep - h;
                give();
                net.forward(x);
                const double minus = weighted_sum(net.get_output(), g);
                p.host()[i] = keep;
                const double numeric = (plus - minus) / (2 * h);
                worst = std::max(worst, std::abs(numeric - grad.host()[i]));
                scale = std::max(scale, std::abs(numeric));
            }
        });
        DLIB_TEST_MSG(which == grads.size() && worst < 1e-3 * std::max(1.0, scale), worst << " " << scale);

        // A copy through serialization writes the same rows; the slot read, the next pass copies its input.
        give();
        net.forward(x);
        const resizable_tensor first = net.get_output();
        std::ostringstream sout;
        serialize(net, sout);
        fusion<input_tensor> back;
        std::istringstream sin(sout.str());
        deserialize(back, sin);
        give();
        back.forward(x);
        DLIB_TEST(max(abs(mat(back.get_output()) - mat(first))) == 0);
        back.forward(x);
        DLIB_TEST(max(abs(mat(back.get_output()) - mat(x))) == 0);

        // With a learning rate, the encoder moves with the backward pass.
        network_context::set_learning_rate(0.05);
        std::vector<float> before;
        visit_layer_parameters(net.layer_details().get_encoder(), [&](size_t, tensor& p) {
            before.insert(before.end(), p.host(), p.host() + p.size());
        });
        give();
        net.forward(x);
        net.back_propagate_error(x, g);
        double moved = 0;
        size_t at = 0;
        visit_layer_parameters(net.layer_details().get_encoder(), [&](size_t, tensor& p) {
            for (size_t i = 0; i < p.size(); ++i, ++at)
                moved = std::max(moved, std::abs(static_cast<double>(p.host()[i] - before[at])));
        });
        DLIB_TEST_MSG(at == before.size() && moved > 0, moved);
    }

// ----------------------------------------------------------------------------------------

    /*
        The sums of a tensor and of its squares, and its sum weighted by values drawn in [-1, 1],
        which sees the place of each value as the other two do not: a device that writes the
        right values in the wrong rows changes it.
    */
    struct fingerprint
    {
        double sum = 0, squares = 0, weighted = 0, grad_sum = 0, grad_squares = 0, grad_weighted = 0;
    };

    void sums_of (
        const tensor& t,
        unsigned long seed,
        double& sum,
        double& squares,
        double& weighted
    )
    {
        dlib::rand rnd(seed);
        for (float v : t)
        {
            const double w = -1 + 2.0 * rnd.get_random_float();
            sum += v;
            squares += static_cast<double>(v) * v;
            weighted += w * v;
        }
    }

    // The sums of the output of net and of the gradient of its input for a gradient drawn from seed.
    template <typename NET>
    fingerprint print_of (
        NET& net,
        const resizable_tensor& x,
        unsigned long seed,
        bool backward = true
    )
    {
        fingerprint f;
        const resizable_tensor out = through(net, x);
        sums_of(out, seed + 1000, f.sum, f.squares, f.weighted);
        if (!backward)
            return f;
        dlib::rand rnd(seed);
        resizable_tensor g;
        g.copy_size(out);
        fill(g, rnd);
        net.back_propagate_error(x, g);
        sums_of(net.get_final_data_gradient(), seed + 2000, f.grad_sum, f.grad_squares, f.grad_weighted);
        return f;
    }

    void compare_print (
        const std::string& name,
        const fingerprint& found,
        const fingerprint& recorded
    )
    {
        std::ostringstream told;
        told << std::setprecision(10) << found.sum << ", " << found.squares << ", " << found.weighted << ", "
            << found.grad_sum << ", " << found.grad_squares << ", " << found.grad_weighted;
        dlog << LINFO << "fingerprint of " << name << ": " << told.str();
        const auto close = [](double a, double b, double scale) {
            return std::abs(a - b) <= 2e-3 * std::max(std::abs(b), scale);
        };
        const double scale = std::sqrt(std::max(recorded.squares, 1e-12));
        const double grad_scale = std::sqrt(std::max(recorded.grad_squares, 1e-12));
        DLIB_TEST_MSG(close(found.sum, recorded.sum, scale) && close(found.squares, recorded.squares, 0) &&
            close(found.weighted, recorded.weighted, scale / std::sqrt(3.0)) &&
            close(found.grad_sum, recorded.grad_sum, grad_scale) &&
            close(found.grad_squares, recorded.grad_squares, 0) &&
            close(found.grad_weighted, recorded.grad_weighted, grad_scale / std::sqrt(3.0)),
            name << " gives " << told.str() << " where the host recorded " << std::setprecision(10)
            << recorded.sum << ", " << recorded.squares << ", " << recorded.weighted << ", " << recorded.grad_sum
            << ", " << recorded.grad_squares << ", " << recorded.grad_weighted);
    }

    template <typename NET>
    void record (
        const std::string& name,
        NET& net,
        const resizable_tensor& x,
        unsigned long seed,
        const fingerprint& recorded,
        float lo = -0.2f,
        float hi = 0.2f
    )
    {
        print_spinner();
        prepare(net, x);
        dlib::rand rnd(seed);
        draw_parameters(net, rnd, lo, hi);
        compare_print(name, print_of(net, x, seed + 1), recorded);
    }

    fingerprint values (
        double sum,
        double squares,
        double weighted,
        double grad_sum,
        double grad_squares,
        double grad_weighted
    )
    {
        fingerprint f;
        f.sum = sum;
        f.squares = squares;
        f.weighted = weighted;
        f.grad_sum = grad_sum;
        f.grad_squares = grad_squares;
        f.grad_weighted = grad_weighted;
        return f;
    }

    void test_block_fingerprints (
    )
    {
        dlib::rand rnd(31);
        resizable_tensor patches(6, 8, 1, 1), tokens(2, 1, 7, 16), samples(6, 16, 1, 1);
        fill(patches, rnd);
        fill(tokens, rnd);
        fill(samples, rnd);
        {
            attention_of_patches<input_tensor> net;
            record("vision_attention_", net, patches, 101,
                values(-0.3282187991, 0.9587894799, 0.1344823629, -0.2163593128, 0.1242558634, -0.0658202536));
        }
        {
            differential<input_tensor> net;
            record("differential_attention_", net, tokens, 102,
                values(0.0223685024, 0.0003046201574, 0.01103611582, -0.01526783098, 0.00081614123,
                -0.0008037230615));
        }
        {
            delta_network<input_tensor> net;
            record("gated_deltanet_", net, tokens, 103,
                values(-1.798749476, 4.760319118, 0.4184303202, 1.014225553, 18.78493958, -1.218842236));
        }
        {
            state_space<input_tensor> net;
            // Positive constants, whose states then carry what the tokens write.
            record("mamba3_", net, tokens, 104, values(3.125663917, 0.1660561539, -0.2044392622, 1.437821002,
                0.8389574933, -0.7246456783), 0.0f, 0.5f);
        }
        {
            token_mixture<input_tensor> net;
            without_balance(net);
            record("token_experts", net, tokens, 105,
                values(-0.098659974, 0.02166680125, -0.06768331078, -0.2282176761, 0.04524156161, 0.09170769218));
        }
        {
            /* An adaptive computation whose positions all halt at their second step: the bias of
               its halting puts each step near 0.95, the threshold being 0.99. */
            act_block<input_tensor> net;
            prepare(net, tokens);
            dlib::rand prnd(106);
            auto& act = layer<0>(net).layer_details();
            draw_parameters(act.get_transition_net(), prnd, -0.2f, 0.2f);
            tensor& halting = act.get_layer_params();
            fill(halting, prnd, -0.02f, 0.02f);
            halting.host()[halting.size() - 1] = 3;
            compare_print("adaptive_computation_time_", print_of(net, tokens, 107),
                values(6.495024292, 76.65648297, 1.648632774, 1.418987152, 76.95956945, -5.316650335));
            DLIB_TEST_MSG(std::abs(act.get_average_steps() - 2) < 1e-6, act.get_average_steps());
        }
        {
            // A mixture of experts in inference: its router spreads its logits far from any tie.
            moe_block<inference_mode_tag, input_tensor> net;
            prepare(net, samples);
            dlib::rand prnd(108);
            auto& m = layer<0>(net).layer_details();
            for (auto& expert : m.get_experts())
                draw_parameters(expert, prnd, -0.2f, 0.2f);
            draw_parameters(m.get_gate(), prnd, -0.6f, 0.6f);
            compare_print("moe_", print_of(net, samples, 109),
                values(2.416911964, 0.7737905179, -0.3402458817, -0.3960537473, 0.2458878557, -0.2708511168));
        }
    }

// ----------------------------------------------------------------------------------------

    /*
        A network read from random or damaged bytes: the bytes of a block set up on its input,
        then random ones, then those of the block with a few of them changed, then cut. Each
        read is refused with a serialization_error or gives a network, and the bytes of the
        block still read. A build with the address and undefined behavior sanitizers runs this
        test as well, where a reader that takes a size or an index from its bytes without checking
        it shows.
    */
    template <typename NET>
    void read_damaged_bytes (
        const std::string& name,
        const std::string& good,
        dlib::rand& rnd
    )
    {
        print_spinner();
        const int count = 160;
        int refused = 0;
        for (int k = 0; k < count; ++k)
        {
            std::string b = good;
            if (k < count / 4)
            {
                b.resize(1 + rnd.get_random_32bit_number() % std::min<size_t>(good.size(), 4096));
                for (auto& c : b)
                    c = static_cast<char>(rnd.get_random_32bit_number() & 0xff);
            }
            else
            {
                const int changes = 1 + static_cast<int>(rnd.get_random_32bit_number() % 8);
                for (int m = 0; m < changes; ++m)
                    b[rnd.get_random_32bit_number() % b.size()] = static_cast<char>(rnd.get_random_32bit_number());
                if (k >= count / 2)
                    b.resize(rnd.get_random_32bit_number() % b.size());
            }
            std::istringstream in(b);
            NET read;
            try
            {
                deserialize(read, in);
            }
            catch (const serialization_error&)
            {
                ++refused;
            }
        }
        DLIB_TEST_MSG(refused >= count / 2, name << ": " << refused);
        std::istringstream in(good);
        NET back;
        deserialize(back, in);
        std::ostringstream again;
        serialize(back, again);
        DLIB_TEST_MSG(again.str() == good, name);
    }

    template <typename NET>
    void read_damaged (
        const std::string& name,
        NET& net,
        const resizable_tensor& x,
        dlib::rand& rnd
    )
    {
        prepare(net, x);
        std::ostringstream out;
        serialize(net, out);
        read_damaged_bytes<NET>(name, out.str(), rnd);
    }

    template <typename SUBNET> using ngram_tokens = add_tag_layer<2032, SUBNET>;

    void test_damaged_networks (
        dlib::rand& rnd
    )
    {
        resizable_tensor patches(6, 8, 1, 1), tokens(2, 1, 7, 16), samples(6, 16, 1, 1), sequences(2, 1, 5, 4);
        fill(patches, rnd);
        fill(tokens, rnd);
        fill(samples, rnd);
        fill(sequences, rnd);
        {
            attention_of_patches<input_tensor> net;
            read_damaged("vision_attention_", net, patches, rnd);
        }
        {
            differential<input_tensor> net;
            read_damaged("differential_attention_", net, tokens, rnd);
        }
        {
            delta_network<input_tensor> net;
            read_damaged("gated_deltanet_", net, tokens, rnd);
        }
        {
            state_space<input_tensor> net;
            read_damaged("mamba3_", net, tokens, rnd);
        }
        {
            latent_mixture<input_tensor> net;
            read_damaged("latent_experts", net, tokens, rnd);
        }
        {
            token_mixture<input_tensor> net;
            read_damaged("token_experts", net, tokens, rnd);
        }
        {
            act_block<input_tensor> net;
            read_damaged("adaptive_computation_time_", net, tokens, rnd);
        }
        {
            moe_block<training_mode_tag, input_tensor> net;
            read_damaged("moe_", net, samples, rnd);
        }
        {
            fusion<input_tensor> net;
            read_damaged("modality_fusion_", net, sequences, rnd);
        }
        {
            // The layers of Dlib a classifier holds: fully connected, its activation and its loss.
            using net_type = loss_multiclass_log<fc<4, relu<fc<8, input<matrix<float>>>>>>;
            net_type net;
            matrix<float> x(5, 1);
            x = 1;
            net(std::vector<matrix<float>>(1, x));
            std::ostringstream out;
            serialize(net, out);
            read_damaged_bytes<net_type>("fc_", out.str(), rnd);
        }
        {
            // The memory of n-grams, whose geometry draws its tables: a damaged one must not draw them forever.
            using layer_type = ngram_embeddings_<2, 3, 2, 4, 4, ngram_tokens>;
            using net_type = ngram_embeddings<2, 3, 2, 4, 4, ngram_tokens, hyper_expand<2, linear_no_bias<8,
                ngram_tokens<input<matrix<int, 0, 1>>>>>>;
            network_context::reset();
            net_type net(layer_type(16, 5, 11));
            std::vector<matrix<int, 0, 1>> texts(2);
            texts[0] = { 1, 2, 3, 5, 4, 4, 2, 7, 8, 1 };
            texts[1] = { 9, 9, 5, 5, 1, 0, 3, 6, 2, 2 };
            resizable_tensor x;
            net.to_tensor(texts.begin(), texts.end(), x);
            net.forward(x);
            std::ostringstream out;
            serialize(net, out);
            read_damaged_bytes<net_type>("ngram_embeddings_", out.str(), rnd);
        }
    }

    // A product whose sizes do not agree is refused by a check of every build, on the host as on the card.
    void test_product_sizes (
    )
    {
        print_spinner();
        resizable_tensor a(2, 4), b(8, 3), good(4, 3), d(2, 3);
        a = 1;
        b = 1;
        good = 1;
        // Whether a product is refused with a dlib::error, an assertion of a debug build (fatal_error) failing.
        const auto refused = [](tensor& dest, const tensor& lhs, const tensor& rhs, operation_mode mode)
        {
            try
            {
                tt::gemm(0, dest, 1, lhs, false, rhs, false, mode);
            }
            catch (const dlib::fatal_error&)
            {
                DLIB_TEST(false);
                return false;
            }
            catch (const dlib::error&)
            {
                return true;
            }
            return false;
        };
        DLIB_TEST(refused(d, a, b, operation_mode::CHANNEL_WISE));
        tt::gemm(0, d, 1, a, false, good, false);
        DLIB_TEST(max(abs(mat(d) - 4)) == 0);
        // An empty batch writes nothing; an empty view of other sizes, or a product over no inner value whose
        // dest holds values, is refused.
        resizable_tensor none(0, 4), none_out(0, 3), view(0, 3), inner(2, 0), from_nothing(0, 3);
        tt::gemm(0, none_out, 1, none, false, good, false);
        DLIB_TEST(none_out.size() == 0);
        DLIB_TEST(refused(d, a, view, operation_mode::CHANNEL_WISE));
        DLIB_TEST(refused(d, inner, from_nothing, operation_mode::CHANNEL_WISE));
        resizable_tensor pa(1, 2, 3, 4), pb(1, 2, 5, 2), pd(1, 2, 3, 2);
        pa = 1;
        pb = 1;
        DLIB_TEST(refused(pd, pa, pb, operation_mode::PLANE_WISE));
        resizable_tensor pe(0, 2, 3, 4), pf(0, 2, 3, 2), pg(1, 2, 4, 2);
        tt::gemm(0, pf, 1, pe, false, pg, false, operation_mode::PLANE_WISE);
        DLIB_TEST(pf.size() == 0);
    }

// ----------------------------------------------------------------------------------------

    class dnn_layers_tester : public tester
    {
    public:
        dnn_layers_tester (
        ) :
            tester ("test_dnn_layers",
                    "Runs tests on the layers the transformers of this library add to Dlib.")
        {}

        void perform_test (
        )
        {
            // On the host or CUDA, whatever device of OpenVINO a build may route to in half precision.
            const npu::exact_scope single_precision;
            const context_reset reset;
            dlib::rand rnd(2026);
            test_layers_alone();
            test_layer_gradients(rnd);
            test_stateful_blocks(rnd);
            test_modality_fusion(rnd);
            test_block_fingerprints();
            test_damaged_networks(rnd);
            test_product_sizes();
        }
    } a;

}
