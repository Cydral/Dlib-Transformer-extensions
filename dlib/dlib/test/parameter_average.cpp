// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>
#include <sstream>
#include <vector>
#include <dlib/dnn.h>

#include "tester.h"

namespace
{
    using namespace test;
    using namespace dlib;

    logger dlog("test.parameter_average");

    // A hierarchical layer holds its two modules as networks of their own.
    using module = rms_norm<linear<8, tag10<input_tensor>>>;
    using net_type = loss_halting_cross_entropy_per_token<linear<5,
        hrm<module, module, 2, 2, embeddings<12, 8, input<matrix<int, 0, 1>>>>>>;
    using flat_net_type = loss_halting_cross_entropy_per_token<linear<5,
        embeddings<12, 8, input<matrix<int, 0, 1>>>>>;

    template <typename network>
    void set_up (network& net)
    {
        dlib::rand rnd(5);
        std::vector<matrix<int, 0, 1>> xs(2, matrix<int, 0, 1>(5));
        for (auto& x : xs)
            for (long t = 0; t < x.size(); ++t)
                x(t) = rnd.get_integer_in_range(0, 12);
        resizable_tensor x;
        net.to_tensor(xs.begin(), xs.end(), x);
        net.forward(x);
    }

    template <typename network>
    std::vector<std::vector<float>> values_of (network& net)
    {
        std::vector<std::vector<float>> values;
        visit_learnable_parameters(net, [&values](tensor& t) {
            values.emplace_back(t.host(), t.host() + t.size());
        });
        return values;
    }

    double largest_gap (const std::vector<std::vector<float>>& a, const std::vector<std::vector<float>>& b,
                        float shift)
    {
        double gap = a.size() == b.size() ? 0 : 1e30;
        for (size_t i = 0; i < a.size() && i < b.size(); ++i)
        {
            if (a[i].size() != b[i].size())
                return 1e30;
            for (size_t j = 0; j < a[i].size(); ++j)
                gap = std::max(gap, (double)std::abs(a[i][j] - (b[i][j] + shift)));
        }
        return gap;
    }

    void test_visit_learnable_parameters ()
    {
        print_spinner();
        net_type net;
        set_up(net);

        size_t visited = 0, tensors = 0;
        visit_learnable_parameters(net, [&](tensor& t) { visited += t.size(); ++tensors; });
        size_t outer = 0, outer_tensors = 0;
        visit_layer_parameters(net, [&](tensor& t) { outer += t.size(); ++outer_tensors; });

        // The modules are reached, and nothing the counter counts is left out.
        DLIB_TEST_MSG(visited == count_parameters(net).total,
            visited << " values visited, " << count_parameters(net).total << " counted");
        DLIB_TEST(tensors > outer_tensors);
        DLIB_TEST(visited > outer);

        // Two networks of one type yield matching tensors at matching positions.
        net_type copy = net;
        const auto mine = values_of(net);
        const auto theirs = values_of(copy);
        DLIB_TEST(largest_gap(mine, theirs, 0) == 0);
    }

    void test_parameter_average ()
    {
        print_spinner();
        net_type net;
        set_up(net);

        parameter_average average;
        DLIB_TEST(average.get_decay() == 0.999);
        DLIB_TEST(average.empty());
        average.set_decay(0.75);
        DLIB_TEST(average.get_decay() == 0.75);

        // The first update starts the average at the parameters.
        average.update(net);
        DLIB_TEST(!average.empty());
        const auto start = values_of(net);

        // Every parameter moves by one, and the average moves by a quarter of that.
        visit_learnable_parameters(net, [](tensor& t) { tt::affine_transform(t, t, 1, 1); });
        average.update(net);
        DLIB_TEST(largest_gap(values_of(net), start, 1) < 1e-6);

        average.swap(net);
        const double averaged = largest_gap(values_of(net), start, 0.25f);
        DLIB_TEST_MSG(averaged < 1e-5, "the network does not hold the average: " << averaged);
        average.swap(net);
        DLIB_TEST(largest_gap(values_of(net), start, 1) < 1e-6);

        // The average reads back as it was written.
        std::ostringstream sout;
        serialize(average, sout);
        parameter_average restored;
        std::istringstream sin(sout.str());
        deserialize(restored, sin);
        DLIB_TEST(restored.get_decay() == 0.75);
        std::ostringstream again;
        serialize(restored, again);
        DLIB_TEST(again.str() == sout.str());

        restored.swap(net);
        DLIB_TEST(largest_gap(values_of(net), start, 0.25f) < 1e-5);
        restored.swap(net);

        // A network with other parameter tensors is refused.
        flat_net_type other;
        set_up(other);
        bool refused = false;
        try { average.update(other); }
        catch (const dlib::error&) { refused = true; }
        DLIB_TEST(refused);

        average.clear();
        DLIB_TEST(average.empty());
        average.update(other);
        DLIB_TEST(!average.empty());

        bool rejected = false;
        try { parameter_average outside(1.0); }
        catch (const dlib::fatal_error&) { rejected = true; }
        DLIB_TEST(rejected);
    }

// ----------------------------------------------------------------------------------------

    using vector_net_type = loss_cross_entropy_per_token<linear<5, rms_norm<linear<7,
        embeddings<12, 8, input<matrix<int, 0, 1>>>>>>>;

    void test_parameter_vectors ()
    {
        vector_net_type net;
        set_up(net);
        const parameter_layout layout = get_parameter_layout(net);
        std::vector<float> v;
        get_parameter_vector(net, v);
        DLIB_TEST(v.size() == layout.size());
        size_t covered = 0;
        for (const auto& b : layout.blocks())
        {
            DLIB_TEST(b.offset == covered);
            DLIB_TEST(b.size == static_cast<size_t>(b.rows) * b.cols);
            covered += b.size;
        }
        DLIB_TEST(covered == v.size());

        // Writing back a modified vector changes the network, and reading it gives it back.
        const uint64 before = parameter_digest(v);
        std::vector<float> w = v;
        for (float& x : w) x = x * 0.5f + 0.25f;
        set_parameter_vector(net, w);
        std::vector<float> back;
        get_parameter_vector(net, back);
        DLIB_TEST(back == w);
        DLIB_TEST(parameter_digest(back) != before);
        set_parameter_vector(net, v);
        get_parameter_vector(net, back);
        DLIB_TEST(parameter_digest(back) == before);

        bool refused = false;
        try { set_parameter_vector(net, std::vector<float>(v.size() + 1)); }
        catch (const dlib::error&) { refused = true; }
        DLIB_TEST(refused);

        // Squared gradients land at the positions of their parameters.
        std::vector<matrix<int, 0, 1>> xs(2, matrix<int, 0, 1>(5));
        std::vector<matrix<unsigned long, 0, 1>> ys(2, matrix<unsigned long, 0, 1>(5));
        dlib::rand rnd(3);
        for (size_t i = 0; i < xs.size(); ++i)
            for (long t = 0; t < 5; ++t)
            {
                xs[i](t) = rnd.get_integer_in_range(0, 12);
                ys[i](t) = static_cast<unsigned long>(rnd.get_integer_in_range(0, 5));
            }
        resizable_tensor x;
        net.to_tensor(xs.begin(), xs.end(), x);
        net.compute_parameter_gradients(x, ys.begin());
        std::vector<float> squares;
        accumulate_squared_gradients(net, squares, 2.0f);
        DLIB_TEST(squares.size() == v.size());
        std::vector<float> grads;
        visit_layer_parameter_gradients(net, [&grads](size_t, tensor& t) {
            grads.insert(grads.end(), t.begin(), t.end()); });
        DLIB_TEST(grads.size() == squares.size());
        double err = 0, total = 0;
        for (size_t i = 0; i < grads.size(); ++i)
        {
            err += std::abs(squares[i] - 2 * grads[i] * grads[i]);
            total += squares[i];
        }
        DLIB_TEST(total > 0);
        DLIB_TEST(err <= 1e-6 * total);

        // A network holding networks of its own counts the gradients of their layers too.
        net_type nested;
        set_up(nested);
        std::vector<float> nested_values;
        get_parameter_vector(nested, nested_values);
        resizable_tensor nx;
        nested.to_tensor(xs.begin(), xs.end(), nx);
        // The halting loss reads its last logit as the halting decision: four classes of five logits.
        std::vector<matrix<unsigned long, 0, 1>> nys(xs.size(), matrix<unsigned long, 0, 1>(5));
        for (auto& y : nys)
            for (long t = 0; t < y.size(); ++t)
                y(t) = static_cast<unsigned long>(rnd.get_integer_in_range(0, 4));
        nested.compute_parameter_gradients(nx, nys.begin());
        std::vector<float> nested_squares;
        accumulate_squared_gradients(nested, nested_squares);
        DLIB_TEST(nested_squares.size() == nested_values.size());
        size_t top_level = 0, nonzero = 0;
        visit_layer_parameters(nested, [&top_level](size_t, tensor& t) { top_level += t.size(); });
        for (float q : nested_squares)
            nonzero += q > 0 ? 1 : 0;
        DLIB_TEST_MSG(nonzero > top_level, nonzero << " " << top_level);

        // The experts of a mixture hold their parameters from the first pass on, whatever the
        // routing, so that the layout stays the same as batches route to other experts.
        using moe_net = gqa_moe_transformer_config<16, 1, 2, 1, 8, 3, 1>::network_type<true>;
        moe_net moe;
        {
            std::vector<matrix<int, 0, 1>> one(1, matrix<int, 0, 1>(4));
            one[0] = 1;
            resizable_tensor in;
            moe.to_tensor(one.begin(), one.end(), in);
            moe.forward(in);
        }
        const parameter_layout moe_layout = get_parameter_layout(moe);
        std::vector<float> moe_values;
        get_parameter_vector(moe, moe_values);
        DLIB_TEST(moe_values.size() == moe_layout.size() && moe_values.size() == count_parameters(moe));
        std::vector<matrix<int, 0, 1>> mx(6, matrix<int, 0, 1>(4));
        std::vector<matrix<unsigned long, 0, 1>> my(6, matrix<unsigned long, 0, 1>(4));
        for (size_t i = 0; i < mx.size(); ++i)
            for (long t = 0; t < 4; ++t)
            {
                mx[i](t) = rnd.get_integer_in_range(0, 16);
                my[i](t) = static_cast<unsigned long>(rnd.get_integer_in_range(0, 16));
            }
        resizable_tensor min;
        moe.to_tensor(mx.begin(), mx.end(), min);
        moe.compute_parameter_gradients(min, my.begin());
        DLIB_TEST(get_parameter_layout(moe).fingerprint() == moe_layout.fingerprint());
        std::vector<float> moe_squares;
        accumulate_squared_gradients(moe, moe_squares);
        DLIB_TEST(moe_squares.size() == moe_values.size());
        double moe_total = 0;
        bool moe_finite = true;
        for (float q : moe_squares)
        {
            moe_finite = moe_finite && std::isfinite(q) && q >= 0;
            moe_total += q;
        }
        DLIB_TEST(moe_finite && moe_total > 0);
        std::vector<float> moe_after;
        get_parameter_vector(moe, moe_after);
        set_parameter_vector(moe, moe_values);
        std::vector<float> moe_back;
        get_parameter_vector(moe, moe_back);
        DLIB_TEST(moe_back == moe_values && moe_after != moe_values);

        // Splitting a block keeps the offsets and the size.
        parameter_layout split = layout;
        const size_t index = split.num_blocks() - 1;
        const parameter_block whole = split.block(index);
        split.split_block(index, { { 2, whole.cols } });
        DLIB_TEST(split.size() == layout.size());
        DLIB_TEST(split.block(index).offset == whole.offset);
        DLIB_TEST(split.block(index + 1).offset == whole.offset + 2 * static_cast<size_t>(whole.cols));
        DLIB_TEST(split.fingerprint() != layout.fingerprint());

        std::ostringstream sout;
        serialize(split, sout);
        std::istringstream sin(sout.str());
        parameter_layout read;
        deserialize(read, sin);
        DLIB_TEST(read == split);
    }

    void test_weighted_median ()
    {
        DLIB_TEST(weighted_median(std::vector<double>{ 5, 1, 3, 9 }, std::vector<double>{ 1, 1, 1, 1 }) == 3);
        DLIB_TEST(weighted_median(std::vector<double>{ 5, 1, 3, 9 }, std::vector<double>{ 0, 0, 0, 1 }) == 9);
        DLIB_TEST(weighted_median(std::vector<double>{ 5, 1, 3, 9 }, std::vector<double>{ 1, 10, 1, 1 }) == 1);
        DLIB_TEST(weighted_median(std::vector<float>{ 2 }, std::vector<double>{ 0.5 }) == 2);
    }

    void test_delta_codec ()
    {
        parameter_layout layout;
        layout.add_block(40, 30);
        layout.add_block(1, 77);
        layout.add_block(13, 5);
        dlib::rand rnd(11);
        std::vector<float> delta(layout.size());
        for (float& x : delta) x = static_cast<float>(rnd.get_random_gaussian());
        double norm = 0;
        for (float x : delta) norm += x * x;

        for (int bits : { 32, 8, 4 })
            for (double keep : { 1.0, 0.25, 0.01 })
            {
                delta_codec_options options;
                options.bits = bits;
                options.keep_fraction = keep;
                delta_encoder encoder(options);
                compressed_delta packed;
                encoder.encode(layout, delta, packed);
                std::ostringstream sout;
                serialize(packed, sout);
                std::istringstream sin(sout.str());
                compressed_delta read;
                deserialize(read, sin);
                std::vector<float> decoded;
                decode_delta(read, decoded);
                DLIB_TEST(decoded.size() == delta.size());
                // What was sent plus what was kept is the update, exactly for error feedback.
                double gap = 0, err = 0;
                for (size_t i = 0; i < delta.size(); ++i)
                {
                    gap = std::max(gap, static_cast<double>(std::abs(decoded[i] + encoder.residual()[i] - delta[i])));
                    err += (decoded[i] - delta[i]) * (decoded[i] - delta[i]);
                }
                DLIB_TEST(gap < 1e-5);
                if (keep == 1.0)
                    DLIB_TEST(std::sqrt(err / norm) < (bits == 32 ? 1e-7 : bits == 8 ? 0.01 : 0.15));
                if (keep < 1.0)
                    DLIB_TEST(read.kept() < delta.size());

                // The residual reaches the next encoding.
                compressed_delta second;
                std::vector<float> zero(delta.size(), 0.0f), next;
                encoder.encode(layout, zero, second);
                decode_delta(second, next);
                double carried = 0;
                for (size_t i = 0; i < next.size(); ++i) carried += std::abs(next[i]);
                DLIB_TEST(keep == 1.0 && bits == 32 ? carried == 0 : carried > 0);
            }

        // An update whose transmission failed goes back to the residual: the next encoding carries
        // it with its own delta, so that what is delivered stays what was given.
        for (int bits : { 8, 4 })
        {
            delta_codec_options options;
            options.bits = bits;
            options.keep_fraction = 0.25;
            delta_encoder encoder(options);
            compressed_delta lost, sent;
            encoder.encode(layout, delta, lost);
            std::vector<float> second(delta.size());
            for (float& x : second) x = static_cast<float>(rnd.get_random_gaussian());
            encoder.encode(layout, second, sent);
            // Reinstated after a later encoding: the order of the losses does not matter.
            encoder.reinstate(lost);
            std::vector<float> delivered;
            decode_delta(sent, delivered);
            double gap = 0;
            for (size_t i = 0; i < delta.size(); ++i)
                gap = std::max(gap, static_cast<double>(std::abs(delivered[i] + encoder.residual()[i] -
                    (delta[i] + second[i]))));
            DLIB_TEST(gap < 1e-5);
        }

        // Blocks left out of an encoding carry nothing and wait in the residual, which the next
        // encoding that sends them carries whole.
        for (int bits : { 32, 8, 4 })
            for (double keep : { 1.0, 0.25 })
            {
                delta_codec_options options;
                options.bits = bits;
                options.keep_fraction = keep;
                delta_encoder encoder(options);
                const std::vector<bool> first = { true, false, true }, second = { false, true, false };
                compressed_delta packed;
                encoder.encode(layout, delta, first, packed);
                std::ostringstream sout;
                serialize(packed, sout);
                std::istringstream sin(sout.str());
                compressed_delta read;
                deserialize(read, sin);
                std::vector<float> decoded;
                decode_delta(read, decoded);
                const parameter_block& held = layout.blocks()[1];
                double gap = 0, leaked = 0;
                for (size_t i = 0; i < delta.size(); ++i)
                    gap = std::max(gap, static_cast<double>(std::abs(decoded[i] + encoder.residual()[i] - delta[i])));
                for (size_t i = held.offset; i < held.offset + held.size; ++i)
                {
                    leaked += std::abs(decoded[i]);
                    gap = std::max(gap, static_cast<double>(std::abs(encoder.residual()[i] - delta[i])));
                }
                DLIB_TEST(gap < 1e-5);
                DLIB_TEST(leaked == 0);

                const std::vector<float> zero(delta.size(), 0.0f);
                const std::vector<float> before = encoder.residual();
                compressed_delta later;
                encoder.encode(layout, zero, second, later);
                std::ostringstream lout;
                serialize(later, lout);
                std::istringstream lin(lout.str());
                compressed_delta later_read;
                deserialize(later_read, lin);
                std::vector<float> carried;
                decode_delta(later_read, carried);
                double moved = 0, sent = 0;
                for (size_t i = 0; i < delta.size(); ++i)
                {
                    const bool in_held = i >= held.offset && i < held.offset + held.size;
                    if (in_held)
                        sent += std::abs(carried[i]);
                    else
                        moved = std::max(moved, static_cast<double>(std::abs(carried[i]) +
                            std::abs(encoder.residual()[i] - before[i])));
                }
                DLIB_TEST(moved == 0);
                DLIB_TEST(sent > 0);
                if (bits == 32 && keep == 1.0)
                    for (size_t i = held.offset; i < held.offset + held.size; ++i)
                        DLIB_TEST(carried[i] == delta[i] && encoder.residual()[i] == 0);
            }

        // A payload whose tables disagree, or whose positions leave their block, is refused.
        delta_codec_options sparse;
        sparse.keep_fraction = 0.1;
        delta_encoder encoder(sparse);
        compressed_delta packed;
        encoder.encode(layout, delta, packed);
        std::ostringstream sout;
        serialize(packed, sout);
        const std::string good = sout.str();
        int refusals = 0;
        for (size_t at = 20; at < good.size(); at += 7)
        {
            std::string bad = good;
            bad[at] = static_cast<char>(bad[at] ^ 0x5a);
            try
            {
                std::istringstream sin(bad);
                compressed_delta read;
                deserialize(read, sin);
                std::vector<float> out;
                decode_delta(read, out);
                DLIB_TEST(out.size() == layout.size());
            }
            catch (const serialization_error&) { ++refusals; }
        }
        DLIB_TEST(refusals > 0);
    }

    void test_consolidator ()
    {
        parameter_layout layout;
        layout.add_block(24, 16);
        layout.add_block(1, 16);
        dlib::rand rnd(7);
        std::vector<float> signal(layout.size());
        for (float& x : signal) x = static_cast<float>(rnd.get_random_gaussian());

        // The plain average of identical updates is the update.
        consolidation_options options;
        options.method = consolidation_method::average;
        delta_consolidator average(layout, options);
        average.add(signal, 1.0);
        average.add(signal, 3.0);
        DLIB_TEST(average.consolidate());
        for (size_t i = 0; i < signal.size(); ++i)
            DLIB_TEST(std::abs(average.proposal()[i] - signal[i]) < 1e-6);
        DLIB_TEST(average.step_size(1.0) == 1.0);

        // Nesterov: the second identical round carries the momentum of the first.
        options.method = consolidation_method::outer_momentum;
        options.outer_momentum = 0.9;
        delta_consolidator outer(layout, options);
        outer.add(signal, 1.0);
        DLIB_TEST(outer.consolidate());
        outer.commit();
        outer.add(signal, 1.0);
        DLIB_TEST(outer.consolidate());
        const float mu = static_cast<float>(options.outer_momentum);
        for (size_t i = 0; i < signal.size(); ++i)
        {
            const float b = mu * signal[i] + signal[i];
            DLIB_TEST(std::abs(outer.proposal()[i] - (signal[i] + mu * b)) < 1e-5);
        }
        DLIB_TEST(outer.round() == 1);

        // Replicas that cancel out leave no direction; replicas that agree keep theirs.
        options = consolidation_options();
        options.spectral_clip = 1.5;
        delta_consolidator full(layout, options);
        std::vector<float> opposite = signal;
        for (float& x : opposite) x = -x;
        full.add(signal, 1.0);
        full.add(opposite, 1.0);
        DLIB_TEST(full.consolidate());
        double left = 0;
        for (float x : full.proposal()) left += std::abs(x);
        DLIB_TEST(left < 1e-4);
        full.reject();
        DLIB_TEST(full.round() == 1);

        options.spectral_clip = 0;
        options.outer_momentum = 0.9;
        delta_consolidator agree(layout, options);
        agree.add(signal, 1.0);
        agree.add(signal, 1.0);
        DLIB_TEST(agree.consolidate());
        // The momentum is zero at the first round: the proposal is (1 + mu) times the update.
        for (size_t i = 0; i < signal.size(); ++i)
            DLIB_TEST(std::abs(agree.proposal()[i] - (1 + mu) * signal[i]) < 1e-4);

        // A replica far larger than the others is brought back within the norm bound.
        options.consensus_power = 0;
        options.curvature_mix = 0;
        delta_consolidator bounded(layout, options);
        std::vector<float> huge = signal;
        for (float& x : huge) x *= 1000;
        bounded.add(signal, 1.0);
        bounded.add(signal, 1.0);
        bounded.add(huge, 1.0);
        DLIB_TEST(bounded.consolidate());
        double pn = 0, sn = 0;
        for (size_t i = 0; i < signal.size(); ++i)
        {
            pn += bounded.proposal()[i] * bounded.proposal()[i];
            sn += signal[i] * signal[i];
        }
        DLIB_TEST(std::sqrt(pn) < (1 + mu) * 2 * std::sqrt(sn));

        // Curvature moves the mean towards the replica that measured more of it.
        options = consolidation_options();
        options.consensus_power = 0;
        options.spectral_clip = 0;
        options.curvature_mix = 1;
        delta_consolidator curved(layout, options);
        std::vector<float> sharp(layout.size(), 1.0f), flat(layout.size(), 1.0f);
        for (size_t i = 0; i < layout.block(1).size; ++i)
        {
            sharp[layout.block(1).offset + i] = i == 0 ? 9.0f : 1.0f;
            flat[layout.block(1).offset + i] = 1.0f;
        }
        curvature_summary cs, cf;
        cs.build(layout, sharp);
        cf.build(layout, flat);
        std::vector<float> one(layout.size(), 1.0f), zero(layout.size(), 0.0f);
        curved.add(one, 1.0, cs);
        curved.add(zero, 1.0, cf);
        DLIB_TEST(curved.consolidate());
        const size_t at = layout.block(1).offset;
        DLIB_TEST(curved.proposal()[at] > curved.proposal()[at + 1]);

        // Stale contributions are ignored; malformed ones are refused without effect.
        options = consolidation_options();
        delta_consolidator stale(layout, options);
        stale.reject();
        stale.reject();
        stale.add(signal, 1.0, curvature_summary(), 0);
        DLIB_TEST(!stale.consolidate());
        bool refused = false;
        try { stale.add(std::vector<float>(3), 1.0); }
        catch (const dlib::error&) { refused = true; }
        DLIB_TEST(refused && stale.num_contributions() == 1);
        refused = false;
        try { stale.add(signal, -1.0); }
        catch (const dlib::error&) { refused = true; }
        DLIB_TEST(refused && stale.num_contributions() == 1);

        DLIB_TEST(delta_consolidator::choose_multiplier({ { 1.0, 0.9, 0.8, 0.95 }, { 1.0, 0.95, 0.9, 1.1 } },
            { 1, 1 }) == 2);
        DLIB_TEST(delta_consolidator::choose_multiplier({ { 1.0, 1.2, 1.3, 1.4 } }, { 1 }) == 0);
        /* Two replicas: the mean of the changes, so a step that helps one replica and harms the
           other almost as much loses to a step that helps both, and one that harms the other
           as much is not taken. */
        DLIB_TEST(delta_consolidator::choose_multiplier({ { 1.0, 0.5, 0.9 }, { 1.0, 1.4, 0.9 } }, { 1, 1 }) == 2);
        DLIB_TEST(delta_consolidator::choose_multiplier({ { 1.0, 0.5 }, { 1.0, 1.5 } }, { 1, 1 }) == 0);
        // Three replicas: the median, so a replica reporting an extreme loss is outvoted.
        DLIB_TEST(delta_consolidator::choose_multiplier(
            { { 1.0, 0.9, 0.95 }, { 1.0, 0.92, 0.96 }, { 1.0, 1.0, -100.0 } }, { 1, 1, 1 }) == 1);
        /* Four replicas: the mean of the two middle changes. A step two replicas find slightly
           better and two much worse is not taken; a replica reporting an extreme gain does not
           have a step taken that two of the three others find worse, and one reporting an
           extreme loss does not have the round rejected when the three others find the step
           better. */
        DLIB_TEST(delta_consolidator::choose_multiplier({ { 1.0, 0.7 }, { 1.0, 0.99 }, { 1.0, 1.5 }, { 1.0, 1.6 } },
            { 1, 1, 1, 1 }) == 0);
        DLIB_TEST(delta_consolidator::choose_multiplier({ { 1.0, -1e9 }, { 1.0, 0.99 }, { 1.0, 1.4 }, { 1.0, 1.5 } },
            { 1, 1, 1, 1 }) == 0);
        DLIB_TEST(delta_consolidator::choose_multiplier({ { 1.0, 1e9 }, { 1.0, 0.8 }, { 1.0, 0.9 }, { 1.0, 0.95 } },
            { 1, 1, 1, 1 }) == 1);
        /* A candidate loss that is not finite counts as an infinite increase: the median of the
           first candidate is +0.2 and the second one, whose median is -0.04, is chosen. A
           replica whose current loss is not finite is left out of every candidate. */
        const double infinite = std::numeric_limits<double>::infinity();
        const double not_a_number = std::numeric_limits<double>::quiet_NaN();
        DLIB_TEST(delta_consolidator::choose_multiplier({ { 1.0, 0.1, 0.96 }, { 1.0, 1.2, 0.95 },
            { 1.0, infinite, 0.97 } }, { 1, 1, 1 }) == 2);
        DLIB_TEST(delta_consolidator::choose_multiplier({ { 1.0, not_a_number }, { 1.0, 0.9 } }, { 1, 1 }) == 0);
        DLIB_TEST(delta_consolidator::choose_multiplier({ { not_a_number, 2.0 }, { 1.0, 0.9 }, { 1.0, 0.95 } },
            { 1, 1, 1 }) == 1);

        // The state of a consolidator survives serialization.
        agree.commit();
        std::ostringstream sout;
        serialize(agree, sout);
        std::istringstream sin(sout.str());
        delta_consolidator read;
        deserialize(read, sin);
        DLIB_TEST(read.round() == agree.round());
        DLIB_TEST(read.momentum() == agree.momentum());
        DLIB_TEST(read.layout() == layout);

        // The step is deterministic and stays within the trust ratio.
        std::vector<float> params(layout.size(), 0.5f), again(layout.size(), 0.5f);
        apply_consolidated_step(layout, params, signal, 10.0, 0.1);
        apply_consolidated_step(layout, again, signal, 10.0, 0.1);
        DLIB_TEST(parameter_digest(params) == parameter_digest(again));
        for (const parameter_block& b : layout.blocks())
        {
            double moved = 0, base = 0;
            for (size_t i = 0; i < b.size; ++i)
            {
                moved += (params[b.offset + i] - 0.5) * (params[b.offset + i] - 0.5);
                base += 0.25;
            }
            DLIB_TEST(std::sqrt(moved) <= 0.1 * std::sqrt(base) * 1.0001);
        }

        DLIB_TEST(std::abs(scale_adam_beta2(0.95, 1, 8) - std::pow(0.95, 1.0 / 8)) < 1e-12);
        std::vector<float> d = signal;
        dlib::rand nr(1);
        privatize_delta(d, 1.0, 0.0, nr);
        double dn = 0;
        for (float x : d) dn += x * x;
        DLIB_TEST(std::abs(std::sqrt(dn) - 1.0) < 1e-4);

        // Any generator with get_random_gaussian() draws the noise: one that gives 1 every time adds the
        // standard deviation, noise_multiplier times clip_norm, to every value of the clipped update.
        struct unit_generator
        {
            double get_random_gaussian() { return 1.0; }
        } unit;
        double signal_norm = 0;
        for (float x : signal) signal_norm += static_cast<double>(x) * x;
        signal_norm = std::sqrt(signal_norm);
        std::vector<float> clipped = signal, noised = signal;
        privatize_delta(clipped, 0.5, 0.0, nr);
        const double before = privatize_delta(noised, 0.5, 2.0, unit);
        DLIB_TEST(std::abs(before - signal_norm) < 1e-3 * (1 + signal_norm));
        bool shifted = true;
        for (size_t i = 0; i < signal.size(); ++i)
            shifted = shifted && std::abs(noised[i] - (clipped[i] + 1.0f)) < 1e-5;
        DLIB_TEST(shifted);
    }

    // The trimmed mean written plainly, coordinate by coordinate, to check the consolidator against. When
    // carried is given, a contribution carries its value at a coordinate where it holds 1, the trim there is
    // the integer part of fraction times the values carried, below half of them, and a value not carried
    // counts as zero in the weights.
    std::vector<float> trimmed_reference (
        const parameter_layout& layout,
        const std::vector<std::vector<float>>& deltas,
        const std::vector<double>& weights,
        const std::vector<curvature_summary>& curvatures,
        float alpha,
        float ceiling,
        float gamma,
        size_t trim,
        const std::vector<std::vector<float>>* carried = nullptr,
        double fraction = 0
    )
    {
        const size_t m = deltas.size(), n = layout.size();
        double heaviest = 0;
        for (double w : weights) heaviest = std::max(heaviest, w);
        std::vector<std::vector<float>> f(m, std::vector<float>(n, 1.0f));
        for (size_t u = 0; u < m; ++u)
        {
            if (!(alpha > 0) || curvatures[u].empty())
                continue;
            for (size_t b = 0; b < layout.num_blocks(); ++b)
            {
                const parameter_block& blk = layout.block(b);
                std::vector<float> e(blk.size);
                curvatures[u].expand_normalized(b, e.data());
                for (size_t i = 0; i < blk.size; ++i)
                    f[u][blk.offset + i] = (1 - alpha) + alpha * (e[i] <= ceiling ? e[i] : ceiling);
            }
        }
        std::vector<float> out(n, 0.0f);
        for (size_t i = 0; i < n; ++i)
        {
            std::vector<std::pair<float, size_t>> sorted;
            std::vector<bool> keep(m, false);
            for (size_t u = 0; u < m; ++u)
            {
                if (carried && !((*carried)[u][i] > 0))
                    keep[u] = true;
                else
                    sorted.push_back(std::make_pair(deltas[u][i], u));
            }
            std::sort(sorted.begin(), sorted.end());
            const size_t k = sorted.size();
            const size_t t = !carried ? trim : k == 0 ? 0 : std::min((k - 1) / 2,
                static_cast<size_t>(std::floor(fraction * static_cast<double>(k) + 1e-9)));
            for (size_t r = t; r + t < k; ++r)
                keep[sorted[r].second] = true;
            float num = 0, den = 0, mag = 0;
            for (size_t u = 0; u < m; ++u)
            {
                if (!keep[u])
                    continue;
                const float wk = static_cast<float>(weights[u] / heaviest);
                num += wk * f[u][i] * deltas[u][i];
                den += wk * f[u][i];
                mag += wk * f[u][i] * std::abs(deltas[u][i]);
            }
            float v = den > 0 ? num / den : 0.0f;
            if (gamma > 0)
                v = mag > 0 ? v * std::pow(std::abs(num) / mag, gamma) : 0.0f;
            out[i] = v;
        }
        return out;
    }

    void test_trimmed_mean ()
    {
        // A matrix block larger than the range the consolidator reads at a time, a vector, a small matrix.
        parameter_layout layout;
        layout.add_block(70, 100);
        layout.add_block(1, 37);
        layout.add_block(3, 5);
        dlib::rand rnd(11);
        const size_t m = 7;
        std::vector<std::vector<float>> deltas(m, std::vector<float>(layout.size()));
        std::vector<double> weights(m);
        std::vector<curvature_summary> curvatures(m);
        for (size_t u = 0; u < m; ++u)
        {
            for (float& x : deltas[u]) x = static_cast<float>(rnd.get_random_gaussian());
            weights[u] = 1 + u;
            std::vector<float> diagonal(layout.size());
            for (float& x : diagonal) x = static_cast<float>(rnd.get_random_double() * 4);
            curvatures[u].build(layout, diagonal);
        }
        // Equal values at some coordinates, which the order of the replicas tells apart.
        for (size_t u = 0; u < m; ++u)
            deltas[u][5] = deltas[u][6000] = 0.5f;

        // The expansion of a range is the range of the expansion, bit for bit.
        for (size_t b = 0; b < layout.num_blocks(); ++b)
        {
            const parameter_block& blk = layout.block(b);
            std::vector<float> whole(blk.size), part(blk.size);
            curvatures[2].expand_normalized(b, whole.data());
            const size_t cuts[][2] = { {0, blk.size}, {blk.size / 3, blk.size - 1}, {blk.size - 1, blk.size},
                                       {blk.size / 2, blk.size / 2} };
            for (const auto& cut : cuts)
            {
                curvatures[2].expand_normalized(b, cut[0], cut[1], part.data());
                DLIB_TEST(std::equal(part.begin(), part.begin() + (cut[1] - cut[0]), whole.begin() + cut[0]));
            }
        }

        // Plain average: two of the seven replicas trimmed at each end.
        consolidation_options options;
        options.method = consolidation_method::average;
        options.trim_fraction = 0.3;
        delta_consolidator average(layout, options);
        for (size_t u = 0; u < m; ++u)
            average.add(deltas[u], weights[u], curvatures[u]);
        DLIB_TEST(average.consolidate());
        std::vector<float> expected = trimmed_reference(layout, deltas, weights, curvatures, 0, 1, 0, 2);
        double gap = 0;
        for (size_t i = 0; i < expected.size(); ++i)
            gap = std::max(gap, (double)std::abs(average.proposal()[i] - expected[i]));
        DLIB_TEST_MSG(gap < 1e-6, gap);

        // The whole procedure: curvature and consensus on the trimmed values.
        options = consolidation_options();
        options.norm_bound = 0;
        options.trim_fraction = 0.3;
        delta_consolidator full(layout, options);
        for (size_t u = 0; u < m; ++u)
            full.add(deltas[u], weights[u], curvatures[u]);
        DLIB_TEST(full.consolidate());
        expected = trimmed_reference(layout, deltas, weights, curvatures, 0.5f, 10.0f, 0.5f, 2);
        gap = 0;
        for (size_t i = 0; i < expected.size(); ++i)
            gap = std::max(gap, (double)std::abs(full.proposal()[i] - expected[i]));
        DLIB_TEST_MSG(gap < 1e-6, gap);

        // Compressed contributions that keep every value give what their decoded values give, bit for bit;
        // those that keep a part of them carry those values alone, the trimming taken among them.
        for (const double keep : { 1.0, 0.4 })
        {
            delta_codec_options codec;
            codec.keep_fraction = keep;
            codec.bits = 4;
            delta_consolidator packed(layout, options), dense(layout, options);
            std::vector<std::vector<float>> decoded_all(m), carried(m);
            for (size_t u = 0; u < m; ++u)
            {
                delta_encoder enc(codec);
                compressed_delta c;
                enc.encode(layout, deltas[u], c);
                std::vector<float> decoded;
                decode_delta(c, decoded);
                // The reader gives the decoded values, and which it kept, whatever the lengths it reads.
                impl::delta_reader reader(c);
                std::vector<float> read(decoded.size()), kept(decoded.size());
                for (size_t at = 0, len = 1; at < read.size(); at += len, len = len * 3 + 1)
                    reader.read(std::min(len, read.size() - at), read.data() + at, kept.data() + at);
                DLIB_TEST(read == decoded && reader.position() == decoded.size());
                size_t count = 0;
                for (float x : kept)
                    count += x > 0 ? 1 : 0;
                DLIB_TEST(keep < 1 ? count < decoded.size() : count == decoded.size());
                packed.add(c, weights[u], curvatures[u]);
                dense.add(decoded, weights[u], curvatures[u]);
                decoded_all[u] = decoded;
                carried[u] = kept;
            }
            DLIB_TEST(packed.consolidate() && dense.consolidate());
            if (keep == 1.0)
            {
                DLIB_TEST(packed.proposal() == dense.proposal());
            }
            else
            {
                const std::vector<float> want = trimmed_reference(layout, decoded_all, weights, curvatures, 0.5f,
                    10.0f, 0.5f, 0, &carried, options.trim_fraction);
                double worst = 0;
                for (size_t i = 0; i < want.size(); ++i)
                    worst = std::max(worst, (double)std::abs(packed.proposal()[i] - want[i]));
                DLIB_TEST_MSG(worst < 1e-5, worst);
            }
        }

        // Too few replicas for the fraction: nothing is trimmed, the result is the untrimmed one.
        options.trim_fraction = 0.2;
        consolidation_options untrimmed = options;
        untrimmed.trim_fraction = 0;
        delta_consolidator four(layout, options), plain(layout, untrimmed);
        for (size_t u = 0; u < 4; ++u)
        {
            four.add(deltas[u], weights[u], curvatures[u]);
            plain.add(deltas[u], weights[u], curvatures[u]);
        }
        DLIB_TEST(four.consolidate() && plain.consolidate());
        DLIB_TEST(four.proposal() == plain.proposal());

        // Two hostile replicas among ten, trimmed at each end, leave every coordinate within the honest values.
        for (int method = 0; method < 3; ++method)
        {
            consolidation_options o;
            o.method = static_cast<consolidation_method>(method);
            o.outer_momentum = 0;
            o.trim_fraction = 0.2;
            delta_consolidator robust(layout, o);
            std::vector<float> low(layout.size(), std::numeric_limits<float>::infinity());
            std::vector<float> high(layout.size(), -std::numeric_limits<float>::infinity());
            for (size_t u = 0; u < 8; ++u)
            {
                std::vector<float> d(layout.size());
                for (size_t i = 0; i < d.size(); ++i)
                {
                    d[i] = static_cast<float>(rnd.get_random_double() * 2 - 1);
                    low[i] = std::min(low[i], d[i]);
                    high[i] = std::max(high[i], d[i]);
                }
                robust.add(d, 1.0);
            }
            std::vector<float> hostile(layout.size(), 1e30f);
            robust.add(hostile, 1e6);
            for (float& x : hostile) x = -x;
            robust.add(hostile, 1e6);
            DLIB_TEST(robust.consolidate());
            bool inside = true;
            for (size_t i = 0; i < layout.size(); ++i)
            {
                // The consensus shrinks the mean toward zero, which stays within the honest range here.
                const float v = robust.proposal()[i];
                inside = inside && v >= std::min(low[i], 0.0f) - 1e-6f && v <= std::max(high[i], 0.0f) + 1e-6f;
            }
            DLIB_TEST_MSG(inside, method);
        }

        // Hostile replicas that declare huge weights, set aside at every coordinate, leave the mean of
        // the honest values whatever weight they declare.
        for (double hostile_weight : {1.0, 1e30, 1e300})
        {
            parameter_layout small;
            small.add_block(1, 8);
            consolidation_options o;
            o.method = consolidation_method::average;
            o.trim_fraction = 0.2;
            delta_consolidator heavy(small, o);
            for (int u = 0; u < 6; ++u)
                heavy.add(std::vector<float>(8, 0.5f + 0.1f * u), 1.0);
            std::vector<float> big(8, 1e30f);
            heavy.add(big, hostile_weight);
            heavy.add(big, hostile_weight);
            for (float& x : big) x = -x;
            heavy.add(big, hostile_weight);
            heavy.add(big, hostile_weight);
            DLIB_TEST(heavy.consolidate());
            bool honest = true;
            for (float v : heavy.proposal())
                honest = honest && std::abs(v - 0.75f) < 1e-5f;
            DLIB_TEST_MSG(honest, hostile_weight << " " << heavy.proposal()[0]);
        }

        // Larger groups: the values set aside are found in passes for four of twenty at each end, and by
        // selection for eighteen of forty.
        const size_t group_sizes[] = { 20, 40 };
        const double group_fractions[] = { 0.2, 0.45 };
        for (int k = 0; k < 2; ++k)
        {
            const size_t mm = group_sizes[k];
            std::vector<std::vector<float>> many(mm, std::vector<float>(layout.size()));
            std::vector<double> many_weights(mm);
            for (size_t u = 0; u < mm; ++u)
            {
                for (float& x : many[u]) x = static_cast<float>(rnd.get_random_gaussian());
                many_weights[u] = 1 + u % 5;
            }
            consolidation_options o;
            o.method = consolidation_method::average;
            o.trim_fraction = group_fractions[k];
            delta_consolidator group(layout, o);
            for (size_t u = 0; u < mm; ++u)
                group.add(many[u], many_weights[u]);
            DLIB_TEST(group.consolidate());
            const size_t trim = static_cast<size_t>(std::floor(group_fractions[k] * mm + 1e-9));
            const std::vector<float> want = trimmed_reference(layout, many, many_weights,
                std::vector<curvature_summary>(mm), 0, 1, 0, trim);
            gap = 0;
            for (size_t i = 0; i < want.size(); ++i)
                gap = std::max(gap, (double)std::abs(group.proposal()[i] - want[i]));
            DLIB_TEST_MSG(gap < 1e-6, mm << " " << gap);
        }

        // Sparse updates: each of twenty replicas keeps a tenth of its values. The values set aside at a
        // coordinate are taken among those the replicas carry there, a value a replica does not carry
        // counting as zero in the mean, so that a coordinate one or two replicas carry keeps their values.
        {
            const size_t ms = 20;
            delta_codec_options sparse;
            sparse.keep_fraction = 0.1;
            sparse.bits = 32;
            std::vector<compressed_delta> packed(ms);
            std::vector<std::vector<float>> carried(ms);
            std::vector<double> sparse_weights(ms);
            for (size_t u = 0; u < ms; ++u)
            {
                std::vector<float> d(layout.size());
                for (float& x : d) x = static_cast<float>(rnd.get_random_gaussian());
                // A few coordinates every replica moves, among which two outliers.
                for (size_t i = 0; i < 4; ++i)
                    d[i] = 30 + static_cast<float>(u);
                delta_encoder enc(sparse);
                enc.encode(layout, d, packed[u]);
                decode_delta(packed[u], carried[u]);
                sparse_weights[u] = 1 + u % 3;
            }
            const double fractions[] = { 0.1, 0.2 };
            for (double fraction : fractions)
            {
                consolidation_options o;
                o.method = consolidation_method::average;
                o.trim_fraction = fraction;
                delta_consolidator group(layout, o);
                for (size_t u = 0; u < ms; ++u)
                    group.add(packed[u], sparse_weights[u]);
                DLIB_TEST(group.consolidate());
                double worst = 0;
                size_t lone = 0, lone_kept = 0, trimmed = 0;
                for (size_t i = 0; i < layout.size(); ++i)
                {
                    std::vector<std::pair<float, size_t>> c;
                    double absent = 0;
                    for (size_t u = 0; u < ms; ++u)
                    {
                        if (carried[u][i] != 0)
                            c.push_back(std::make_pair(carried[u][i], u));
                        else
                            absent += sparse_weights[u];
                    }
                    std::sort(c.begin(), c.end());
                    const size_t k = c.size();
                    const size_t t = k == 0 ? 0 : std::min((k - 1) / 2,
                        static_cast<size_t>(std::floor(fraction * static_cast<double>(k) + 1e-9)));
                    double num = 0, den = absent;
                    for (size_t r = t; r + t < k; ++r)
                    {
                        num += sparse_weights[c[r].second] * c[r].first;
                        den += sparse_weights[c[r].second];
                    }
                    const double want = den > 0 ? num / den : 0;
                    worst = std::max(worst, std::abs(group.proposal()[i] - want));
                    if (k == 1)
                    {
                        ++lone;
                        lone_kept += group.proposal()[i] != 0 ? 1 : 0;
                    }
                    trimmed += t > 0 ? 1 : 0;
                }
                DLIB_TEST_MSG(worst < 1e-5, fraction << " " << worst);
                DLIB_TEST(lone > 0 && lone_kept == lone && trimmed >= 4);
                // A coordinate every replica moves sets aside its two lowest and its two highest values for
                // a tenth: the weighted mean of 32 to 47 remains.
                if (fraction == 0.1)
                    DLIB_TEST(std::abs(group.proposal()[0] - 39.6) < 0.1);
            }
        }

        // The options keep the fraction, and the first version of the stream reads as no trimming.
        options.trim_fraction = 0.25;
        std::ostringstream sout;
        serialize(options, sout);
        std::istringstream sin(sout.str());
        consolidation_options back;
        deserialize(back, sin);
        DLIB_TEST(back.trim_fraction == 0.25 && back.step_multipliers == options.step_multipliers);
        std::ostringstream old;
        serialize(std::string("consolidation_options"), old);
        serialize(static_cast<int>(options.method), old);
        serialize(options.outer_learning_rate, old);
        serialize(options.outer_momentum, old);
        serialize(options.curvature_mix, old);
        serialize(options.curvature_ceiling, old);
        serialize(options.consensus_power, old);
        serialize(options.spectral_clip, old);
        serialize(options.spectral_rank, old);
        serialize(options.norm_bound, old);
        serialize(options.trust_ratio, old);
        serialize(options.staleness_decay, old);
        serialize(options.max_staleness, old);
        serialize(options.step_multipliers, old);
        std::istringstream oin(old.str());
        deserialize(back, oin);
        DLIB_TEST(back.trim_fraction == 0 && back.norm_bound == options.norm_bound);
        options.trim_fraction = 0.5;
        std::ostringstream wrong;
        serialize(options, wrong);
        std::istringstream win(wrong.str());
        bool refused = false;
        try { deserialize(back, win); }
        catch (const serialization_error&) { refused = true; }
        DLIB_TEST(refused);
    }

    // The spending of a replica that releases noisy updates and randomized votes.
    void test_privacy_accountant ()
    {
        privacy_accountant a;
        DLIB_TEST(a.epsilon(1e-5) == 0 && a.releases() == 0 && !a.unbounded());

        // One Gaussian release of multiplier 1: about 5.3 at delta 1e-5 by the conversion of RDP.
        a.add_gaussian(1.0);
        DLIB_TEST_MSG(a.epsilon(1e-5) > 5.25 && a.epsilon(1e-5) < 5.35, a.epsilon(1e-5));

        // Ten releases of multiplier 2 spend 1.25 alpha: 8.84 at delta 1e-5, against 10 times the epsilon
        // of a single release by plain addition.
        a.clear();
        a.add_gaussian(2.0, 10);
        const double ten = a.epsilon(1e-5);
        DLIB_TEST_MSG(std::abs(ten - 8.84) < 0.01, ten);
        privacy_accountant one;
        one.add_gaussian(2.0);
        DLIB_TEST(ten < 10 * one.epsilon(1e-5));
        DLIB_TEST(a.epsilon(1e-3) < a.epsilon(1e-5));

        // A pure mechanism of epsilon 1 converts to slightly above 1.
        privacy_accountant p;
        p.add_pure(1.0);
        DLIB_TEST(p.epsilon(1e-5) >= 1.0 && p.epsilon(1e-5) < 1.05);

        // Two series of releases composed spend what one series of all of them spends.
        privacy_accountant six, four, all;
        six.add_gaussian(2.0, 6);
        four.add_gaussian(2.0, 4);
        four.add_pure(1.0);
        all.add_gaussian(2.0, 10);
        all.add_pure(1.0);
        six.compose(four);
        DLIB_TEST(std::abs(six.epsilon(1e-5) - all.epsilon(1e-5)) < 1e-12 && six.releases() == 11 &&
                  !six.unbounded());
        privacy_accountant exact;
        exact.add_gaussian(0.0);
        six.compose(exact);
        DLIB_TEST(six.unbounded() && six.releases() == 12);

        // A release without noise is unbounded, and serialization keeps the spending.
        privacy_accountant u = a;
        u.add_gaussian(0.0);
        DLIB_TEST(u.unbounded() && std::isinf(u.epsilon(1e-5)));
        std::ostringstream sout;
        serialize(a, sout);
        privacy_accountant back;
        std::istringstream sin(sout.str());
        deserialize(back, sin);
        DLIB_TEST(back.epsilon(1e-5) == ten && back.releases() == 10);
        // Another object, or spending read on another grid of orders, is refused.
        std::ostringstream other;
        serialize(std::string("privacy_accountant_v0"), other);
        std::istringstream bad(other.str());
        bool refused = false;
        try { deserialize(back, bad); } catch (const serialization_error&) { refused = true; }
        DLIB_TEST(refused && back.epsilon(1e-5) == ten);
        std::ostringstream grid;
        serialize(std::string("privacy_accountant"), grid);
        serialize(std::vector<double>{2, 4}, grid);
        serialize(std::vector<double>{0.5, 1.0}, grid);
        serialize(false, grid);
        serialize(uint64(2), grid);
        std::istringstream bad_grid(grid.str());
        refused = false;
        try { deserialize(back, bad_grid); } catch (const serialization_error&) { refused = true; }
        DLIB_TEST(refused && back.epsilon(1e-5) == ten);
    }


    // Payloads and statistics that come from another host, forged or degenerate.
    void test_untrusted_inputs ()
    {
        compressed_delta last;
        auto forged = [&last](uint64 dimension, int32 bits, std::vector<uint64> sizes, std::vector<uint64> kept,
                              std::vector<float> scales, std::vector<unsigned char> codes)
        {
            std::ostringstream sout;
            serialize("compressed_delta", sout);
            serialize(dimension, sout);
            serialize(bits, sout);
            serialize(sizes, sout);
            serialize(kept, sout);
            serialize(std::vector<unsigned char>(), sout);
            serialize(scales, sout);
            serialize(codes, sout);
            std::istringstream sin(sout.str());
            try { deserialize(last, sin); }
            catch (const serialization_error&) { return false; }
            return true;
        };
        const float fmax = std::numeric_limits<float>::max();
        // Blocks larger than the dimension they claim, and scales whose codes overflow a float.
        DLIB_TEST(!forged(100, 8, { 150 }, { 150 }, std::vector<float>(5, 1.0f), std::vector<unsigned char>(150)));
        DLIB_TEST(!forged(32, 8, { 32 }, { 32 }, { fmax }, std::vector<unsigned char>(32)));
        DLIB_TEST(forged(32, 8, { 32 }, { 32 }, { 1.0f }, std::vector<unsigned char>(32)));
        // The codes -128 and -8 are the largest magnitudes a payload can carry.
        DLIB_TEST(!forged(32, 8, { 32 }, { 32 }, { fmax / 127 }, std::vector<unsigned char>(32, 0x80)));
        DLIB_TEST(!forged(32, 4, { 32 }, { 32 }, { fmax / 7 }, std::vector<unsigned char>(16, 0x00)));
        DLIB_TEST(forged(32, 4, { 32 }, { 32 }, { fmax / 8 }, std::vector<unsigned char>(16, 0x00)));
        DLIB_TEST(forged(32, 8, { 32 }, { 32 }, { fmax / 128 }, std::vector<unsigned char>(32, 0x80)));
        std::vector<float> edge;
        decode_delta(last, edge);
        for (float v : edge)
            DLIB_TEST(v == -fmax);
        const compressed_delta extreme = last;
        std::vector<unsigned char> raw(4 * 32, 0);
        const float nan = std::numeric_limits<float>::quiet_NaN();
        std::memcpy(&raw[8], &nan, sizeof(float));
        DLIB_TEST(!forged(32, 32, { 32 }, { 32 }, {}, raw));

        parameter_layout layout;
        layout.add_block(8, 6);
        // A replica declaring an enormous weight moves the mean, never past the norm bound.
        delta_consolidator c(layout, consolidation_options());
        std::vector<float> honest(layout.size(), 0.01f), hostile(layout.size(), 50.0f);
        for (int k = 0; k < 3; ++k)
            c.add(honest, 1.0);
        c.add(hostile, 1e30);
        DLIB_TEST(c.consolidate());
        double n = 0;
        for (float v : c.proposal())
        {
            DLIB_TEST(std::abs(v) <= std::numeric_limits<float>::max());
            n += v * v;
        }
        DLIB_TEST(std::sqrt(n) <= 2.5 * 0.01 * std::sqrt(static_cast<double>(layout.size())) * 1.001);

        /* A replica at the edge of the range of a float neither vetoes the round nor moves a
           block the others leave unchanged. */
        parameter_layout pair;
        pair.add_block(1, 16);
        pair.add_block(1, 16);
        delta_consolidator edged(pair, consolidation_options());
        std::vector<float> first_only(pair.size(), 0.0f);
        for (size_t i = 0; i < 16; ++i)
            first_only[i] = 0.01f;
        for (int k = 0; k < 3; ++k)
            edged.add(first_only, 1.0);
        edged.add(extreme, 1.0);
        DLIB_TEST(edged.consolidate());
        for (size_t i = 0; i < pair.size(); ++i)
        {
            const float v = edged.proposal()[i];
            DLIB_TEST(i < 16 ? std::abs(v) <= 0.025f * 1.001f : v == 0);
        }

        // Statistics too small for a float expand to finite values.
        std::vector<float> tiny(layout.size(), std::numeric_limits<float>::denorm_min());
        tiny[3] = 1e-30f;
        curvature_summary cs;
        cs.build(layout, tiny);
        std::vector<float> expanded(layout.size());
        cs.expand_normalized(0, expanded.data());
        for (float v : expanded)
            DLIB_TEST(v >= 0 && v <= 1e6f);

        DLIB_TEST(parameter_digest({ -0.0f, 1.0f }) == parameter_digest({ 0.0f, 1.0f }));
        delta_encoder enc;
        std::vector<float> bad(layout.size(), 0.0f);
        bad[2] = std::numeric_limits<float>::quiet_NaN();
        compressed_delta out;
        bool refused = false;
        try { enc.encode(layout, bad, out); }
        catch (const dlib::error&) { refused = true; }
        DLIB_TEST(refused && enc.residual().empty());
        // A quantized value too large for a scale the decoders accept is refused as well.
        bad[2] = 0.75f * fmax;
        refused = false;
        try { enc.encode(layout, bad, out); }
        catch (const dlib::error&) { refused = true; }
        DLIB_TEST(refused && enc.residual().empty());
    }

    void test_fragments ()
    {
        // Ten blocks of unequal sizes: a large first block, as an embedding is, then smaller ones.
        parameter_layout layout;
        layout.add_block(64, 32);
        for (long b = 0; b < 8; ++b)
            layout.add_block(8 + 2 * b, 16);
        layout.add_block(1, 40);
        const parameter_fragments strided(layout, 3, fragment_pattern::strided, 2);
        const parameter_fragments sequential(layout, 3, fragment_pattern::sequential, 2);
        DLIB_TEST(strided.count() == 3 && strided.num_blocks() == layout.num_blocks());
        // Each block in one fragment, the masks covering the layout once, every fragment holding values.
        for (const parameter_fragments* f : { &strided, &sequential })
        {
            std::vector<int> covered(layout.num_blocks(), 0);
            size_t values = 0;
            for (size_t k = 0; k < f->count(); ++k)
            {
                const std::vector<bool> mask = f->blocks(k);
                size_t held = 0;
                for (size_t b = 0; b < mask.size(); ++b)
                    if (mask[b])
                    {
                        ++covered[b];
                        held += layout.block(b).size;
                        DLIB_TEST(f->fragment_of(b) == k);
                    }
                DLIB_TEST(held == f->size(k) && held > 0);
                values += held;
            }
            DLIB_TEST(values == layout.size());
            for (int c : covered)
                DLIB_TEST(c == 1);
            DLIB_TEST(f->matches(layout));
        }
        /*
            Six units of 2048 (the large block alone), 480, 480, 288, 320 and 392 values, each the nearest to an
            equal share of the values left: the sequential pattern keeps them in runs, the strided one spreads
            each fragment over the depth, fragment 0 holding the first block and the seventh but not the second.
        */
        DLIB_TEST(strided.size(0) == 2336 && strided.size(1) == 800 && strided.size(2) == 872);
        DLIB_TEST(sequential.size(0) == 2528 && sequential.size(1) == 768 && sequential.size(2) == 712);
        DLIB_TEST(strided.fragment_of(0) == 0 && strided.fragment_of(1) == 1 && strided.fragment_of(6) == 0);
        for (size_t b = 1; b < layout.num_blocks(); ++b)
            DLIB_TEST(sequential.fragment_of(b) >= sequential.fragment_of(b - 1));
        DLIB_TEST(strided.scheduled(0) == 0 && strided.scheduled(4) == 1 && strided.scheduled(8) == 2);
        // More fragments than blocks: one block each.
        const parameter_fragments many(layout, 40);
        std::set<size_t> fragments_of_blocks;
        for (size_t b = 0; b < layout.num_blocks(); ++b)
            fragments_of_blocks.insert(many.fragment_of(b));
        DLIB_TEST(many.count() == layout.num_blocks() && fragments_of_blocks.size() == layout.num_blocks());
        // Units without bound, whose product with the count wraps around: one block each, never more units than blocks.
        const parameter_fragments unbounded(layout, 2, fragment_pattern::sequential,
            std::numeric_limits<size_t>::max() / 2 + 1);
        DLIB_TEST(unbounded.count() == 2 && unbounded.size(0) == 2752 && unbounded.size(1) == 1256);
        /*
            A large block at each end, as an output head and an embedding are, around twelve small ones: each large
            block makes a unit of its own, and the six other units share the small blocks evenly, two each.
        */
        parameter_layout ends;
        ends.add_block(64, 32);
        for (int k = 0; k < 12; ++k)
            ends.add_block(10, 10);
        ends.add_block(64, 32);
        const parameter_fragments around(ends, 4, fragment_pattern::strided, 2);
        DLIB_TEST(around.size(0) == 2248 && around.size(1) == 400 && around.size(2) == 400 && around.size(3) == 2248);
        // A copy through serialization, and a forged stream refused.
        std::ostringstream sout;
        serialize(strided, sout);
        parameter_fragments read;
        std::istringstream sin(sout.str());
        deserialize(read, sin);
        DLIB_TEST(read == strided && read.matches(layout));
        parameter_layout other = layout;
        other.add_block(1, 3);
        DLIB_TEST(!read.matches(other));
        // The default object reads back as such.
        std::ostringstream empty_out;
        serialize(parameter_fragments(), empty_out);
        std::istringstream empty_in(empty_out.str());
        deserialize(read, empty_in);
        DLIB_TEST(read == parameter_fragments() && read.count() == 0 && read.num_blocks() == 0);
        // Forged streams, each with one fault: refused.
        const auto refused = [](uint64 count, const std::vector<uint32>& fragment_of,
            const std::vector<uint64>& sizes) {
            std::ostringstream forged;
            serialize(std::string("parameter_fragments"), forged);
            serialize(count, forged);
            serialize(fragment_of, forged);
            serialize(sizes, forged);
            parameter_fragments into;
            try
            {
                std::istringstream fin(forged.str());
                deserialize(into, fin);
            }
            catch (const serialization_error&) { return true; }
            return false;
        };
        DLIB_TEST(!refused(2, {0, 1, 1}, {4, 6}));
        DLIB_TEST(refused(0, {0, 0}, {}));               // no fragment for blocks
        DLIB_TEST(refused(2, {0, 2, 1}, {4, 6}));        // a block of no fragment
        DLIB_TEST(refused(3, {0, 1}, {4, 6, 2}));        // more fragments than blocks
        DLIB_TEST(refused(3, {0, 1, 1}, {4, 6, 2}));     // a fragment that holds no block
        DLIB_TEST(refused(2, {0, 1, 1}, {4, 0}));        // a fragment of no value
        DLIB_TEST(refused(2, {0, 1, 1}, {4, 6, 2}));     // sizes of other fragments

        // The outer delta of a fragment, and the merge of the fragment synchronized.
        dlib::rand rnd(11);
        std::vector<float> shared(layout.size()), local(layout.size()), delta;
        for (size_t i = 0; i < layout.size(); ++i)
        {
            shared[i] = static_cast<float>(rnd.get_random_gaussian());
            local[i] = static_cast<float>(rnd.get_random_gaussian());
        }
        const std::vector<bool> first = strided.blocks(1);
        outer_delta(layout, first, shared, local, delta);
        bool delta_right = true;
        for (size_t b = 0; b < layout.num_blocks(); ++b)
            for (size_t i = layout.block(b).offset; i < layout.block(b).offset + layout.block(b).size; ++i)
                delta_right = delta_right && delta[i] == (first[b] ? shared[i] - local[i] : 0.0f);
        DLIB_TEST(delta_right);
        std::vector<float> kept = local, taken = local, half = local;
        mix_parameters(layout, first, 1.0, shared, kept);
        mix_parameters(layout, first, 0.0, shared, taken);
        mix_parameters(layout, first, 0.5, shared, half);
        bool mixed = kept == local;
        for (size_t b = 0; b < layout.num_blocks(); ++b)
            for (size_t i = layout.block(b).offset; i < layout.block(b).offset + layout.block(b).size; ++i)
                mixed = mixed && taken[i] == (first[b] ? shared[i] : local[i]) &&
                    std::abs(half[i] - (first[b] ? 0.5f * (shared[i] + local[i]) : local[i])) < 1e-6f;
        DLIB_TEST(mixed);

        // The curvature of a fragment alone: its blocks as the whole summary gives them, the others read as ones.
        std::vector<float> squares(layout.size());
        for (float& x : squares)
            x = static_cast<float>(std::abs(rnd.get_random_gaussian()));
        curvature_summary all, part_of;
        all.build(layout, squares);
        part_of.build(layout, squares, first);
        std::ostringstream cout_;
        serialize(part_of, cout_);
        curvature_summary part_read;
        std::istringstream cin_(cout_.str());
        deserialize(part_read, cin_);
        bool curvature_right = part_of.matches(layout) && part_read.matches(layout) &&
            cout_.str().size() < [&] { std::ostringstream o; serialize(all, o); return o.str().size(); }();
        for (size_t b = 0; b < layout.num_blocks(); ++b)
        {
            std::vector<float> x(layout.block(b).size), y(layout.block(b).size), z(layout.block(b).size);
            all.expand_normalized(b, x.data());
            part_of.expand_normalized(b, y.data());
            part_read.expand_normalized(b, z.data());
            for (size_t i = 0; i < x.size(); ++i)
                curvature_right = curvature_right && y[i] == (first[b] ? x[i] : 1.0f) && z[i] == y[i];
        }
        DLIB_TEST(curvature_right);

        /*
            A consolidation of one fragment after a round of another fragment left a momentum on the blocks of that
            one: the updates carry values on every block, dense or compressed whole, and the proposal on the blocks
            of the fragment is the one of the consolidation of the same updates cut to the fragment, zero on every
            other block, the momentum of the other blocks untouched through commit() and reject(); with the trimmed
            mean over compressed updates and with the plain one over dense updates. A late update, of the round
            before, counts for nothing in the consolidation of a fragment.
        */
        const std::vector<bool> second = strided.blocks(2);
        for (int trimmed = 0; trimmed < 2; ++trimmed)
        {
            consolidation_options options;
            options.outer_momentum = 0.9;
            options.trim_fraction = trimmed ? 0.25 : 0.0;
            options.spectral_clip = 1.5;
            delta_consolidator part(layout, options), cut(layout, options);
            const auto draw = [&] {
                std::vector<float> u(layout.size());
                for (float& x : u)
                    x = static_cast<float>(rnd.get_random_gaussian()) + 0.5f;
                return u;
            };
            const auto give = [&](delta_consolidator& c, const std::vector<float>& u, double weight, long base) {
                if (trimmed)
                {
                    delta_codec_options codec;
                    codec.bits = 32;
                    delta_encoder encoder(codec);
                    compressed_delta packed;
                    encoder.encode(layout, u, packed);
                    c.add(packed, weight, curvature_summary(), base);
                }
                else
                {
                    c.add(u, weight, curvature_summary(), base);
                }
            };
            // A round of the other fragment: a momentum on its blocks alone.
            for (int replica = 0; replica < 4; ++replica)
                give(part, draw(), 1.0 + replica, -1);
            DLIB_TEST(part.consolidate(second));
            part.commit();
            cut.reject();
            const std::vector<float> before = part.momentum();
            bool other_held = false;
            for (size_t b = 0; b < layout.num_blocks(); ++b)
                for (size_t i = layout.block(b).offset; i < layout.block(b).offset + layout.block(b).size; ++i)
                    other_held = other_held || (second[b] && before[i] != 0.0f);
            DLIB_TEST(other_held && part.round() == 1 && cut.round() == 1);
            // The round of the fragment, a late update of the round before among them.
            for (int replica = 0; replica < 4; ++replica)
            {
                const std::vector<float> u = draw();
                std::vector<float> on_first;
                outer_delta(layout, first, u, std::vector<float>(layout.size(), 0.0f), on_first);
                give(part, u, 1.0 + replica, -1);
                give(cut, on_first, 1.0 + replica, -1);
            }
            give(part, draw(), 2.0, 0);
            DLIB_TEST(part.consolidate(first) && cut.consolidate());
            bool same = true;
            for (size_t b = 0; b < layout.num_blocks(); ++b)
                for (size_t i = layout.block(b).offset; i < layout.block(b).offset + layout.block(b).size; ++i)
                    same = same && part.proposal()[i] == (first[b] ? cut.proposal()[i] : 0.0f);
            DLIB_TEST_MSG(same, "trimmed " << trimmed);
            part.commit();
            bool momentum_kept = true, momentum_moved = false;
            for (size_t b = 0; b < layout.num_blocks(); ++b)
                for (size_t i = layout.block(b).offset; i < layout.block(b).offset + layout.block(b).size; ++i)
                {
                    momentum_kept = momentum_kept && (first[b] || part.momentum()[i] == before[i]);
                    momentum_moved = momentum_moved || (first[b] && part.momentum()[i] != 0.0f);
                }
            DLIB_TEST(momentum_kept && momentum_moved && part.round() == 2);
            // A rejected round of a fragment decays its momentum alone.
            const std::vector<float> held = part.momentum();
            part.reject(second);
            bool decayed = true;
            for (size_t b = 0; b < layout.num_blocks(); ++b)
                for (size_t i = layout.block(b).offset; i < layout.block(b).offset + layout.block(b).size; ++i)
                    decayed = decayed && part.momentum()[i] == (second[b] ? held[i] * 0.9f : held[i]);
            DLIB_TEST(decayed && part.round() == 3);
        }
    }

// ----------------------------------------------------------------------------------------

    class parameter_average_tester : public tester
    {
    public:
        parameter_average_tester (
        ) :
            tester ("test_parameter_average",
                    "Runs tests on visit_learnable_parameters(), parameter_average, the parameter "
                    "vectors of a network and their consolidation across replicas.")
        {}

        void perform_test (
        )
        {
            test_visit_learnable_parameters();
            test_parameter_average();
            test_parameter_vectors();
            test_weighted_median();
            test_delta_codec();
            test_consolidator();
            test_trimmed_mean();
            test_fragments();
            test_privacy_accountant();
            test_untrusted_inputs();
        }
    } a;
}
