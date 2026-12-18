// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#include <dlib/dnn.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "tester.h"

/*
    Tests of the kernels of tensor_tools.h that the transformer layers of this library added
    to Dlib.

    The row functions of the losses, log_softmax_rows() and add_softmax_rows_gradient(), and
    the cross entropy of the loss of the tokens are checked in every build against references
    computed here in double precision, through tt::, cpu:: and, when the processor runs it,
    avx2::.

    In a build with CUDA, each kernel is given the same operands on the host (cpu::) and on
    the device (cuda::), and the device version is run a second time. Both results must agree
    with the host one within the rounding of their sums, and the two device results must be
    identical, bit for bit, for the kernels whose every value is written by one thread: a race
    between the threads of a kernel shows up as a difference from one run to the next. The
    kernels that add with atomic operations, whose order the device chooses, must agree
    within the rounding of those additions instead. Sizes are chosen off the multiples of the
    sizes of the blocks of threads, so that the last block of each kernel is a partial one.
*/

namespace
{
    using namespace test;
    using namespace dlib;
    using namespace std;

    logger dlog("test.dnn_kernels");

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

    /*
        The largest difference between two tensors, relative to the largest magnitude of the
        first and to 1, whichever is larger: values that are not numbers must sit at the same
        places, and give infinity otherwise.
    */
    double difference (
        const tensor& expected,
        const tensor& actual
    )
    {
        const double inf = std::numeric_limits<double>::infinity();
        if (expected.size() != actual.size())
            return inf;
        const float* a = expected.host();
        const float* b = actual.host();
        double scale = 1, err = 0;
        for (size_t i = 0; i < expected.size(); ++i)
        {
            if (std::isnan(a[i]) || std::isnan(b[i]))
            {
                if (std::isnan(a[i]) != std::isnan(b[i]))
                    return inf;
                continue;
            }
            scale = std::max(scale, static_cast<double>(std::abs(a[i])));
            err = std::max(err, static_cast<double>(std::abs(a[i] - b[i])));
        }
        return err / scale;
    }

#ifdef DLIB_USE_CUDA

    // Whether two tensors hold the same bits.
    bool identical (
        const tensor& a,
        const tensor& b
    )
    {
        return a.size() == b.size() && std::memcmp(a.host(), b.host(), a.size() * sizeof(float)) == 0;
    }

    // A 32-bit signed integer in the bits of a float, as the indices of the experts travel.
    float as_index (
        int32_t v
    )
    {
        float f;
        std::memcpy(&f, &v, sizeof(f));
        return f;
    }

#endif // DLIB_USE_CUDA

// ----------------------------------------------------------------------------------------

    /*
        The rows of the losses, on logits of every width up to a vocabulary, against their
        definitions in double precision.
    */
    void test_softmax_rows (
        dlib::rand& rnd
    )
    {
        for (long width : {1L, 3L, 8L, 9L, 31L, 257L, 1000L, 33001L})
        {
            print_spinner();
            const long samples = 3, positions = 7;
            resizable_tensor logits(samples, 1, positions, width);
            fill(logits, rnd, -12, 12);
            // A row of large logits and a row of very negative ones: only differences count.
            for (long c = 0; c < width; ++c)
            {
                logits.host()[1 * width + c] += 60.0f;
                logits.host()[(positions + 2) * width + c] -= 70.0f;
            }
            const long count = samples * positions;
            std::vector<long> rows;
            std::vector<unsigned long> targets;
            std::vector<bool> listed(static_cast<size_t>(count), false);
            for (long r = count - 1; r >= 0; r -= 1 + static_cast<long>(rnd.get_random_32bit_number() % 2))
                listed[static_cast<size_t>(r)] = true;
            // The row of large logits and the row of very negative ones always among them.
            listed[1] = listed[static_cast<size_t>(positions + 2)] = true;
            for (long r = count - 1; r >= 0; --r)
            {
                if (!listed[static_cast<size_t>(r)])
                    continue;
                rows.push_back(r);
                targets.push_back(rnd.get_random_32bit_number() % width);
            }
            std::vector<double> lse_ref(rows.size()), log_prob_ref(rows.size());
            for (size_t i = 0; i < rows.size(); ++i)
            {
                const float* x = logits.host() + rows[i] * width;
                double m = x[0];
                for (long c = 1; c < width; ++c)
                    m = std::max(m, static_cast<double>(x[c]));
                double sum = 0;
                for (long c = 0; c < width; ++c)
                    sum += std::exp(x[c] - m);
                lse_ref[i] = m + std::log(sum);
                log_prob_ref[i] = x[targets[i]] - lse_ref[i];
            }

            const auto agree = [&](const std::vector<float>& lse, const std::vector<float>& log_probs) {
                if (lse.size() != rows.size() || log_probs.size() != rows.size())
                    return false;
                for (size_t i = 0; i < rows.size(); ++i)
                    if (std::abs(lse[i] - lse_ref[i]) > 2e-5 * (1 + std::abs(lse_ref[i])) ||
                        std::abs(log_probs[i] - log_prob_ref[i]) > 2e-5 * (1 + std::abs(lse_ref[i])))
                        return false;
                return true;
            };
            std::vector<float> lse, log_probs;
            tt::log_softmax_rows(lse, log_probs, logits, rows, targets);
            DLIB_TEST_MSG(agree(lse, log_probs), "tt::log_softmax_rows, width " << width);
            cpu::log_softmax_rows(lse, log_probs, logits, rows, targets);
            DLIB_TEST_MSG(agree(lse, log_probs), "cpu::log_softmax_rows, width " << width);
            if (avx2::log_softmax_rows(lse, log_probs, logits, rows, targets))
                DLIB_TEST_MSG(agree(lse, log_probs), "avx2::log_softmax_rows, width " << width);

            // The gradient, rows each listed once, some with a coefficient of zero.
            std::vector<float> coefficients(rows.size());
            for (size_t i = 0; i < rows.size(); ++i)
                coefficients[i] = (i % 4 == 3) ? 0.0f : static_cast<float>(rnd.get_random_gaussian());
            std::vector<float> lse_rows(rows.size());
            for (size_t i = 0; i < rows.size(); ++i)
                lse_rows[i] = static_cast<float>(lse_ref[i]);
            resizable_tensor start(samples, 1, positions, width);
            fill(start, rnd);
            resizable_tensor expected = start;
            for (size_t i = 0; i < rows.size(); ++i)
            {
                float* g = expected.host() + rows[i] * width;
                const float* x = logits.host() + rows[i] * width;
                if (coefficients[i] == 0)
                    continue;
                for (long c = 0; c < width; ++c)
                    g[c] = static_cast<float>(g[c] + coefficients[i] *
                        (std::exp(x[c] - static_cast<double>(lse_rows[i])) - (c == static_cast<long>(targets[i]))));
            }
            const auto check_gradient = [&](const tensor& grad, const char* who) {
                DLIB_TEST_MSG(difference(expected, grad) < 1e-5, who << ", width " << width << ": "
                    << difference(expected, grad));
                // The rows not listed and those of a coefficient of zero keep their bits.
                std::vector<bool> touched(static_cast<size_t>(count), false);
                for (size_t i = 0; i < rows.size(); ++i)
                    touched[static_cast<size_t>(rows[i])] = coefficients[i] != 0;
                bool kept = true;
                for (long r = 0; r < count; ++r)
                    if (!touched[static_cast<size_t>(r)])
                        kept = kept && std::memcmp(grad.host() + r * width, start.host() + r * width,
                            width * sizeof(float)) == 0;
                DLIB_TEST_MSG(kept, who << ": a row outside the list changed, width " << width);
            };
            resizable_tensor grad = start;
            tt::add_softmax_rows_gradient(grad, logits, rows, targets, lse_rows, coefficients);
            check_gradient(grad, "tt::add_softmax_rows_gradient");
            grad = start;
            cpu::add_softmax_rows_gradient(grad, logits, rows, targets, lse_rows, coefficients);
            check_gradient(grad, "cpu::add_softmax_rows_gradient");
            grad = start;
            if (avx2::add_softmax_rows_gradient(grad, logits, rows, targets, lse_rows, coefficients))
                check_gradient(grad, "avx2::add_softmax_rows_gradient");

#ifdef DLIB_USE_CUDA
            std::vector<float> lse2, log_probs2;
            cuda::log_softmax_rows(lse, log_probs, logits, rows, targets);
            DLIB_TEST_MSG(agree(lse, log_probs), "cuda::log_softmax_rows, width " << width);
            cuda::log_softmax_rows(lse2, log_probs2, logits, rows, targets);
            DLIB_TEST(lse == lse2 && log_probs == log_probs2);
            grad = start;
            cuda::add_softmax_rows_gradient(grad, logits, rows, targets, lse_rows, coefficients);
            check_gradient(grad, "cuda::add_softmax_rows_gradient");
            resizable_tensor again = start;
            cuda::add_softmax_rows_gradient(again, logits, rows, targets, lse_rows, coefficients);
            DLIB_TEST(identical(grad, again));
#endif
        }

        // A row that holds a value that is not a number has none for its log-sum-exp.
        resizable_tensor logits(1, 1, 2, 19);
        fill(logits, rnd);
        logits.host()[19 + 5] = std::numeric_limits<float>::quiet_NaN();
        const std::vector<long> rows = {0, 1};
        const std::vector<unsigned long> targets = {3, 4};
        std::vector<float> lse, log_probs;
        tt::log_softmax_rows(lse, log_probs, logits, rows, targets);
        DLIB_TEST(std::isfinite(lse[0]) && std::isnan(lse[1]) && std::isnan(log_probs[1]));
        if (avx2::log_softmax_rows(lse, log_probs, logits, rows, targets))
            DLIB_TEST(std::isfinite(lse[0]) && std::isnan(lse[1]) && std::isnan(log_probs[1]));
        // No row: nothing read, nothing written.
        tt::log_softmax_rows(lse, log_probs, logits, std::vector<long>(), std::vector<unsigned long>());
        DLIB_TEST(lse.empty() && log_probs.empty());
    }

// ----------------------------------------------------------------------------------------

    /*
        The cross entropy of the loss of the tokens, with label smoothing and z-loss, against
        its definition in double precision: through the host classes of the loss, which take
        the kernels for AVX2 on a processor that runs them, and through
        avx2::cross_entropy_rows() itself. A padded position and a position whose target is
        ignored count for nothing, and their rows of the gradient stay at zero.
    */
    void test_cross_entropy_rows (
        dlib::rand& rnd
    )
    {
        for (long width : {2L, 9L, 257L, 24576L})
        {
            for (double smoothing : {0.0, 0.1})
            {
                for (double z_weight : {0.0, 1e-3})
                {
                    print_spinner();
                    const long samples = 2, positions = 7, pad = 1;
                    const unsigned long ignored = static_cast<unsigned long>(width - 1);
                    resizable_tensor logits(samples, 1, positions, width), input(samples, 1, positions, 1);
                    fill(logits, rnd, -8, 8);
                    std::vector<matrix<unsigned long, 0, 1>> truth(samples);
                    std::vector<long> rows;
                    std::vector<unsigned long> targets;
                    for (long i = 0; i < samples; ++i)
                    {
                        truth[i].set_size(positions);
                        for (long t = 0; t < positions; ++t)
                        {
                            // Position 2 is padded and position 4 ignored; the others score a target.
                            input.host()[i * positions + t] = t == 2 ? static_cast<float>(pad) : 5.0f;
                            truth[i](t) = t == 4 ? ignored : rnd.get_random_32bit_number() % ignored;
                            if (t != 2 && t != 4)
                            {
                                rows.push_back(i * positions + t);
                                targets.push_back(truth[i](t));
                            }
                        }
                    }
                    // The definition, in double precision.
                    const double p_target = smoothing > 0 ? 1 - smoothing : 1;
                    const double p_other = smoothing > 0 ? smoothing / (width - 1) : 0;
                    resizable_tensor expected(samples, 1, positions, width);
                    expected = 0;
                    double expected_loss = 0;
                    for (size_t k = 0; k < rows.size(); ++k)
                    {
                        const float* x = logits.host() + rows[k] * width;
                        float* g = expected.host() + rows[k] * width;
                        double m = x[0];
                        for (long c = 1; c < width; ++c)
                            m = std::max(m, static_cast<double>(x[c]));
                        double sum = 0;
                        for (long c = 0; c < width; ++c)
                            sum += std::exp(x[c] - m);
                        const double lse = m + std::log(sum);
                        for (long c = 0; c < width; ++c)
                        {
                            const double p = c == static_cast<long>(targets[k]) ? p_target : p_other;
                            const double prob = std::exp(x[c] - lse);
                            if (p > 0)
                                expected_loss -= p * std::log(std::max(prob, 1e-10));
                            g[c] = static_cast<float>(((1 + 2 * z_weight * lse) * prob - p) / rows.size());
                        }
                        expected_loss += z_weight * lse * lse;
                    }
                    expected_loss /= rows.size();

                    const auto check = [&](const tensor& grad, double loss, const char* who) {
                        DLIB_TEST_MSG(std::abs(loss - expected_loss) < 1e-5 * (1 + std::abs(expected_loss)),
                            who << ", width " << width << ", smoothing " << smoothing << ", z-loss " << z_weight
                            << ": loss " << loss << " for " << expected_loss);
                        // The gradient is a fraction of a probability: its error counts against 1/positions.
                        DLIB_TEST_MSG(difference(expected, grad) < 1e-6, who << ", width " << width << ", smoothing "
                            << smoothing << ", z-loss " << z_weight << ": " << difference(expected, grad));
                    };
                    resizable_tensor grad(samples, 1, positions, width);
                    grad = 0;
                    double loss = 0;
                    cpu::compute_loss_cross_entropy_per_token single;
                    single(truth.begin(), input, logits, grad, loss, static_cast<long>(ignored), smoothing, pad,
                        z_weight);
                    check(grad, loss, "compute_loss_cross_entropy_per_token");
                    grad = 0;
                    cpu::compute_loss_cross_entropy_per_token_multi multi;
                    multi(truth.begin(), input, logits, grad, loss, std::vector<long>(1, static_cast<long>(ignored)),
                        smoothing, pad, z_weight);
                    check(grad, loss, "compute_loss_cross_entropy_per_token_multi");
                    grad = 0;
                    if (avx2::cross_entropy_rows(logits, grad, rows, targets, smoothing, z_weight, loss))
                        check(grad, loss, "avx2::cross_entropy_rows");
                }
            }
        }
        /* One class: the smoothing has no other class to go to and the target keeps the whole
           mass, so that the loss is the z-loss alone, z lse^2 / rows, and the gradient of a row
           its derivative, 2 z lse / rows, lse the logit of the row. */
        {
            print_spinner();
            const long positions = 6, pad = 1;
            const double smoothing = 0.1, z_weight = 1e-3;
            resizable_tensor logits(1, 1, positions, 1), input(1, 1, positions, 1), grad(1, 1, positions, 1),
                expected(1, 1, positions, 1);
            fill(logits, rnd, -3, 3);
            std::vector<matrix<unsigned long, 0, 1>> truth(1, matrix<unsigned long, 0, 1>(positions));
            std::vector<long> rows;
            std::vector<unsigned long> targets(positions, 0);
            double expected_loss = 0;
            for (long t = 0; t < positions; ++t)
            {
                input.host()[t] = 5.0f;
                truth[0](t) = 0;
                rows.push_back(t);
                const double lse = logits.host()[t];
                expected.host()[t] = static_cast<float>(2 * z_weight * lse / positions);
                expected_loss += z_weight * lse * lse / positions;
            }
            const auto check = [&](double loss, const char* who) {
                DLIB_TEST_MSG(std::abs(loss - expected_loss) < 1e-6 && difference(expected, grad) < 1e-6,
                    who << ", one class: loss " << loss << " for " << expected_loss << ", gradient off by "
                    << difference(expected, grad));
            };
            double loss = 0;
            grad = 0;
            cpu::compute_loss_cross_entropy_per_token single;
            single(truth.begin(), input, logits, grad, loss, -1L, smoothing, pad, z_weight);
            check(loss, "compute_loss_cross_entropy_per_token");
            grad = 0;
            cpu::compute_loss_cross_entropy_per_token_multi multi;
            multi(truth.begin(), input, logits, grad, loss, std::vector<long>(), smoothing, pad, z_weight);
            check(loss, "compute_loss_cross_entropy_per_token_multi");
            grad = 0;
            if (avx2::cross_entropy_rows(logits, grad, rows, targets, smoothing, z_weight, loss))
                check(loss, "avx2::cross_entropy_rows");
            // The stablemax loss, without a z-loss: the target holds all of s(x), a loss and a gradient of 0.
            expected = 0;
            expected_loss = 0;
            grad = 0;
            cpu::compute_loss_stablemax_cross_entropy_per_token stablemax;
            stablemax(truth.begin(), input, logits, grad, loss, std::vector<long>(), smoothing, pad);
            check(loss, "compute_loss_stablemax_cross_entropy_per_token");
        }
        // No position scored: no loss, and the gradient stays at zero.
        resizable_tensor logits(1, 1, 3, 11), grad(1, 1, 3, 11);
        fill(logits, rnd);
        grad = 0;
        double loss = 1;
        if (avx2::cross_entropy_rows(logits, grad, std::vector<long>(), std::vector<unsigned long>(), 0.1, 1e-3,
                loss))
            DLIB_TEST(loss == 0 && max(abs(mat(grad))) == 0);
    }

// ----------------------------------------------------------------------------------------

#ifdef DLIB_USE_CUDA

    /*
        Runs host and device on the same operands, the outputs starting from the same values,
        then the device again: the host and the first device results must agree within
        tolerance, and the two device results must be identical when exact is true, or agree
        within the smaller of tolerance and 1e-3 otherwise, an order of atomic additions moving
        a sum by its rounding only. The outputs end with the values of the host, so that the
        steps of a sequence follow one another.
    */
    template <typename HOST, typename DEVICE>
    void compare (
        const std::string& name,
        const std::vector<resizable_tensor*>& outputs,
        HOST host,
        DEVICE device,
        double tolerance,
        bool exact = true
    )
    {
        print_spinner();
        std::vector<resizable_tensor> start(outputs.size()), on_host(outputs.size()), first(outputs.size());
        for (size_t i = 0; i < outputs.size(); ++i)
            start[i] = *outputs[i];
        host();
        for (size_t i = 0; i < outputs.size(); ++i)
        {
            on_host[i] = *outputs[i];
            *outputs[i] = start[i];
        }
        device();
        for (size_t i = 0; i < outputs.size(); ++i)
        {
            first[i] = *outputs[i];
            *outputs[i] = start[i];
        }
        device();
        for (size_t i = 0; i < outputs.size(); ++i)
        {
            const double err = difference(on_host[i], first[i]);
            DLIB_TEST_MSG(err <= tolerance, name << ": output " << i << " differs from the host by " << err
                << " (tolerance " << tolerance << ")");
            if (exact)
                DLIB_TEST_MSG(identical(first[i], *outputs[i]), name << ": output " << i
                    << " changed from one run of the device to the next");
            else
                DLIB_TEST_MSG(difference(first[i], *outputs[i]) <= std::min(tolerance, 1e-3), name << ": output "
                    << i << " changed from one run of the device to the next by more than "
                    << std::min(tolerance, 1e-3));
            *outputs[i] = on_host[i];
        }
    }

// ----------------------------------------------------------------------------------------

    /*
        The kernels of adaptive_computation_time_ (act_), on a state of B samples, C channels,
        T positions and D features, the positions halting at different steps.
    */
    void compare_act_kernels (
        dlib::rand& rnd
    )
    {
        const long B = 3, C = 5, T = 67, D = 37, positions = B * T, max_steps = 4;
        resizable_tensor state(B, C, T, D), params(D + 1), mask(positions), steps(positions);
        fill(state, rnd);
        fill(params, rnd, -0.5f, 0.5f);
        for (long p = 0; p < positions; ++p)
        {
            mask.host()[p] = (p % 5 == 2) ? 0.0f : 1.0f;
            steps.host()[p] = static_cast<float>(1 + rnd.get_random_32bit_number() % max_steps);
        }

        resizable_tensor logits(positions), probs(positions);
        fill(logits, rnd);
        fill(probs, rnd);
        compare("compute_halt_logits", {&logits, &probs},
            [&] { cpu::compute_halt_logits(logits, probs, state, params, mask, B, T, C, D); },
            [&] { cuda::compute_halt_logits(logits, probs, state, params, mask, B, T, C, D); }, 1e-5);

        // Halting probabilities and an accumulation away from the threshold, so that no comparison rounds.
        resizable_tensor halt(positions), cumulative(positions), remainders(positions), weights(positions),
            counts(positions);
        for (long p = 0; p < positions; ++p)
        {
            halt.host()[p] = 0.05f + 0.4f * rnd.get_random_float();
            cumulative.host()[p] = 0.6f * rnd.get_random_float();
            remainders.host()[p] = 1 - cumulative.host()[p];
            weights.host()[p] = 0;
            counts.host()[p] = 0;
        }
        for (long step = 0; step < max_steps; ++step)
            compare("act_update_halting, step " + std::to_string(step),
                {&cumulative, &remainders, &counts, &weights},
                [&] { cpu::act_update_halting(cumulative, remainders, counts, weights, halt, mask, step, max_steps,
                    0.99f); },
                [&] { cuda::act_update_halting(cumulative, remainders, counts, weights, halt, mask, step, max_steps,
                    0.99f); }, 1e-6);

        resizable_tensor active(positions), running(1);
        fill(active, rnd);
        running = 7;
        compare("act_mark_active", {&active, &running},
            [&] { cpu::act_mark_active(active, running, cumulative, 0.5f); },
            [&] { cuda::act_mark_active(active, running, cumulative, 0.5f); }, 0);

        resizable_tensor final_state(B, C, T, D), gradient(B, C, T, D), grad_state(B, C, T, D), output(B, C, T, D);
        fill(final_state, rnd);
        fill(gradient, rnd);
        fill(grad_state, rnd);
        fill(output, rnd);
        for (long step = 0; step < max_steps; ++step)
        {
            compare("act_gather_final_state, step " + std::to_string(step), {&final_state},
                [&] { cpu::act_gather_final_state(final_state, state, steps, step, B, T, C, D); },
                [&] { cuda::act_gather_final_state(final_state, state, steps, step, B, T, C, D); }, 0);
            compare("act_accumulate_output_grad, step " + std::to_string(step), {&grad_state},
                [&] { cpu::act_accumulate_output_grad(grad_state, gradient, halt, mask, steps, step, B, T, C, D); },
                [&] { cuda::act_accumulate_output_grad(grad_state, gradient, halt, mask, steps, step, B, T, C, D); },
                1e-6);
        }
        compare("accumulate_weighted_state", {&output},
            [&] { cpu::accumulate_weighted_state(output, state, halt, mask, B, T, C, D); },
            [&] { cuda::accumulate_weighted_state(output, state, halt, mask, B, T, C, D); }, 1e-6);
        compare("apply_act_depth_scaling", {&grad_state},
            [&] { cpu::apply_act_depth_scaling(grad_state, steps, B, T, C, D, max_steps); },
            [&] { cuda::apply_act_depth_scaling(grad_state, steps, B, T, C, D, max_steps); }, 1e-6);

        // The gradient of the halting parameters sums over every position, with atomic additions on the device.
        resizable_tensor grad_params(D + 1);
        fill(grad_params, rnd);
        for (long step = 0; step + 1 < max_steps; ++step)
            for (bool check_mode : {false, true})
                compare("compute_halt_gradient, step " + std::to_string(step), {&grad_params, &grad_state},
                    [&] { cpu::compute_halt_gradient(grad_params, grad_state, gradient, state, halt, params, mask,
                        steps, final_state, step, B, T, C, D, 0.01f, check_mode); },
                    [&] { cuda::compute_halt_gradient(grad_params, grad_state, gradient, state, halt, params, mask,
                        steps, final_state, step, B, T, C, D, 0.01f, check_mode); }, 1e-4, false);
    }

// ----------------------------------------------------------------------------------------

    // The reshapes and scalings of the heads of the attention layers.
    void compare_head_kernels (
        dlib::rand& rnd
    )
    {
        const long B = 2, H = 6, N = 37, E = 19;
        resizable_tensor flat(B, 1, N, H * E), heads(B, H, N, E);
        fill(flat, rnd);
        fill(heads, rnd);
        for (bool add : {false, true})
        {
            compare(std::string("split_heads") + (add ? ", added" : ""), {&heads},
                [&] { cpu::split_heads(add, heads, flat); }, [&] { cuda::split_heads(add, heads, flat); }, 1e-6);
            compare(std::string("merge_heads") + (add ? ", added" : ""), {&flat},
                [&] { cpu::merge_heads(add, flat, heads); }, [&] { cuda::merge_heads(add, flat, heads); }, 1e-6);
        }

        const long repeat = 3;
        resizable_tensor few(B, 2, N, E), many(B, 2 * repeat, N, E);
        fill(few, rnd);
        fill(many, rnd);
        compare("repeat_channels", {&many},
            [&] { cpu::repeat_channels(many, few, repeat); }, [&] { cuda::repeat_channels(many, few, repeat); }, 0);
        compare("accumulate_repeated_channels", {&few},
            [&] { cpu::accumulate_repeated_channels(few, many, repeat); },
            [&] { cuda::accumulate_repeated_channels(few, many, repeat); }, 1e-6);

        resizable_tensor head_scale(H), row_scale(B * N), scaled(B, H, N, E), gradient(B, H, N, E),
            src_grad(B, H, N, E), head_grad(H);
        fill(scaled, rnd);
        fill(src_grad, rnd);
        fill(head_grad, rnd);
        fill(head_scale, rnd, 0.5f, 1.5f);
        fill(row_scale, rnd, 0.5f, 2.0f);
        fill(gradient, rnd);
        compare("scale_head_rows", {&scaled},
            [&] { cpu::scale_head_rows(scaled, heads, head_scale, row_scale); },
            [&] { cuda::scale_head_rows(scaled, heads, head_scale, row_scale); }, 1e-6);
        compare("scale_head_rows_gradient", {&src_grad, &head_grad},
            [&] { cpu::scale_head_rows_gradient(src_grad, head_grad, gradient, heads, head_scale, row_scale); },
            [&] { cuda::scale_head_rows_gradient(src_grad, head_grad, gradient, heads, head_scale, row_scale); },
            1e-5);

        // Differential heads: groups of three heads, the last of each reading the noise.
        const long group = 3, G = 2;
        resizable_tensor grouped(B, G * group, N, E), lambda(B, 1, N, G), dest(B, G * (group - 1), N, E),
            dest_gradient(B, G * (group - 1), N, E), heads_grad(B, G * group, N, E), lambda_grad(B, 1, N, G);
        fill(grouped, rnd);
        fill(lambda, rnd, 0, 1);
        fill(dest_gradient, rnd);
        fill(dest, rnd);
        fill(heads_grad, rnd);
        fill(lambda_grad, rnd);
        compare("differential_heads", {&dest},
            [&] { cpu::differential_heads(dest, grouped, lambda, group); },
            [&] { cuda::differential_heads(dest, grouped, lambda, group); }, 1e-6);
        compare("differential_heads_gradient", {&heads_grad, &lambda_grad},
            [&] { cpu::differential_heads_gradient(heads_grad, lambda_grad, dest_gradient, grouped, lambda, group); },
            [&] { cuda::differential_heads_gradient(heads_grad, lambda_grad, dest_gradient, grouped, lambda, group); },
            1e-5);
    }

// ----------------------------------------------------------------------------------------

    // The choice of the experts of a mixture and the movement of the rows of their tokens.
    void compare_expert_kernels (
        dlib::rand& rnd
    )
    {
        const long n = 53, E = 37, top_k = 5, width = 41;
        resizable_tensor scores(n, E), bias(E), picks(n * top_k), weights(n * top_k);
        fill(scores, rnd, 0, 1);
        fill(bias, rnd, -0.1f, 0.1f);
        fill(picks, rnd);
        fill(weights, rnd);
        for (bool normalize : {false, true})
            compare(std::string("expert_select") + (normalize ? ", normalized" : ""), {&picks, &weights},
                [&] { cpu::expert_select(picks, weights, scores, bias, top_k, normalize, 2.5f); },
                [&] { cuda::expert_select(picks, weights, scores, bias, top_k, normalize, 2.5f); }, 1e-6);
        // The experts chosen travel as the bits of integers, which a difference of floats does not see.
        resizable_tensor device_picks(n * top_k), device_weights(n * top_k);
        cpu::expert_select(picks, weights, scores, bias, top_k, true, 2.5f);
        cuda::expert_select(device_picks, device_weights, scores, bias, top_k, true, 2.5f);
        DLIB_TEST_MSG(identical(picks, device_picks), "expert_select: the device chose other experts");

        resizable_tensor weights_grad(n * top_k), balance(E), scores_grad(n, E);
        fill(weights_grad, rnd);
        fill(balance, rnd, -0.01f, 0.01f);
        fill(scores_grad, rnd);
        compare("expert_select_gradient", {&scores_grad},
            [&] { cpu::expert_select_gradient(scores_grad, weights_grad, scores, picks, balance, true, 2.5f); },
            [&] { cuda::expert_select_gradient(scores_grad, weights_grad, scores, picks, balance, true, 2.5f); },
            1e-5);
        // Without balance, on the choice expert_select() makes without normalization and scale.
        const resizable_tensor no_balance;
        cpu::expert_select(picks, weights, scores, bias, top_k, false, 1);
        compare("expert_select_gradient, without balance", {&scores_grad},
            [&] { cpu::expert_select_gradient(scores_grad, weights_grad, scores, picks, no_balance, false, 1); },
            [&] { cuda::expert_select_gradient(scores_grad, weights_grad, scores, picks, no_balance, false, 1); },
            1e-5);

        // Each row of the n tokens read by the top_k experts it chose, in the order of the experts.
        std::vector<std::pair<int32_t, int32_t>> order;
        for (long t = 0; t < n; ++t)
            for (long j = 0; j < top_k; ++j)
            {
                int32_t e;
                std::memcpy(&e, picks.host() + t * top_k + j, sizeof(e));
                order.push_back(std::make_pair(e, static_cast<int32_t>(t)));
            }
        std::sort(order.begin(), order.end());
        resizable_tensor index(static_cast<long>(order.size()));
        for (size_t j = 0; j < order.size(); ++j)
            index.host()[j] = as_index(order[j].second);
        resizable_tensor tokens(n, width), gathered(static_cast<long>(order.size()), width), returned(n, width);
        fill(tokens, rnd);
        fill(gathered, rnd);
        fill(returned, rnd);
        compare("gather_rows", {&gathered},
            [&] { cpu::gather_rows(gathered, tokens, index); }, [&] { cuda::gather_rows(gathered, tokens, index); }, 0);
        // The rows of a token read by several experts add up in an order the device chooses.
        compare("scatter_add_rows", {&returned},
            [&] { cpu::scatter_add_rows(returned, gathered, index); },
            [&] { cuda::scatter_add_rows(returned, gathered, index); }, 1e-5, false);

        // The outputs of the experts of each token, weighted by its router.
        resizable_tensor outputs(n * top_k, width), mixed(n, width), mixed_gradient(n, width), outputs_grad(n * top_k,
            width), mix_weights_grad(n * top_k);
        fill(outputs, rnd);
        fill(mixed_gradient, rnd);
        fill(mixed, rnd);
        fill(outputs_grad, rnd);
        fill(mix_weights_grad, rnd);
        compare("mix_rows", {&mixed},
            [&] { cpu::mix_rows(mixed, outputs, weights, top_k); },
            [&] { cuda::mix_rows(mixed, outputs, weights, top_k); }, 1e-6);
        compare("mix_rows_gradient", {&outputs_grad, &mix_weights_grad},
            [&] { cpu::mix_rows_gradient(outputs_grad, mix_weights_grad, mixed_gradient, outputs, weights, top_k); },
            [&] { cuda::mix_rows_gradient(outputs_grad, mix_weights_grad, mixed_gradient, outputs, weights, top_k); },
            1e-5);
    }

// ----------------------------------------------------------------------------------------

    // The activations, products and shifts of the hybrid layers, and the embeddings.
    void compare_hybrid_kernels (
        dlib::rand& rnd
    )
    {
        const long B = 2, T = 43, size = 4099;
        resizable_tensor gate(size), up(size), x(size), dest(size), gradient(size), grad(size);
        fill(gate, rnd, -4, 4);
        fill(up, rnd);
        fill(dest, rnd);
        compare("silu_multiply", {&gate},
            [&] { cpu::silu_multiply(gate, up); }, [&] { cuda::silu_multiply(gate, up); }, 1e-6);
        fill(x, rnd, -2, 2);
        compare("squared_relu", {&x}, [&] { cpu::squared_relu(x); }, [&] { cuda::squared_relu(x); }, 1e-6);
        fill(gradient, rnd);
        fill(grad, rnd);
        compare("squared_relu_gradient", {&grad},
            [&] { cpu::squared_relu_gradient(grad, x, gradient); },
            [&] { cuda::squared_relu_gradient(grad, x, gradient); }, 1e-6);
        resizable_tensor src(size);
        fill(src, rnd, -3, 3);
        compare("smelu", {&dest},
            [&] { cpu::smelu(dest, src, 1.5f); }, [&] { cuda::smelu(dest, src, 1.5f); }, 1e-6);
        compare("smelu_gradient", {&grad},
            [&] { cpu::smelu_gradient(grad, dest, gradient, 1.5f); },
            [&] { cuda::smelu_gradient(grad, dest, gradient, 1.5f); }, 1e-6);

        // Tensor product attention: rows of heads x rank and rank x width factors.
        const long rows = 29, heads = 3, rank = 5, w = 23;
        resizable_tensor a(rows, heads * rank), b(rows, rank * w), out(rows, heads * w), out_gradient(rows, heads * w),
            a_grad(rows, heads * rank), b_grad(rows, rank * w);
        fill(a, rnd);
        fill(b, rnd);
        fill(out_gradient, rnd);
        fill(out, rnd);
        fill(a_grad, rnd);
        fill(b_grad, rnd);
        compare("tensor_products", {&out},
            [&] { cpu::tensor_products(out, a, b, heads, rank, 0.7f); },
            [&] { cuda::tensor_products(out, a, b, heads, rank, 0.7f); }, 1e-5);
        compare("tensor_products_gradient", {&a_grad, &b_grad},
            [&] { cpu::tensor_products_gradient(a_grad, b_grad, out_gradient, a, b, heads, rank, 0.7f); },
            [&] { cuda::tensor_products_gradient(a_grad, b_grad, out_gradient, a, b, heads, rank, 0.7f); }, 1e-5);

        // The token shift of the keys and values, the first sequence padded.
        const long G = 3, hw = 11;
        resizable_tensor raw(B, 1, T, G * hw), alpha(B, 1, T, G), starts(B), shifted(B, 1, T, G * hw),
            shift_gradient(B, 1, T, G * hw), raw_grad(B, 1, T, G * hw), alpha_grad(B, 1, T, G);
        fill(raw, rnd);
        fill(alpha, rnd, 0, 1);
        fill(shift_gradient, rnd);
        fill(shifted, rnd);
        fill(raw_grad, rnd);
        fill(alpha_grad, rnd);
        starts.host()[0] = 5;
        starts.host()[1] = 0;
        compare("token_shift", {&shifted},
            [&] { cpu::token_shift(shifted, raw, alpha, starts); },
            [&] { cuda::token_shift(shifted, raw, alpha, starts); }, 1e-6);
        compare("token_shift_gradient", {&raw_grad, &alpha_grad},
            [&] { cpu::token_shift_gradient(raw_grad, alpha_grad, shift_gradient, raw, alpha, starts); },
            [&] { cuda::token_shift_gradient(raw_grad, alpha_grad, shift_gradient, raw, alpha, starts); }, 1e-5);

        // The gradient of the geodesic update of rows of 300 values, its two parameters summed over the rows.
        resizable_tensor gx(B, 1, T, 300), gg(B, 1, T, 300), gparams(2), geo_gradient(B, 1, T, 300),
            x_grad(B, 1, T, 300), g_grad(B, 1, T, 300), params_grad(2);
        fill(gx, rnd);
        fill(gg, rnd, -0.2f, 0.2f);
        gparams.host()[0] = 0.8f;
        gparams.host()[1] = 0.1f;
        fill(geo_gradient, rnd);
        fill(x_grad, rnd);
        fill(g_grad, rnd);
        fill(params_grad, rnd);
        compare("geodesic_update_gradient", {&x_grad, &g_grad, &params_grad},
            [&] { cpu::geodesic_update_gradient(x_grad, g_grad, params_grad, geo_gradient, gx, gg, gparams, 3); },
            [&] { cuda::geodesic_update_gradient(x_grad, g_grad, params_grad, geo_gradient, gx, gg, gparams, 3); },
            1e-4, false);

        // Embeddings of 97 tokens of width 33, some tokens repeated, one out of the table.
        const long V = 97, width = 33;
        resizable_tensor ids(B, 1, T, 1), table(V, width), embedded(B, 1, T, width), emb_gradient(B, 1, T, width),
            freqs(V);
        fill(table, rnd);
        fill(emb_gradient, rnd);
        fill(embedded, rnd);
        freqs = 0;
        for (long i = 0; i < B * T; ++i)
        {
            const long token = (i == 7) ? V + 3 : static_cast<long>(rnd.get_random_32bit_number() % 41);
            ids.host()[i] = static_cast<float>(token);
            if (token < V)
                freqs.host()[token] += 1;
        }
        compare("embeddings", {&embedded},
            [&] { cpu::embeddings(embedded, ids, table); }, [&] { cuda::embeddings(embedded, ids, table); }, 0);
        for (bool scale : {false, true})
            compare(std::string("embeddings_gradient") + (scale ? ", scaled" : ""), {&table},
                [&] { cpu::embeddings_gradient(ids, emb_gradient, table, freqs, 0.1f, scale); },
                [&] { cuda::embeddings_gradient(ids, emb_gradient, table, freqs, 0.1f, scale); }, 1e-5, false);
    }

// ----------------------------------------------------------------------------------------

    /*
        The recurrences of the hybrid layers and the operations of the decoders. Their host and
        device versions are compared in dnn.cpp and gguf.cpp; here the device runs each twice
        on the same operands as well, which a race between its threads would tell apart.
    */
    void compare_recurrent_kernels (
        dlib::rand& rnd
    )
    {
        // A gated delta network over sequences cut into runs of 8 tokens.
        const long B = 2, T = 37, Hk = 2, Dk = 40, Hv = 4, Dv = 37, W = 2 * Hk * Dk + Hv * Dv, chunk = 8;
        resizable_tensor qkv(B, 1, T, W), gates(B, 1, T, 2 * Hv), state(B, Hv, Dk, Dv), out, checkpoints;
        fill(qkv, rnd);
        fill(state, rnd, -0.2f, 0.2f);
        for (long r = 0; r < B * T; ++r)
            for (long h = 0; h < Hv; ++h)
            {
                gates.host()[r * 2 * Hv + h] = -0.05f - 0.5f * rnd.get_random_float();
                gates.host()[r * 2 * Hv + Hv + h] = 0.1f + 0.8f * rnd.get_random_float();
            }
        compare("gated_delta_rule", {&out, &state, &checkpoints},
            [&] { cpu::gated_delta_rule(out, state, checkpoints, qkv, gates, Hk, Dk, Hv, 0.3f, true, chunk); },
            [&] { cuda::gated_delta_rule(out, state, checkpoints, qkv, gates, Hk, Dk, Hv, 0.3f, true, chunk); },
            1e-3);
        resizable_tensor delta_gradient(B, 1, T, Hv * Dv), qkv_grad(B, 1, T, W), gates_grad(B, 1, T, 2 * Hv);
        fill(delta_gradient, rnd);
        fill(qkv_grad, rnd);
        fill(gates_grad, rnd);
        compare("gated_delta_rule_gradient", {&qkv_grad, &gates_grad},
            [&] { cpu::gated_delta_rule_gradient(qkv_grad, gates_grad, delta_gradient, qkv, gates, checkpoints, Hk, Dk,
                Hv, 0.3f, true, chunk); },
            [&] { cuda::gated_delta_rule_gradient(qkv_grad, gates_grad, delta_gradient, qkv, gates, checkpoints, Hk,
                Dk, Hv, 0.3f, true, chunk); }, 1e-2, false);

        // The causal convolution of 37 channels, four taps three steps apart, after a history.
        const long C = 37, K = 4, D = 3;
        resizable_tensor x(B, 1, T, C), w(1, 1, C, K), history(B, 1, (K - 1) * D, C), conv, conv_gradient(B, 1, T, C),
            x_grad(B, 1, T, C), w_grad(1, 1, C, K);
        fill(x, rnd);
        fill(w, rnd, -0.5f, 0.5f);
        fill(history, rnd);
        fill(conv_gradient, rnd);
        fill(x_grad, rnd);
        fill(w_grad, rnd);
        compare("causal_conv1d", {&conv},
            [&] { cpu::causal_conv1d(conv, x, w, D, true, history); },
            [&] { cuda::causal_conv1d(conv, x, w, D, true, history); }, 1e-5);
        compare("causal_conv1d_gradient", {&x_grad, &w_grad},
            [&] { cpu::causal_conv1d_gradient(x_grad, w_grad, conv_gradient, x, w, D, true, history); },
            [&] { cuda::causal_conv1d_gradient(x_grad, w_grad, conv_gradient, x, w, D, true, history); }, 1e-4);

        // The gates of five heads, and their gradient.
        const long H = 5;
        resizable_tensor raw(B, 1, T, 2 * H), decay(H), bias(H), made(B, 1, T, 2 * H), gate_gradient(B, 1, T, 2 * H),
            raw_grad(B, 1, T, 2 * H), decay_grad(H), bias_grad(H);
        fill(raw, rnd, -2, 2);
        fill(decay, rnd);
        fill(bias, rnd);
        fill(gate_gradient, rnd);
        fill(made, rnd);
        fill(raw_grad, rnd);
        fill(decay_grad, rnd);
        fill(bias_grad, rnd);
        compare("delta_rule_gates", {&made},
            [&] { cpu::delta_rule_gates(made, raw, decay, bias); },
            [&] { cuda::delta_rule_gates(made, raw, decay, bias); }, 1e-5);
        compare("delta_rule_gates_gradient", {&raw_grad, &decay_grad, &bias_grad},
            [&] { cpu::delta_rule_gates_gradient(raw_grad, decay_grad, bias_grad, gate_gradient, raw, decay, bias); },
            [&] { cuda::delta_rule_gates_gradient(raw_grad, decay_grad, bias_grad, gate_gradient, raw, decay, bias); },
            1e-4);

        // Four streams of hyper-connections over rows of 45 values.
        const long S = 4, E = 45, rows = B * T;
        resizable_tensor streams(rows, 1, 1, S * E), mix_weights(rows, 1, 1, S * E), mixed(rows, 1, 1, E),
            mixed_gradient(rows, 1, 1, E), streams_grad(rows, 1, 1, S * E), weights_grad(rows, 1, 1, S * E),
            injected(rows, 1, 1, S * E), inject(rows, 1, 1, S), injected_gradient(rows, 1, 1, S * E),
            y_grad(rows, 1, 1, E), inject_grad(rows, 1, 1, S);
        fill(streams, rnd);
        fill(mix_weights, rnd);
        fill(mixed_gradient, rnd);
        fill(inject, rnd);
        fill(injected_gradient, rnd);
        fill(y_grad, rnd);
        fill(mixed, rnd);
        fill(streams_grad, rnd);
        fill(weights_grad, rnd);
        fill(injected, rnd);
        fill(inject_grad, rnd);
        compare("hyper_mix", {&mixed},
            [&] { cpu::hyper_mix(mixed, streams, mix_weights, S); },
            [&] { cuda::hyper_mix(mixed, streams, mix_weights, S); }, 1e-5);
        compare("hyper_mix_gradient", {&streams_grad, &weights_grad},
            [&] { cpu::hyper_mix_gradient(streams_grad, weights_grad, mixed_gradient, streams, mix_weights, S); },
            [&] { cuda::hyper_mix_gradient(streams_grad, weights_grad, mixed_gradient, streams, mix_weights, S); },
            1e-5);
        compare("hyper_inject", {&injected},
            [&] { cpu::hyper_inject(injected, streams, mixed, inject); },
            [&] { cuda::hyper_inject(injected, streams, mixed, inject); }, 1e-5);
        compare("hyper_inject_gradient", {&y_grad, &inject_grad},
            [&] { cpu::hyper_inject_gradient(y_grad, inject_grad, injected_gradient, mixed, inject); },
            [&] { cuda::hyper_inject_gradient(y_grad, inject_grad, injected_gradient, mixed, inject); }, 1e-4);

        // The geodesic update of rows narrower and wider than a block of threads.
        for (long width : {40L, 1000L})
        {
            resizable_tensor gx(B, 1, 3, width), gg(B, 1, 3, width);
            fill(gx, rnd);
            fill(gg, rnd, -3, 3);
            compare("geodesic_update, rows of " + std::to_string(width), {&gx},
                [&] { cpu::geodesic_update(gx, gg, 1.2f, 0.01f, 2); },
                [&] { cuda::geodesic_update(gx, gg, 1.2f, 0.01f, 2); }, 1e-5);
        }

        // The normalization and the rotary positions of the rows of a decoder.
        const long heads = 3, head_dim = 24, rope_dims = 16, tokens = 29;
        resizable_tensor norm_src(tokens * heads, head_dim), gamma(head_dim), normed(tokens * heads, head_dim),
            angles(tokens, rope_dims), turned(tokens * heads, head_dim);
        fill(norm_src, rnd, -3, 3);
        fill(gamma, rnd, 0.5f, 1.5f);
        fill(angles, rnd, -1, 1);
        fill(normed, rnd);
        compare("rms_norm_rows", {&normed},
            [&] { cpu::rms_norm_rows(normed, norm_src, gamma, 1e-6f); },
            [&] { cuda::rms_norm_rows(normed, norm_src, gamma, 1e-6f); }, 1e-5);
        for (bool neox : {false, true})
        {
            turned = norm_src;
            compare(std::string("rope_rows") + (neox ? ", neox" : ""), {&turned},
                [&] { cpu::rope_rows(turned, angles, heads, head_dim, rope_dims, neox); },
                [&] { cuda::rope_rows(turned, angles, heads, head_dim, rope_dims, neox); }, 1e-5);
        }

        // Mamba-3 over two sequences of nine tokens, kept in runs of four, then its gradient.
        const long mh = 3, mp = 5, mn = 8, mr = 2, ms = 2, seqs = 2, steps = 9, mchunk = 4;
        const long Z = mh * ms + mh * mp * mn + mh * mr * mn + mh * mp;
        resizable_tensor norms(2, mn), mbias(mh, 2 * mr, mn), misc(2, mh), mxz(mh, 2 * mr, mp), mo(mh, mr, mp);
        for (float& v : norms) v = 1 + 0.2f * static_cast<float>(rnd.get_random_gaussian());
        for (float& v : mbias) v = 1 + 0.3f * static_cast<float>(rnd.get_random_gaussian());
        for (float& v : misc) v = 0.5f * static_cast<float>(rnd.get_random_gaussian());
        for (float& v : mxz) v = 0.7f + 0.3f * static_cast<float>(rnd.get_random_gaussian());
        for (float& v : mo) v = 0.5f + 0.2f * static_cast<float>(rnd.get_random_gaussian());
        resizable_tensor min(seqs * steps, 1, 1, mh * (2 * mp + 3)), mdyn(seqs * steps, 1, 1, 2 * mr * mn + ms),
            mout(seqs * steps, 1, 1, mh * mp), mstate(seqs, 1, 1, Z), mcheckpoints;
        for (float& v : min) v = static_cast<float>(rnd.get_random_gaussian());
        for (float& v : mdyn) v = 1.5f * static_cast<float>(rnd.get_random_gaussian());
        mstate = 0;
        fill(mout, rnd);
        compare("mamba3_step", {&mout, &mstate, &mcheckpoints},
            [&] { cpu::mamba3_step(mout, mstate, mcheckpoints, mchunk, min, mdyn, norms, mbias, misc, mxz, mo,
                1e-6f); },
            [&] { cuda::mamba3_step(mout, mstate, mcheckpoints, mchunk, min, mdyn, norms, mbias, misc, mxz, mo,
                1e-6f); }, 1e-3);
        resizable_tensor mgradient(seqs * steps, 1, 1, mh * mp), in_grad(seqs * steps, 1, 1, mh * (2 * mp + 3)),
            dyn_grad(seqs * steps, 1, 1, 2 * mr * mn + ms), norms_grad(2, mn), bias_grad_m(mh, 2 * mr, mn),
            misc_grad(2, mh), mxz_grad(mh, 2 * mr, mp), mo_grad(mh, mr, mp);
        fill(mgradient, rnd);
        for (resizable_tensor* t : {&in_grad, &dyn_grad, &norms_grad, &bias_grad_m, &misc_grad, &mxz_grad, &mo_grad})
            fill(*t, rnd);
        // The gradients of the constants sum over every token, with atomic additions on the device.
        compare("mamba3_step_gradient", {&in_grad, &dyn_grad, &norms_grad, &bias_grad_m, &misc_grad, &mxz_grad,
            &mo_grad},
            [&] { cpu::mamba3_step_gradient(in_grad, dyn_grad, norms_grad, bias_grad_m, misc_grad, mxz_grad, mo_grad,
                mgradient, mcheckpoints, mchunk, min, mdyn, norms, mbias, misc, mxz, mo, 1e-6f); },
            [&] { cuda::mamba3_step_gradient(in_grad, dyn_grad, norms_grad, bias_grad_m, misc_grad, mxz_grad, mo_grad,
                mgradient, mcheckpoints, mchunk, min, mdyn, norms, mbias, misc, mxz, mo, 1e-6f); }, 1e-2, false);
    }

#endif // DLIB_USE_CUDA

// ----------------------------------------------------------------------------------------

    class dnn_kernels_tester : public tester
    {
    public:
        dnn_kernels_tester (
        ) :
            tester ("test_dnn_kernels",
                    "Runs tests on the kernels the transformer layers add to tensor_tools.h, on the host and, "
                    "with CUDA, against the device.")
        {}

        void perform_test (
        )
        {
            // The references in double precision hold for single precision: no device of OpenVINO in half.
            const npu::exact_scope single_precision;
            dlib::rand rnd(2026);
            test_softmax_rows(rnd);
            test_cross_entropy_rows(rnd);
#ifdef DLIB_USE_CUDA
            compare_act_kernels(rnd);
            compare_head_kernels(rnd);
            compare_expert_kernels(rnd);
            compare_hybrid_kernels(rnd);
            compare_recurrent_kernels(rnd);
#endif
        }
    } a;

}
