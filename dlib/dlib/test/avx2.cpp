// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#include <dlib/cuda/avx2_dlib.h>
#include <dlib/cuda/avx2_kernels.h>
#include <dlib/cuda/cpu_dlib.h>
#include <dlib/cuda/cpu_gguf.h>
#include <dlib/cuda/gguf_blocks.h>
#include <dlib/cuda/tensor_tools.h>
#include <dlib/rand.h>
#include <dlib/simd/cpu_features.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "tester.h"

namespace
{
    using namespace test;
    using namespace dlib;
    using namespace std;

    logger dlog("test.avx2");

    // The largest difference between two tensors, each difference divided by 1 + |value|.
    float worst (const tensor& a, const tensor& b)
    {
        float w = 0;
        const float* x = a.host();
        const float* y = b.host();
        for (size_t i = 0; i < a.size(); ++i)
        {
            if (std::isnan(x[i]) || std::isnan(y[i]))
            {
                if (std::isnan(x[i]) != std::isnan(y[i])) return std::numeric_limits<float>::infinity();
                continue;
            }
            w = std::max(w, std::abs(x[i] - y[i]) / (1 + std::abs(x[i])));
        }
        return w;
    }

    // Values of every size, with the bounds of the approximations and values that are not numbers.
    void fill (tensor& t, dlib::rand& rnd, bool with_nan)
    {
        const float marks[] = { 0.0f, -0.0f, 1e-8f, -1e-8f, 0.624f, 0.626f, -0.625f, 5.0f, -5.0f, 20.0f, -20.0f, 44.0f,
            -44.0f, 88.0f, -88.0f, 100.0f, -100.0f, 1e6f, -1e6f };
        float* p = t.host_write_only();
        for (size_t i = 0; i < t.size(); ++i)
        {
            const double u = rnd.get_random_double();
            if (u < 0.1) p[i] = marks[rnd.get_random_32bit_number() % (sizeof(marks) / sizeof(marks[0]))];
            else if (u < 0.5) p[i] = static_cast<float>(rnd.get_random_gaussian());
            else p[i] = static_cast<float>(8 * rnd.get_random_gaussian());
        }
        if (with_nan && t.size() > 3)
        {
            p[1] = std::numeric_limits<float>::quiet_NaN();
            p[t.size() - 2] = std::numeric_limits<float>::infinity();
            p[t.size() / 2] = -std::numeric_limits<float>::infinity();
        }
    }

    void test_activations (
    )
    {
        dlib::rand rnd;
        // Sizes on both sides of a vector of eight values.
        const long sizes[] = { 1, 7, 8, 9, 31, 64, 1001 };
        for (const long n : sizes)
        {
            resizable_tensor src(1, n), a(1, n), b(1, n);
            fill(src, rnd, n > 8);
            DLIB_TEST(avx2::tanh(a, src));
            cpu::tanh(b, src);
            DLIB_TEST_MSG(worst(b, a) <= 2e-6f, "tanh " << n << ": " << worst(b, a));
            DLIB_TEST(avx2::sigmoid(a, src));
            cpu::sigmoid(b, src);
            DLIB_TEST_MSG(worst(b, a) <= 2e-6f, "sigmoid " << n << ": " << worst(b, a));
            DLIB_TEST(avx2::silu(a, src));
            cpu::silu(b, src);
            DLIB_TEST_MSG(worst(b, a) <= 2e-6f, "silu " << n << ": " << worst(b, a));
            DLIB_TEST(avx2::gelu(a, src));
            cpu::gelu(b, src);
            DLIB_TEST_MSG(worst(b, a) <= 2e-6f, "gelu " << n << ": " << worst(b, a));
            DLIB_TEST(avx2::mish(a, src));
            cpu::mish(b, src);
            DLIB_TEST_MSG(worst(b, a) <= 2e-6f, "mish " << n << ": " << worst(b, a));
            DLIB_TEST(avx2::elu(a, src, 0.7f));
            cpu::elu(b, src, 0.7f);
            DLIB_TEST_MSG(worst(b, a) <= 2e-6f, "elu " << n << ": " << worst(b, a));
            // In place, as the layers call them.
            a = src;
            DLIB_TEST(avx2::tanh(a, a));
            cpu::tanh(b, src);
            DLIB_TEST_MSG(worst(b, a) <= 2e-6f, "tanh in place " << n << ": " << worst(b, a));
        }
    }

    void test_softmax (
    )
    {
        dlib::rand rnd;
        const long shapes[][4] = { { 2, 3, 4, 5 }, { 3, 17, 1, 1 }, { 1, 2, 3, 70 }, { 4, 1, 1, 9 }, { 2, 5, 2, 1 } };
        for (const auto& s : shapes)
        {
            resizable_tensor src(s[0], s[1], s[2], s[3]), a, b;
            a.copy_size(src);
            b.copy_size(src);
            float* p = src.host_write_only();
            for (size_t i = 0; i < src.size(); ++i) p[i] = static_cast<float>(6 * rnd.get_random_gaussian());
            /*
                A row far below its largest value, a row with a value that is not a number, and
                rows that hold minus infinity alone, as those of a masked attention, or plus
                infinity.
            */
            if (src.size() >= 12)
            {
                p[0] = 200;
                p[src.size() - 1] = std::numeric_limits<float>::quiet_NaN();
                for (long c = 0; c < s[3]; ++c) p[s[3] + c] = -std::numeric_limits<float>::infinity();
                p[2 * s[3]] = std::numeric_limits<float>::infinity();
            }
            DLIB_TEST(avx2::softmax(a, src, operation_mode::PLANE_WISE));
            cpu::softmax(b, src, operation_mode::PLANE_WISE);
            DLIB_TEST_MSG(worst(b, a) <= 2e-6f, "softmax over the columns: " << worst(b, a));
            const bool lines = s[2] * s[3] == 1;
            DLIB_TEST(avx2::softmax(a, src, operation_mode::CHANNEL_WISE) == lines);
            if (lines)
            {
                cpu::softmax(b, src, operation_mode::CHANNEL_WISE);
                DLIB_TEST_MSG(worst(b, a) <= 2e-6f, "softmax over the channels: " << worst(b, a));
            }
            DLIB_TEST(avx2::softmax_all(a, src));
            cpu::softmax_all(b, src);
            DLIB_TEST_MSG(worst(b, a) <= 2e-6f, "softmax over a sample: " << worst(b, a));
            // The tensor tools choose the same functions.
            tt::softmax(b, src, operation_mode::PLANE_WISE);
            avx2::softmax(a, src, operation_mode::PLANE_WISE);
#if !defined(DLIB_USE_CUDA) && !defined(DLIB_USE_NPU)
            DLIB_TEST(worst(b, a) == 0);
#endif
        }
    }

    void test_gguf_matvec (
    )
    {
        namespace gb = dlib::gguf_blocks;
        dlib::rand rnd;
        const int types[] = { gb::f32, gb::f16, gb::bf16, gb::q4_0, gb::q4_1, gb::q5_0, gb::q5_1, gb::q8_0, gb::iq4_nl,
            gb::q4_K, gb::q5_K, gb::q6_K };
        for (const int type : types)
        {
            // A small product on the calling thread, then one that the threads share.
            const long shapes[][3] = { { 5, 256, 1 }, { 3, 512, 70 }, { 600, 768, 2 } };
            for (const auto& s : shapes)
            {
                const long rows = s[0], cols = s[1], n = s[2];
                const size_t rb = gb::row_bytes(type, cols);
                std::vector<uint8_t> bytes(static_cast<size_t>(rows) * rb);
                if (type == gb::f32)
                {
                    std::vector<float> values(static_cast<size_t>(rows) * cols);
                    for (float& v : values) v = static_cast<float>(rnd.get_random_gaussian());
                    std::memcpy(bytes.data(), values.data(), bytes.size());
                }
                else if (type == gb::f16 || type == gb::bf16)
                {
                    // Halves and upper halves of floats with small exponents.
                    for (size_t i = 0; i < bytes.size(); i += 2)
                    {
                        bytes[i] = static_cast<uint8_t>(rnd.get_random_8bit_number());
                        bytes[i + 1] = static_cast<uint8_t>((rnd.get_random_8bit_number() & 0x83) | 0x3C);
                    }
                }
                else
                {
                    for (auto& b : bytes) b = static_cast<uint8_t>(rnd.get_random_8bit_number());
                    // The scales of the blocks are halves: their exponents stay small.
                    const size_t block = type == gb::q4_K ? 144 : type == gb::q5_K ? 176 : type == gb::q6_K ? 210
                        : rb * 32 / cols;
                    for (size_t at = 0; at + block <= bytes.size(); at += block)
                    {
                        const size_t scale = type == gb::q6_K ? at + 208 : at;
                        bytes[scale + 1] = static_cast<uint8_t>((bytes[scale + 1] & 0x83) | 0x3C);
                        if (type == gb::q4_K || type == gb::q5_K || type == gb::q4_1 || type == gb::q5_1)
                            bytes[scale + 3] = static_cast<uint8_t>((bytes[scale + 3] & 0x83) | 0x3C);
                    }
                }
                resizable_tensor w(1, static_cast<long long>((bytes.size() + 3) / 4));
                std::memcpy(w.host_write_only(), bytes.data(), bytes.size());
                resizable_tensor x(n, cols), a(n, rows), b(n, rows);
                for (float& v : x) v = static_cast<float>(rnd.get_random_gaussian());
                DLIB_TEST(avx2::gguf_matvec(a, x, w, type, rows, cols, rb));
                cpu::gguf_matvec(b, x, w, type, rows, cols, rb);
                float scale = 1;
                for (const float v : b) scale = std::max(scale, std::abs(v));
                float diff = 0;
                for (size_t i = 0; i < a.size(); ++i) diff = std::max(diff, std::abs(a.host()[i] - b.host()[i]));
                DLIB_TEST_MSG(diff <= 1e-4f * scale, "gguf_matvec, format " << type << ", " << rows << "x" << cols
                    << ", " << n << " vectors: " << diff << " for " << scale);
            }
        }
    }

    /*
        The planes of a product as avx2::gemm() reads them, computed in double precision: for each
        value, alpha times the sum of the products plus beta times the value before, and the sum of
        the magnitudes of the terms, which bounds the rounding of a sum in single precision.
    */
    void reference_gemm (
        float beta, std::vector<double>& expected, std::vector<double>& magnitude, const std::vector<float>& before,
        long dest_rows, long dest_cols, size_t dest_step, float alpha,
        const std::vector<float>& lhs, long lhs_rows, long lhs_cols, size_t lhs_step, bool trans_lhs,
        const std::vector<float>& rhs, long rhs_cols, size_t rhs_step, bool trans_rhs, long k, long planes
    )
    {
        expected.assign(before.begin(), before.end());
        magnitude.assign(before.size(), 0.0);
        for (long t = 0; t < planes; ++t)
        {
            const float* l = lhs.data() + t * lhs_step;
            const float* r = rhs.data() + t * rhs_step;
            for (long i = 0; i < dest_rows; ++i)
                for (long j = 0; j < dest_cols; ++j)
                {
                    double sum = 0, size = 0;
                    for (long p = 0; p < k; ++p)
                    {
                        const double a = trans_lhs ? l[p * lhs_cols + i] : l[i * lhs_cols + p];
                        const double b = trans_rhs ? r[j * rhs_cols + p] : r[p * rhs_cols + j];
                        sum += a * b;
                        size += std::abs(a * b);
                    }
                    const size_t at = t * dest_step + i * dest_cols + j;
                    const double previous = beta == 0 ? 0.0 : beta * expected[at];
                    expected[at] = alpha * sum + previous;
                    magnitude[at] = std::abs(alpha) * size + std::abs(previous) + magnitude[at] * std::abs(beta);
                }
        }
        (void)lhs_rows;
    }

    void test_gemm (
    )
    {
        dlib::rand rnd;
        const auto random_values = [&rnd](size_t n)
        {
            std::vector<float> v(n);
            for (auto& x : v) x = static_cast<float>(rnd.get_random_gaussian());
            return v;
        };
        /*
            Sizes on both sides of the blocks of the kernels (6 rows, 16 columns, 72 rows, 256 values
            of the sum, 1024 columns), both transposes, the values of alpha and beta that the layers
            use, an empty sum, several planes with an operand or dest shared, and products large
            enough for the threads: planes split into ranges, of their own in dest when the pool has
            twice as many threads as planes or more, or sharing dest on two threads and more.
        */
        struct shape { long m, n, k, planes; bool shared_lhs, shared_rhs, shared_dest; float alpha, beta; };
        const shape shapes[] = {
            { 1, 1, 1, 1, false, false, false, 1, 0 }, { 5, 7, 3, 1, false, false, false, 1, 0 },
            { 6, 16, 8, 1, false, false, false, 1, 1 }, { 7, 17, 9, 1, false, false, false, 0.5f, 0 },
            { 13, 33, 257, 1, false, false, false, -2, 0.25f }, { 73, 50, 300, 1, false, false, false, 1, 1 },
            { 2, 1100, 300, 1, false, false, false, 1, 0.5f }, { 20, 1100, 600, 1, false, false, false, 1, 0 },
            { 300, 200, 300, 1, false, false, false, 0.125f, 1 }, { 9, 11, 0, 1, false, false, false, 1, 0.5f },
            { 9, 11, 0, 1, false, false, false, 1, 0 }, { 12, 20, 40, 5, false, false, false, 1, 0 },
            { 12, 20, 40, 4, true, false, false, 1, 1 }, { 12, 20, 40, 4, false, true, false, 1, 0 },
            { 12, 20, 40, 3, false, false, true, 1, 1 }, { 64, 64, 64, 24, false, false, false, 0.125f, 0 },
            { 100, 100, 100, 3, false, false, false, 1, 0 }, { 200, 120, 100, 2, false, false, false, 1, 0.5f },
            { 200, 120, 100, 3, false, false, false, 1, 0.5f }, { 200, 120, 100, 3, false, false, true, 1, 1 },
            { 120, 200, 100, 3, false, true, true, 1, 0 }
        };
        for (const shape& s : shapes)
        {
            for (int t = 0; t < 4; ++t)
            {
                const bool trans_lhs = (t & 1) != 0, trans_rhs = (t & 2) != 0;
                const long lhs_rows = trans_lhs ? s.k : s.m, lhs_cols = trans_lhs ? s.m : s.k;
                const long rhs_rows = trans_rhs ? s.n : s.k, rhs_cols = trans_rhs ? s.k : s.n;
                const size_t lhs_step = s.shared_lhs ? 0 : static_cast<size_t>(lhs_rows * lhs_cols);
                const size_t rhs_step = s.shared_rhs ? 0 : static_cast<size_t>(rhs_rows * rhs_cols);
                const size_t dest_step = s.shared_dest ? 0 : static_cast<size_t>(s.m * s.n);
                const std::vector<float> lhs = random_values(
                    std::max<size_t>(1, lhs_rows * lhs_cols * (s.shared_lhs ? 1 : s.planes)));
                const std::vector<float> rhs = random_values(
                    std::max<size_t>(1, rhs_rows * rhs_cols * (s.shared_rhs ? 1 : s.planes)));
                std::vector<float> dest = random_values(s.m * s.n * (s.shared_dest ? 1 : s.planes));
                // With beta == 0 the values of dest take no part, numbers or not.
                if (s.beta == 0) dest[dest.size() / 2] = std::numeric_limits<float>::quiet_NaN();
                std::vector<double> expected, magnitude;
                reference_gemm(s.beta, expected, magnitude, dest, s.m, s.n, dest_step, s.alpha, lhs, lhs_rows,
                    lhs_cols, lhs_step, trans_lhs, rhs, rhs_cols, rhs_step, trans_rhs, s.k, s.planes);
                DLIB_TEST(avx2::gemm(s.beta, dest.data(), s.m, s.n, dest_step, s.alpha, lhs.data(), lhs_rows, lhs_cols,
                    lhs_step, trans_lhs, rhs.data(), rhs_rows, rhs_cols, rhs_step, trans_rhs, s.planes));
                double worst_error = 0;
                for (size_t i = 0; i < dest.size(); ++i)
                {
                    const double error = std::abs(dest[i] - expected[i]);
                    if (!(error <= 2e-6 * (magnitude[i] + 1e-30) * (1 + s.k / 64.0)))
                        worst_error = std::max(worst_error, std::isnan(error) ? 1e30 : error);
                }
                DLIB_TEST_MSG(worst_error == 0, "gemm " << s.m << "x" << s.n << "x" << s.k << ", " << s.planes
                    << " planes, transposes " << trans_lhs << trans_rhs << ": " << worst_error);
            }
        }
        // Dimensions that make no product, and a dest that overlaps an operand, are declined.
        std::vector<float> a = random_values(12), b = random_values(12), d(9, 1.0f);
        DLIB_TEST(!avx2::gemm(0, d.data(), 3, 3, 0, 1, a.data(), 3, 4, 0, false, b.data(), 3, 4, 0, false, 1));
        DLIB_TEST(!avx2::gemm(0, a.data(), 3, 3, 0, 1, a.data() + 3, 3, 3, 0, false, b.data(), 3, 3, 0, false, 1));
        DLIB_TEST(d == std::vector<float>(9, 1.0f));
        // The tensor tools take the product of avx2_dlib.h only in a build that defines DLIB_AVX2_GEMM.
        resizable_tensor x(5, 7), y(7, 3), z(5, 3), w(5, 3);
        float* xp = x.host_write_only();
        for (size_t i = 0; i < x.size(); ++i) xp[i] = static_cast<float>(rnd.get_random_gaussian());
        float* yp = y.host_write_only();
        for (size_t i = 0; i < y.size(); ++i) yp[i] = static_cast<float>(rnd.get_random_gaussian());
        tt::gemm(0, z, 1, x, false, y, false);
        DLIB_TEST(avx2::gemm(0, w.host(), 5, 3, 0, 1, x.host(), 5, 7, 0, false, y.host(), 7, 3, 0, false, 1));
#if defined(DLIB_AVX2_GEMM) && !defined(DLIB_USE_CUDA) && !defined(DLIB_USE_NPU)
        DLIB_TEST(worst(z, w) == 0);
#else
        DLIB_TEST(worst(z, w) <= 1e-5f);
#endif
    }

    /*
        The products of tt::gemm() over tensors, for both modes, against products in double precision: planes of
        their own, a matrix that every plane shares, both transposes and beta.  A build that defines
        DLIB_AVX2_GEMM takes them from avx2::gemm(), whose geometry this checks; another one from the product of
        dlib.
    */
    void test_gemm_of_tensors (
    )
    {
        dlib::rand rnd;
        const auto fill_values = [&rnd](tensor& t)
        {
            float* p = t.host_write_only();
            for (size_t i = 0; i < t.size(); ++i) p[i] = static_cast<float>(rnd.get_random_gaussian());
        };
        for (int c = 0; c < 8; ++c)
        {
            const bool trans_lhs = (c & 1) != 0, trans_rhs = (c & 2) != 0, shared = (c & 4) != 0;
            const float beta = c % 3 == 0 ? 0.0f : 0.5f;
            /*
                Planes of 4 x 5 times 5 x 6, over 2 samples and 3 channels; a left operand shared by every plane is
                a matrix whose rows are its samples and whose columns are its channels, as the planes take it.
            */
            resizable_tensor lhs, rhs(2, 3, trans_rhs ? 6 : 5, trans_rhs ? 5 : 6), dest(2, 3, 4, 6);
            if (shared) lhs.set_size(trans_lhs ? 5 : 4, trans_lhs ? 4 : 5);
            else lhs.set_size(2, 3, trans_lhs ? 5 : 4, trans_lhs ? 4 : 5);
            fill_values(lhs);
            fill_values(rhs);
            fill_values(dest);
            std::vector<double> expected(dest.size()), magnitude(dest.size());
            for (long t = 0; t < 6; ++t)
                for (long i = 0; i < 4; ++i)
                    for (long j = 0; j < 6; ++j)
                    {
                        double sum = 0, size = 0;
                        for (long p = 0; p < 5; ++p)
                        {
                            const float* l = lhs.host() + (shared ? 0 : t * 20);
                            const float* r = rhs.host() + t * 30;
                            const double a = trans_lhs ? l[p * 4 + i] : l[i * 5 + p];
                            const double b = trans_rhs ? r[j * 5 + p] : r[p * 6 + j];
                            sum += a * b;
                            size += std::abs(a * b);
                        }
                        const size_t at = t * 24 + i * 6 + j;
                        expected[at] = 0.75 * sum + beta * dest.host()[at];
                        magnitude[at] = 0.75 * size + std::abs(beta * dest.host()[at]);
                    }
            tt::gemm(beta, dest, 0.75f, lhs, trans_lhs, rhs, trans_rhs, operation_mode::PLANE_WISE);
            double worst_error = 0;
            for (size_t i = 0; i < dest.size(); ++i)
                worst_error = std::max(worst_error, std::abs(dest.host()[i] - expected[i]) / (magnitude[i] + 1e-6));
            DLIB_TEST_MSG(worst_error < 1e-5, "tt::gemm over planes, case " << c << ": " << worst_error);
        }
        // The matrices mat() makes of tensors of several dimensions.
        resizable_tensor x(7, 2, 1, 5), y(10, 3), z(7, 3);
        fill_values(x);
        fill_values(y);
        tt::gemm(0, z, 1, x, false, y, false);
        double worst_error = 0;
        for (long i = 0; i < 7; ++i)
            for (long j = 0; j < 3; ++j)
            {
                double sum = 0, size = 0;
                for (long p = 0; p < 10; ++p)
                {
                    sum += static_cast<double>(x.host()[i * 10 + p]) * y.host()[p * 3 + j];
                    size += std::abs(static_cast<double>(x.host()[i * 10 + p]) * y.host()[p * 3 + j]);
                }
                worst_error = std::max(worst_error, std::abs(z.host()[i * 3 + j] - sum) / (size + 1e-6));
            }
        DLIB_TEST_MSG(worst_error < 1e-5, "tt::gemm over the channels: " << worst_error);
    }

    // The recurrence of the gated delta networks and its gradient, through the kernels and through the loops.
    void test_gated_delta_rule (
    )
    {
        dlib::rand rnd(19);
        struct shape { long B, T, Hk, Dk, Hv, Dv, chunk; bool normalize; };
        // The last shape keeps no checkpoint in its forward pass (chunk 0), its gradient taking chunks of four.
        const shape shapes[] = { {2, 37, 2, 16, 4, 20, 8, true}, {1, 64, 1, 64, 2, 64, 16, false},
            {2, 9, 3, 8, 3, 7, 4, true}, {1, 5, 1, 3, 2, 9, 5, false}, {1, 11, 1, 8, 1, 8, 0, true} };
        for (const shape& z : shapes)
        {
            resizable_tensor qkv(z.B, 1, z.T, 2 * z.Hk * z.Dk + z.Hv * z.Dv), gates(z.B, 1, z.T, 2 * z.Hv);
            float* in = qkv.host_write_only();
            for (size_t i = 0; i < qkv.size(); ++i)
                in[i] = static_cast<float>(rnd.get_random_gaussian());
            // Keys of a norm near one without the normalization, so that the recurrence stays bounded.
            if (!z.normalize)
                for (long n = 0; n < z.B * z.T; ++n)
                    for (long i = 0; i < z.Hk * z.Dk; ++i)
                        in[n * qkv.nc() + z.Hk * z.Dk + i] /= std::sqrt(static_cast<float>(z.Dk));
            float* g = gates.host_write_only();
            for (long n = 0; n < z.B * z.T; ++n)
                for (long h = 0; h < z.Hv; ++h)
                {
                    g[n * 2 * z.Hv + h] = static_cast<float>(-0.5 * rnd.get_random_double());
                    g[n * 2 * z.Hv + z.Hv + h] = static_cast<float>(0.05 + 0.9 * rnd.get_random_double());
                }
            const float scale = 1.0f / std::sqrt(static_cast<float>(z.Dk));
            resizable_tensor state_a(z.B, z.Hv, z.Dk, z.Dv), state_b;
            float* sp = state_a.host_write_only();
            for (size_t i = 0; i < state_a.size(); ++i)
                sp[i] = static_cast<float>(0.1 * rnd.get_random_gaussian());
            state_b = state_a;
            resizable_tensor out_a, out_b, check_a, check_b;
            cpu::gated_delta_rule(out_a, state_a, check_a, qkv, gates, z.Hk, z.Dk, z.Hv, scale, z.normalize, z.chunk);
            cpu::gated_delta_rule(out_b, state_b, check_b, qkv, gates, z.Hk, z.Dk, z.Hv, scale, z.normalize, z.chunk,
                &avx2::kernels::delta_rule_token);
            DLIB_TEST_MSG(worst(out_a, out_b) < 1e-5 && worst(state_a, state_b) < 1e-5 &&
                worst(check_a, check_b) < 1e-5, "gated_delta_rule, " << z.Dk << " x " << z.Dv << ": "
                << worst(out_a, out_b) << " " << worst(state_a, state_b) << " " << worst(check_a, check_b));
            resizable_tensor no_state;
#if !defined(DLIB_USE_CUDA) && !defined(DLIB_USE_NPU)
            // The tensor tools take the kernels on this processor; a build for a device computes there instead.
            resizable_tensor out_t, check_t;
            resizable_tensor out_c, check_c;
            tt::gated_delta_rule(out_t, no_state, check_t, qkv, gates, z.Hk, z.Dk, z.Hv, scale, z.normalize,
                z.chunk);
            cpu::gated_delta_rule(out_c, no_state, check_c, qkv, gates, z.Hk, z.Dk, z.Hv, scale, z.normalize,
                z.chunk, &avx2::kernels::delta_rule_token);
            DLIB_TEST(max(abs(mat(out_t) - mat(out_c))) == 0);
#endif
            // The gradients, from the checkpoints of a pass without state.
            resizable_tensor gi(z.B, 1, z.T, z.Hv * z.Dv);
            float* gp = gi.host_write_only();
            for (size_t i = 0; i < gi.size(); ++i)
                gp[i] = static_cast<float>(rnd.get_random_gaussian());
            resizable_tensor dqkv_a, dgates_a, dqkv_b, dgates_b;
            dqkv_a.copy_size(qkv);
            dgates_a.copy_size(gates);
            dqkv_b.copy_size(qkv);
            dgates_b.copy_size(gates);
            dqkv_a = 0;
            dqkv_b = 0;
            const long chunk = z.chunk > 0 ? z.chunk : 4;
            resizable_tensor out_g, check_g;
            cpu::gated_delta_rule(out_g, no_state, check_g, qkv, gates, z.Hk, z.Dk, z.Hv, scale, z.normalize, chunk);
            cpu::gated_delta_rule_gradient(dqkv_a, dgates_a, gi, qkv, gates, check_g, z.Hk, z.Dk, z.Hv, scale,
                z.normalize, chunk);
            cpu::gated_delta_rule_gradient(dqkv_b, dgates_b, gi, qkv, gates, check_g, z.Hk, z.Dk, z.Hv, scale,
                z.normalize, chunk, &avx2::kernels::delta_rule_token, &avx2::kernels::delta_rule_token_gradient);
            DLIB_TEST_MSG(worst(dqkv_a, dqkv_b) < 1e-4 && worst(dgates_a, dgates_b) < 1e-4,
                "gated_delta_rule_gradient, " << z.Dk << " x " << z.Dv << ": " << worst(dqkv_a, dqkv_b) << " "
                << worst(dgates_a, dgates_b));
        }
    }

    class avx2_tester : public tester
    {
    public:
        avx2_tester (
        ) :
            tester ("test_avx2",
                    "Runs tests on the functions of the tensor tools written for AVX2 against those of cpu_dlib.h.")
        {}

        void perform_test (
        )
        {
            if (!avx2::is_available())
            {
                dlog << LINFO << "no AVX2, FMA, F16C, POPCNT, BMI1, BMI2, LZCNT and MOVBE on this processor or in "
                    "this build (" << describe(get_cpu_features()) << "): the functions decline";
                resizable_tensor a(1, 8), b(1, 8);
                a = 1;
                b = 0;
                DLIB_TEST(!avx2::tanh(b, a) && !avx2::gelu(b, a) && !avx2::softmax_all(b, a));
                DLIB_TEST(sum(mat(b)) == 0);
                return;
            }
            print_spinner();
            test_activations();
            print_spinner();
            test_softmax();
            print_spinner();
            test_gguf_matvec();
            print_spinner();
            test_gemm();
            print_spinner();
            test_gemm_of_tensors();
            print_spinner();
            test_gated_delta_rule();
        }
    } a;

}
