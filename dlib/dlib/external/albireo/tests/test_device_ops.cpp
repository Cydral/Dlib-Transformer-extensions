// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    Checks the operations of dlib on weight matrices kept in their GGUF formats
    (dlib/cuda/gguf_blocks.h) against the processor kernels of the engine.

        test_device_ops [card]

    With CUDA, the operations run on the card given, or on the one with the most memory;
    otherwise on the processor, through the host code of dlib.  First, on the processor, the
    lanes of the kernel of the device for Q4_K and Q6_K (gguf_blocks::lane_products()), against
    the values qk_dequantize_row() gives.  Then, for every format:
        - tt::gguf_dequantize() against qk_dequantize_row(), row by row;
        - tt::gguf_matvec() for 1 to 20 tokens and for 130 tokens, against products in double
          precision with the rows qk_dequantize_row() expands, with activations that start on
          16 bytes and with activations that do not;
        - tt::gguf_gemm() for 64 and 130 tokens, in every arithmetic the device computes
          with, through tiles of one row to the whole matrix, against the same products;
    then tt::rms_norm_rows(), tt::add_rms_norm_rows() and tt::silu_multiply() against their
    definitions, and tt::add() with one row added to each row of a pass, as the biases of the
    attention are; tt::rope_rows() against the rotation in double precision, for one set of
    rows and for two; tt::paged_kv_store() and
    tt::paged_kv_gather() against the rows the processor writes (qk_float_to_half_row(),
    qk_rotate_row() and qk_float_to_q8_row()), for heads of 32 to 256 values in half
    precision and in 8 bits; tt::paged_attention() against the attention in double precision
    over pages that hold the rows the processor wrote, for tokens near and far from the start
    of their sequences, with several query heads per key/value head; tt::paged_attention_rows()
    against tt::paged_attention() for the consecutive tokens of a sequence, from its start and
    from further on, in runs of a few tokens and in one run.  The operations of the
    hybrid decoders follow: tt::expert_routes() against a sort of the scores, experts of
    equal rank included; tt::gguf_matvec_picked() for every format against products in
    double precision with the rows of the matrices its picks name; tt::squared_relu() and
    tt::mix_rows() against their definitions; tt::mamba3_step() and tt::geodesic_update()
    against the processor code of dlib, with the geometry of the layers of Olala 1.0 mini,
    token by token and several tokens in one call.  The operations of the layers of the qwen4
    family come next, against the processor code of dlib: tt::gated_delta_rule() with the
    geometry of the gated delta networks of Qwen 4 35B (16 key heads and 32 value heads of
    128 values), token by token from a state and over a prompt with its checkpoints, then its
    gradient, tt::causal_conv1d() with and without dilation and its gradient,
    tt::delta_rule_gates(), tt::hyper_mix() and tt::hyper_inject() with their gradients; the
    time of the recurrence of one generated token and of a prompt of 512 tokens follows.
    The program ends with the time of the products of one and of eight tokens with the
    matrices of a model of 2 billion parameters, and the rate at which they read the
    weights, with the time of the attention of a generated token over 4,096 positions, and
    with the time of one token in a block of a hybrid decoder of the size of those of
    Olala 1.0 mini and in a block of a dense decoder of 4 billion parameters, operation by
    operation and as the passes of the layers chain them.  The measures of the longer passes
    follow: the time of a launch of a kernel, the products of 64 and 512 tokens through tiles
    in each arithmetic, and the attention of 512 tokens token by token and over all of them
    together.
*/

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include <dlib/cuda/cpu_gguf.h>
#include <dlib/cuda/gguf_blocks.h>
#include <dlib/cuda/kv_pages.h>
#include <dlib/cuda/tensor_tools.h>
#ifdef DLIB_USE_CUDA
#include <cuda_runtime_api.h>
#endif

#include "../engine/qkernels.h"

using namespace albireo;
namespace gb = dlib::gguf_blocks;

namespace
{
    int failures = 0;

    void expect(bool ok, const std::string& what)
    {
        if (!ok)
        {
            ++failures;
            std::printf("FAILED: %s\n", what.c_str());
        }
    }

    struct format
    {
        int type;
        const char* name;
        // The offsets of the scales in half precision within a block, and the bytes of a block.
        std::vector<size_t> halves;
        size_t block_bytes;
        long block_values;
    };

    const std::vector<format>& formats()
    {
        static const std::vector<format> list = {
            { gb::f32, "F32", {}, 4, 1 },
            { gb::f16, "F16", {}, 2, 1 },
            { gb::bf16, "BF16", {}, 2, 1 },
            { gb::q4_0, "Q4_0", { 0 }, 18, 32 },
            { gb::q4_1, "Q4_1", { 0, 2 }, 20, 32 },
            { gb::q5_0, "Q5_0", { 0 }, 22, 32 },
            { gb::q5_1, "Q5_1", { 0, 2 }, 24, 32 },
            { gb::q8_0, "Q8_0", { 0 }, 34, 32 },
            { gb::iq4_nl, "IQ4_NL", { 0 }, 18, 32 },
            { gb::q4_K, "Q4_K", { 0, 2 }, 144, 256 },
            { gb::q5_K, "Q5_K", { 0, 2 }, 176, 256 },
            { gb::q6_K, "Q6_K", { 208 }, 210, 256 }
        };
        return list;
    }

    void put_u16(uint8_t* p, uint16_t v)
    {
        p[0] = static_cast<uint8_t>(v & 0xFF);
        p[1] = static_cast<uint8_t>(v >> 8);
    }

    /*
        A row of cols values in format f: random bytes, the values of the floating formats
        within [-1, 1], and the scales of the blocks finite and small enough for products of
        a few units.
    */
    void random_row(const format& f, uint8_t* row, long cols, std::mt19937& rng)
    {
        std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
        std::uniform_int_distribution<int> byte(0, 255);
        if (f.type == gb::f32)
        {
            for (long i = 0; i < cols; ++i)
            {
                const float v = unit(rng);
                std::memcpy(row + 4 * i, &v, 4);
            }
            return;
        }
        if (f.type == gb::f16 || f.type == gb::bf16)
        {
            for (long i = 0; i < cols; ++i)
            {
                const float v = unit(rng);
                uint32_t bits;
                std::memcpy(&bits, &v, 4);
                put_u16(row + 2 * i, f.type == gb::f16 ? qk_float_to_half(v) : static_cast<uint16_t>(bits >> 16));
            }
            return;
        }
        const long blocks = cols / f.block_values;
        for (size_t i = 0; i < static_cast<size_t>(blocks) * f.block_bytes; ++i)
            row[i] = static_cast<uint8_t>(byte(rng));
        std::uniform_real_distribution<float> scale(0.004f, 0.012f);
        for (long b = 0; b < blocks; ++b)
            for (size_t at : f.halves)
            {
                const float s = scale(rng) * (byte(rng) < 128 ? -1.0f : 1.0f);
                put_u16(row + static_cast<size_t>(b) * f.block_bytes + at, qk_float_to_half(s));
            }
    }

    void random_floats(float* p, size_t n, float range, std::mt19937& rng)
    {
        std::uniform_real_distribution<float> d(-range, range);
        for (size_t i = 0; i < n; ++i) p[i] = d(rng);
    }

    // The tensor that holds the bytes of a matrix: dlib tensors hold floats.
    void load_weights(dlib::resizable_tensor& w, const std::vector<uint8_t>& bytes)
    {
        w.set_size(static_cast<long long>((bytes.size() + 3) / 4));
        float* p = w.host_write_only();
        std::memset(p, 0, w.size() * sizeof(float));
        std::memcpy(p, bytes.data(), bytes.size());
    }

    // Waits for the kernels the device still runs.
    void wait_device()
    {
#ifdef DLIB_USE_CUDA
        cudaStreamSynchronize(0);
#endif
    }

    const char* precision_name(dlib::gguf_precision p)
    {
        return p == dlib::gguf_precision::half ? "halves" : p == dlib::gguf_precision::tf32 ? "TF32" : "single";
    }

    const dlib::gguf_precision precisions[] = { dlib::gguf_precision::single, dlib::gguf_precision::tf32,
        dlib::gguf_precision::half };

    // The floats of the work of tt::gguf_gemm() for n tokens, cols columns and tiles of tile_rows rows.
    size_t gemm_work(long n, long cols, long tile_rows, dlib::gguf_precision p)
    {
        if (p != dlib::gguf_precision::half) return static_cast<size_t>(tile_rows) * static_cast<size_t>(cols);
        const size_t activations = (static_cast<size_t>(n) * static_cast<size_t>(cols) * 2 + 15) / 16 * 16;
        return (activations + static_cast<size_t>(tile_rows) * static_cast<size_t>(cols) * 2 + 3) / 4;
    }

    /*
        tt::gguf_gemm() in every arithmetic the device computes with, for 64 and 130 tokens and
        tiles of one row, of a few rows and of the whole matrix, against products in double
        precision with the rows qk_dequantize_row() expands; then the float that the products in
        half precision set when an activation lies beyond the halves.
    */
    void check_gemm(const format& f, long rows, long cols, std::mt19937& rng)
    {
        const size_t rb = gb::row_bytes(f.type, cols);
        std::vector<uint8_t> bytes(static_cast<size_t>(rows) * rb);
        for (long r = 0; r < rows; ++r) random_row(f, bytes.data() + static_cast<size_t>(r) * rb, cols, rng);
        dlib::resizable_tensor w;
        load_weights(w, bytes);
        std::vector<float> ref(static_cast<size_t>(rows * cols));
        for (long r = 0; r < rows; ++r)
            qk_dequantize_row(static_cast<dlib::ggml_type>(f.type), bytes.data() + static_cast<size_t>(r) * rb,
                ref.data() + r * cols, cols);
        for (dlib::gguf_precision p : precisions)
        {
            if (!dlib::tt::gguf_gemm_computes(p)) continue;
            double worst = 0;
            bool flagged = false;
            for (long n : { 64L, 130L })
            {
                dlib::resizable_tensor x(n, cols), y(n, rows), saturated(1);
                random_floats(x.host_write_only(), x.size(), 1.0f, rng);
                std::vector<double> want(static_cast<size_t>(n * rows)), size(static_cast<size_t>(n * rows));
                const float* xp = x.host();
                for (long t = 0; t < n; ++t)
                    for (long r = 0; r < rows; ++r)
                    {
                        double sum = 0, magnitude = 0;
                        for (long i = 0; i < cols; ++i)
                        {
                            const double term = static_cast<double>(ref[static_cast<size_t>(r * cols + i)])
                                * xp[t * cols + i];
                            sum += term;
                            magnitude += std::fabs(term);
                        }
                        want[static_cast<size_t>(t * rows + r)] = sum;
                        size[static_cast<size_t>(t * rows + r)] = magnitude;
                    }
                for (long tile : { 1L, 7L, rows })
                {
                    dlib::resizable_tensor work;
                    work.set_size(static_cast<long long>(gemm_work(n, cols, tile, p)));
                    saturated = 0;
                    y = 1e30f;
                    dlib::tt::gguf_gemm(y, x, w, f.type, rows, cols, rb, work, p, saturated);
                    const float* got = y.host();
                    for (size_t i = 0; i < want.size(); ++i)
                        worst = std::max(worst, std::fabs(got[i] - want[i]) / (size[i] + 1e-6));
                    flagged = flagged || saturated.host()[0] != 0.0f;
                }
            }
            // The floats keep 24 bits of the products, the tensor cores 10 of each factor, the halves 11.
            const double tolerance = p == dlib::gguf_precision::single ? 2e-5 : 2e-3;
            const std::string what = std::string(f.name) + " " + std::to_string(rows) + "x" + std::to_string(cols)
                + ", products of many tokens, " + precision_name(p);
            expect(worst <= tolerance, what + " (relative error " + std::to_string(worst) + ")");
            expect(!flagged, what + ": no value beyond the halves");
            std::printf("  %-7s %4ldx%-5ld products of many tokens, %-6s within %.2g of their magnitude\n", f.name,
                rows, cols, precision_name(p), worst);
        }
        if (dlib::tt::gguf_gemm_computes(dlib::gguf_precision::half))
        {
            const long n = 64;
            dlib::resizable_tensor x(n, cols), y(n, rows), saturated(1), work;
            random_floats(x.host_write_only(), x.size(), 1.0f, rng);
            x.host()[cols + 3] = 70000.0f;
            work.set_size(static_cast<long long>(gemm_work(n, cols, rows, dlib::gguf_precision::half)));
            saturated = 0;
            dlib::tt::gguf_gemm(y, x, w, f.type, rows, cols, rb, work, dlib::gguf_precision::half, saturated);
            expect(saturated.host()[0] != 0.0f, std::string(f.name) + ": an activation beyond the halves is told");
        }
    }

    void check_format(const format& f, long rows, long cols, std::mt19937& rng)
    {
        const size_t rb = gb::row_bytes(f.type, cols);
        const std::string what = std::string(f.name) + " " + std::to_string(rows) + "x" + std::to_string(cols);
        expect(rb == qk_row_bytes(static_cast<dlib::ggml_type>(f.type), cols), what + ": row bytes");
        std::vector<uint8_t> bytes(static_cast<size_t>(rows) * rb);
        for (long r = 0; r < rows; ++r) random_row(f, bytes.data() + static_cast<size_t>(r) * rb, cols, rng);
        dlib::resizable_tensor w;
        load_weights(w, bytes);

        // The reference rows.
        std::vector<float> ref(static_cast<size_t>(rows * cols));
        for (long r = 0; r < rows; ++r)
            qk_dequantize_row(static_cast<dlib::ggml_type>(f.type), bytes.data() + static_cast<size_t>(r) * rb,
                ref.data() + r * cols, cols);

        // Expansion of all the rows, then of rows in the middle.
        const long firsts[] = { 0, 5 };
        for (long first : firsts)
        {
            const long count = first == 0 ? rows : std::min<long>(17, rows - first);
            dlib::resizable_tensor out(count, cols);
            dlib::tt::gguf_dequantize(out, w, f.type, first, count, cols, rb);
            const float* got = out.host();
            double worst = 0;
            for (long i = 0; i < count * cols; ++i)
            {
                const double a = ref[static_cast<size_t>(first * cols + i)];
                worst = std::max(worst, std::fabs(got[i] - a) / std::max(1.0, std::fabs(a)));
            }
            expect(worst <= 1e-5, what + ": expansion from row " + std::to_string(first) + " (relative error "
                + std::to_string(worst) + ")");
        }

        // Products, with activations on 16 bytes and with activations one float further.
        const long tokens[] = { 1, 2, 3, 4, 5, 8, 9, 16, 20, 130 };
        double worst = 0;
        for (long n : tokens)
            for (int shift = 0; shift < 2; ++shift)
            {
                dlib::resizable_tensor x(n * cols + shift);
                random_floats(x.host_write_only(), x.size(), 1.0f, rng);
                dlib::alias_tensor xa(n, cols);
                const dlib::alias_tensor_instance xs = xa(x, static_cast<size_t>(shift));
                dlib::resizable_tensor y(n, rows);
                dlib::tt::gguf_matvec(y, xs, w, f.type, rows, cols, rb);
                const float* got = y.host();
                const float* xp = x.host() + shift;
                for (long t = 0; t < n; ++t)
                    for (long r = 0; r < rows; ++r)
                    {
                        double sum = 0, magnitude = 0;
                        for (long i = 0; i < cols; ++i)
                        {
                            const double term = static_cast<double>(ref[static_cast<size_t>(r * cols + i)])
                                * xp[t * cols + i];
                            sum += term;
                            magnitude += std::fabs(term);
                        }
                        const double err = std::fabs(got[t * rows + r] - sum) / (magnitude + 1e-6);
                        worst = std::max(worst, err);
                    }
            }
        expect(worst <= 2e-5, what + ": products (relative error " + std::to_string(worst) + ")");
        std::printf("  %-7s %4ldx%-5ld products within %.2g of their magnitude\n", f.name, rows, cols, worst);
    }

    /*
        The products in whole numbers of a format that has them: the 8-bit form of a row against
        the one the processor writes, the products of one matrix, of a group with biases and of
        a gated pair against the same whole numbers multiplied on the processor from the form
        the device wrote, then against the products of the floats, which the rounding of the
        activations moves by a small part of a row.
    */
    void check_integer(const format& f, long rows, long cols, std::mt19937& rng)
    {
        const size_t rb = gb::row_bytes(f.type, cols);
        const std::string what = std::string(f.name) + " " + std::to_string(rows) + "x" + std::to_string(cols);
        dlib::resizable_tensor w[3], bias[2];
        const long sizes[3] = { rows, rows / 2 + 1, rows };
        for (int p = 0; p < 3; ++p)
        {
            std::vector<uint8_t> bytes(static_cast<size_t>(sizes[p]) * rb);
            for (long r = 0; r < sizes[p]; ++r) random_row(f, bytes.data() + static_cast<size_t>(r) * rb, cols, rng);
            load_weights(w[p], bytes);
        }
        for (int p = 0; p < 2; ++p)
        {
            bias[p].set_size(1, sizes[p]);
            random_floats(bias[p].host_write_only(), bias[p].size(), 1.0f, rng);
        }
        dlib::resizable_tensor x(1, cols);
        random_floats(x.host_write_only(), x.size(), 1.0f, rng);
        const size_t floats = gb::quantized_floats(cols);
        dlib::resizable_tensor form(1, static_cast<long>(floats)), form_host(1, static_cast<long>(floats));
        dlib::tt::gguf_quantize_rows(form, x, cols);
        dlib::cpu::gguf_quantize_rows(form_host, x, cols);
        const int8_t* q = reinterpret_cast<const int8_t*>(form.host());
        const int8_t* q_host = reinterpret_cast<const int8_t*>(form_host.host());
        int apart = 0;
        for (long i = 0; i < cols; ++i) apart = std::max(apart, std::abs(q[i] - q_host[i]));
        float scale_apart = 0;
        for (size_t i = static_cast<size_t>(cols) / 4; i < floats; ++i)
            scale_apart = std::max(scale_apart, std::abs(form.host()[i] - form_host.host()[i])
                / (1e-6f + std::abs(form_host.host()[i])));
        // A fused multiplication and addition may round a value at a half the other way.
        expect(apart <= 1 && scale_apart <= (apart == 0 ? 1e-5f : 0.02f), what + ": the 8-bit form of a row");

        auto distance = [](const dlib::tensor& a, const dlib::tensor& b) {
            float worst = 0, size = 1e-6f;
            for (size_t i = 0; i < a.size(); ++i)
            {
                if (!(std::abs(a.host()[i] - b.host()[i]) <= 1e30f)) return 1e30f;
                worst = std::max(worst, std::abs(a.host()[i] - b.host()[i]));
                size = std::max(size, std::abs(b.host()[i]));
            }
            return worst / size;
        };
        dlib::resizable_tensor y[3], same_numbers[3], exact(1, rows);
        float kernel = 0;
        for (int p = 0; p < 3; ++p)
        {
            y[p].set_size(1, sizes[p]);
            same_numbers[p].set_size(1, sizes[p]);
            y[p] = 1e30f;
            dlib::tt::gguf_matvec(y[p], x, w[p], f.type, sizes[p], cols, rb, &form);
            dlib::cpu::gguf_matvec_quantized(same_numbers[p], form, w[p], f.type, sizes[p], cols, rb);
            kernel = std::max(kernel, distance(y[p], same_numbers[p]));
        }
        dlib::cpu::gguf_matvec(exact, x, w[0], f.type, rows, cols, rb);
        const float rounding = distance(y[0], exact);
        expect(kernel <= 1e-5f, what + ": the products in whole numbers equal those of the processor");
        expect(rounding <= 0.05f, what + ": the products in whole numbers stay close to those of the floats");

        dlib::resizable_tensor g[2];
        g[0].set_size(1, sizes[0]);
        g[1].set_size(1, sizes[1]);
        dlib::tensor* dests[2] = { &g[0], &g[1] };
        const dlib::tensor* weights[2] = { &w[0], &w[1] };
        const dlib::tensor* biases[2] = { &bias[0], &bias[1] };
        dlib::tt::gguf_matvec_group(dests, x, weights, 2, f.type, sizes, cols, rb, biases, &form);
        float grouped = 0;
        for (int p = 0; p < 2; ++p)
        {
            dlib::resizable_tensor want(same_numbers[p]);
            for (long r = 0; r < sizes[p]; ++r) want.host()[r] += bias[p].host()[r];
            grouped = std::max(grouped, distance(g[p], want));
        }
        expect(grouped <= 1e-5f, what + ": the products in whole numbers of a group with its biases");

        dlib::resizable_tensor gated(1, rows), work(1, rows), want(1, rows);
        dlib::tt::gguf_matvec_swiglu(gated, work, x, w[0], w[2], f.type, rows, cols, rb, &form);
        for (long r = 0; r < rows; ++r)
        {
            const float gate = same_numbers[0].host()[r];
            want.host_write_only()[r] = gate / (1.0f + std::exp(-gate)) * same_numbers[2].host()[r];
        }
        expect(distance(gated, want) <= 1e-5f, what + ": the gated values of the products in whole numbers");
        std::printf("  %-6s %4ldx%-5ld products in whole numbers within %.2g of the processor on the same numbers, "
            "%.2g of the products of the floats\n", f.name, rows, cols, static_cast<double>(std::max(kernel, grouped)),
            static_cast<double>(rounding));
    }

    /*
        The lanes of the kernel of the device for Q4_K and Q6_K (gb::lane_products()), run here one
        after the other: their sums over the 32 lanes of a super-block against the products of the
        values qk_dequantize_row() gives, for 1 to 8 rows of activations.
    */
    template <int N>
    void check_lanes(const format& f, std::mt19937& rng)
    {
        const long cols = 1024;
        const long supers = cols / 256;
        std::vector<uint8_t> row(gb::row_bytes(f.type, cols));
        random_row(f, row.data(), cols, rng);
        std::vector<float> values(static_cast<size_t>(cols)), x(static_cast<size_t>(N * cols));
        qk_dequantize_row(static_cast<dlib::ggml_type>(f.type), row.data(), values.data(), cols);
        random_floats(x.data(), x.size(), 1.0f, rng);
        for (int n = 1; n <= N; ++n)
        {
            float acc[N] = {};
            for (long b = 0; b < supers; ++b)
                for (int lane = 0; lane < 32; ++lane)
                {
                    const uint8_t* p = row.data() + static_cast<size_t>(b) * f.block_bytes;
                    if (f.type == gb::q4_K) gb::lane_products<gb::q4_K, N>(p, x.data() + b * 256, cols, n, lane, acc);
                    else gb::lane_products<gb::q6_K, N>(p, x.data() + b * 256, cols, n, lane, acc);
                }
            for (int t = 0; t < n; ++t)
            {
                double want = 0, size = 0;
                for (long i = 0; i < cols; ++i)
                {
                    want += static_cast<double>(values[static_cast<size_t>(i)]) * x[static_cast<size_t>(t * cols + i)];
                    size += std::fabs(static_cast<double>(values[static_cast<size_t>(i)])
                        * x[static_cast<size_t>(t * cols + i)]);
                }
                expect(std::fabs(acc[t] - want) <= 1e-5 * size + 1e-6, std::string(f.name) + " lanes, row "
                    + std::to_string(t) + " of " + std::to_string(n) + ": " + std::to_string(acc[t]) + " against "
                    + std::to_string(want));
            }
        }
    }

    void check_row_operations(std::mt19937& rng)
    {
        const long rows = 7, width = 96;
        dlib::resizable_tensor x(rows, width), gamma(width), y(rows, width);
        random_floats(x.host_write_only(), x.size(), 3.0f, rng);
        random_floats(gamma.host_write_only(), gamma.size(), 2.0f, rng);
        const float eps = 1e-6f;
        std::vector<float> expected(x.size());
        {
            const float* xp = x.host();
            const float* g = gamma.host();
            for (long r = 0; r < rows; ++r)
            {
                double s = 0;
                for (long i = 0; i < width; ++i) s += static_cast<double>(xp[r * width + i]) * xp[r * width + i];
                const double scale = 1.0 / std::sqrt(s / width + eps);
                for (long i = 0; i < width; ++i)
                    expected[static_cast<size_t>(r * width + i)] = static_cast<float>(xp[r * width + i] * scale * g[i]);
            }
        }
        dlib::tt::rms_norm_rows(y, x, gamma, eps);
        double worst = 0;
        for (size_t i = 0; i < y.size(); ++i)
            worst = std::max<double>(worst,
                std::fabs(y.host()[i] - expected[i]) / std::max(1.0f, std::fabs(expected[i])));
        expect(worst <= 1e-5, "rms_norm_rows (relative error " + std::to_string(worst) + ")");
        // In place.
        dlib::tt::rms_norm_rows(x, x, gamma, eps);
        double worst_in_place = 0;
        for (size_t i = 0; i < x.size(); ++i)
            worst_in_place = std::max<double>(worst_in_place,
                std::fabs(x.host()[i] - expected[i]) / std::max(1.0f, std::fabs(expected[i])));
        expect(worst_in_place <= 1e-5, "rms_norm_rows in place (relative error " + std::to_string(worst_in_place)
            + ")");

        // The residual sum with the normalization, for rows narrower and wider than a block of the kernel.
        double worst_sum = 0;
        for (long wide : { 96L, 256L, 700L })
        {
            const long count = 5;
            dlib::resizable_tensor h(count, wide), addend(count, wide), scale(wide), out(count, wide);
            random_floats(h.host_write_only(), h.size(), 3.0f, rng);
            random_floats(addend.host_write_only(), addend.size(), 3.0f, rng);
            random_floats(scale.host_write_only(), scale.size(), 2.0f, rng);
            std::vector<double> sums(h.size()), normalized(h.size());
            for (long r = 0; r < count; ++r)
            {
                double squares = 0;
                for (long i = 0; i < wide; ++i)
                {
                    const double v = h.host()[r * wide + i] + 0.6 * addend.host()[r * wide + i];
                    sums[static_cast<size_t>(r * wide + i)] = v;
                    squares += v * v;
                }
                const double factor = 1.0 / std::sqrt(squares / wide + eps);
                for (long i = 0; i < wide; ++i)
                    normalized[static_cast<size_t>(r * wide + i)] = sums[static_cast<size_t>(r * wide + i)] * factor
                        * scale.host()[i];
            }
            dlib::tt::add_rms_norm_rows(out, h, addend, 0.6f, scale, eps);
            for (size_t i = 0; i < h.size(); ++i)
            {
                worst_sum = std::max(worst_sum, std::fabs(h.host()[i] - sums[i]) / std::max(1.0, std::fabs(sums[i])));
                worst_sum = std::max(worst_sum, std::fabs(out.host()[i] - normalized[i])
                    / std::max(1.0, std::fabs(normalized[i])));
            }
        }
        expect(worst_sum <= 1e-5, "add_rms_norm_rows (relative error " + std::to_string(worst_sum) + ")");
        std::printf("  add_rms_norm_rows %.2g\n", worst_sum);

        const long n = 4099;
        dlib::resizable_tensor g(n), u(n);
        random_floats(g.host_write_only(), g.size(), 8.0f, rng);
        random_floats(u.host_write_only(), u.size(), 2.0f, rng);
        std::vector<float> want(static_cast<size_t>(n));
        for (long i = 0; i < n; ++i)
        {
            const double a = g.host()[i];
            want[static_cast<size_t>(i)] = static_cast<float>(a / (1.0 + std::exp(-a)) * u.host()[i]);
        }
        dlib::tt::silu_multiply(g, u);
        double worst_silu = 0;
        for (long i = 0; i < n; ++i)
            worst_silu = std::max<double>(worst_silu, std::fabs(g.host()[i] - want[static_cast<size_t>(i)])
                / std::max(1.0f, std::fabs(want[static_cast<size_t>(i)])));
        expect(worst_silu <= 1e-5, "silu_multiply (relative error " + std::to_string(worst_silu) + ")");
        std::printf("  rms_norm_rows %.2g, in place %.2g, silu_multiply %.2g\n", worst, worst_in_place, worst_silu);

        /*
            The biases of the queries, keys and values added to each row of a pass, as the attention
            of the device does: tt::add() with one row added to all, which dlib computes with a
            kernel of its own rather than with cuDNN, whose engines the CUDA engine does not carry.
        */
        const long tokens = 5, dims = 160;
        dlib::resizable_tensor bias(1, dims);
        random_floats(bias.host_write_only(), bias.size(), 1.0f, rng);
        double worst_bias = 0;
        const float betas[] = { 1.0f, 0.0f, 0.5f };
        for (float beta : betas)
        {
            dlib::resizable_tensor q(tokens, dims);
            random_floats(q.host_write_only(), q.size(), 2.0f, rng);
            std::vector<float> sum(q.size());
            for (long t = 0; t < tokens; ++t)
                for (long i = 0; i < dims; ++i)
                    sum[static_cast<size_t>(t * dims + i)] = beta * q.host()[t * dims + i] + 0.75f * bias.host()[i];
            dlib::tt::add(beta, q, 0.75f, bias);
            for (size_t i = 0; i < q.size(); ++i)
                worst_bias = std::max<double>(worst_bias, std::fabs(q.host()[i] - sum[i]));
        }
        expect(worst_bias <= 1e-6, "biases added to each row (error " + std::to_string(worst_bias) + ")");
        std::printf("  biases added to each row %.2g\n", worst_bias);
    }

    void check_rope(std::mt19937& rng)
    {
        const long n = 5, heads = 3, hd = 64, dims = 48;
        double worst = 0;
        for (int neox = 0; neox < 2; ++neox)
        {
            dlib::resizable_tensor rows(n * heads, hd), angles(n, dims);
            random_floats(rows.host_write_only(), rows.size(), 2.0f, rng);
            std::uniform_real_distribution<float> theta(-3.0f, 3.0f);
            float* a = angles.host_write_only();
            for (long t = 0; t < n; ++t)
                for (long i = 0; i < dims / 2; ++i)
                {
                    const float th = theta(rng);
                    a[t * dims + i] = 1.1f * std::cos(th);
                    a[t * dims + dims / 2 + i] = 1.1f * std::sin(th);
                }
            const std::vector<float> before(rows.host(), rows.host() + rows.size());
            dlib::tt::rope_rows(rows, angles, heads, hd, dims, neox != 0);
            const float* got = rows.host();
            for (long t = 0; t < n; ++t)
                for (long h = 0; h < heads; ++h)
                {
                    const float* x = before.data() + (t * heads + h) * hd;
                    const float* y = got + (t * heads + h) * hd;
                    std::vector<double> want(x, x + hd);
                    for (long i = 0; i < dims / 2; ++i)
                    {
                        const long i0 = neox ? i : 2 * i, i1 = neox ? i + dims / 2 : 2 * i + 1;
                        const double c = a[t * dims + i], sn = a[t * dims + dims / 2 + i];
                        want[static_cast<size_t>(i0)] = x[i0] * c - x[i1] * sn;
                        want[static_cast<size_t>(i1)] = x[i0] * sn + x[i1] * c;
                    }
                    for (long i = 0; i < hd; ++i)
                        worst = std::max(worst, std::fabs(y[i] - want[static_cast<size_t>(i)]));
                }
        }
        expect(worst <= 1e-5, "rope_rows (error " + std::to_string(worst) + ")");
        std::printf("  rope_rows %.2g\n", worst);

        // Two sets of rows in one call, the queries and the keys of an attention, against a call each.
        double worst_pair = 0;
        for (int neox = 0; neox < 2; ++neox)
        {
            const long tokens = 37, q_heads = 6, k_heads = 2;
            dlib::resizable_tensor q(tokens * q_heads, hd), k(tokens * k_heads, hd), angles(tokens, dims);
            random_floats(q.host_write_only(), q.size(), 2.0f, rng);
            random_floats(k.host_write_only(), k.size(), 2.0f, rng);
            random_floats(angles.host_write_only(), angles.size(), 1.0f, rng);
            dlib::resizable_tensor q_alone(q), k_alone(k);
            dlib::tt::rope_rows(q_alone, angles, q_heads, hd, dims, neox != 0);
            dlib::tt::rope_rows(k_alone, angles, k_heads, hd, dims, neox != 0);
            dlib::tt::rope_rows(q, q_heads, k, k_heads, angles, hd, dims, neox != 0);
            for (size_t i = 0; i < q.size(); ++i)
                worst_pair = std::max<double>(worst_pair, std::fabs(q.host()[i] - q_alone.host()[i]));
            for (size_t i = 0; i < k.size(); ++i)
                worst_pair = std::max<double>(worst_pair, std::fabs(k.host()[i] - k_alone.host()[i]));
        }
        expect(worst_pair <= 1e-6, "rope_rows of two sets of rows (error " + std::to_string(worst_pair) + ")");
        std::printf("  rope_rows of two sets of rows %.2g\n", worst_pair);
    }

    // Writes the row of keys (kind 0) or of values (1) of a head at row r of a page, as the processor runtime does.
    void host_write_row(uint8_t* page, const dlib::kv_page_layout& L, long kind, long layer, long head, long r,
        const float* x)
    {
        const long hd = L.head_dim;
        uint8_t* slab = page + L.slab_offset(kind, layer, head);
        if (!L.q8)
        {
            qk_float_to_half_row(x, reinterpret_cast<uint16_t*>(slab + static_cast<size_t>(r) * L.data_bytes()), hd);
            return;
        }
        std::vector<float> row(x, x + hd);
        if (kind == 0) qk_rotate_row(row.data(), hd);
        qk_float_to_q8_row(row.data(), reinterpret_cast<int8_t*>(slab + static_cast<size_t>(r) * L.data_bytes()),
            reinterpret_cast<uint16_t*>(slab + static_cast<size_t>(L.block_positions) * L.data_bytes()
                + static_cast<size_t>(r) * L.scale_bytes()), hd);
    }

    // The values of row r of a slab, as floats.
    void host_read_row(const uint8_t* slab, const dlib::kv_page_layout& L, long r, float* x)
    {
        const long hd = L.head_dim;
        if (!L.q8)
        {
            qk_half_to_float_row(reinterpret_cast<const uint16_t*>(slab + static_cast<size_t>(r) * L.data_bytes()), x,
                hd);
            return;
        }
        qk_q8_to_float_row(reinterpret_cast<const int8_t*>(slab + static_cast<size_t>(r) * L.data_bytes()),
            reinterpret_cast<const uint16_t*>(slab + static_cast<size_t>(L.block_positions) * L.data_bytes()
                + static_cast<size_t>(r) * L.scale_bytes()), x, hd);
    }

    void put_integers(dlib::resizable_tensor& t, const std::vector<int32_t>& values)
    {
        t.set_size(static_cast<long long>(values.size()));
        std::memcpy(t.host_write_only(), values.data(), sizeof(int32_t) * values.size());
    }

    /*
        The rows tt::paged_kv_store() writes against those of the processor, byte for byte but
        for the keys of the 8-bit format, whose rotation may round a value to its neighbour: a
        few of their integers may then move by one step.  The other rows of the pages keep their
        bytes, and tt::paged_kv_gather() returns the rows written.
    */
    void check_kv_store(std::mt19937& rng)
    {
        for (int q8 = 0; q8 < 2; ++q8)
            for (long hd : { 32L, 64L, 96L, 128L, 256L })
            {
                dlib::kv_page_layout L;
                L.layers = 3;
                L.heads = 2;
                L.head_dim = hd;
                L.block_positions = 16;
                L.q8 = q8 != 0;
                const long pages = 5, n = 7, layer = 1;
                const size_t bytes = static_cast<size_t>(pages) * L.page_bytes();
                std::vector<uint8_t> before(bytes);
                for (auto& b : before) b = static_cast<uint8_t>(rng() & 0xFF);
                dlib::resizable_tensor p;
                load_weights(p, before);
                dlib::resizable_tensor k(n, L.heads * hd), v(n, L.heads * hd), slots;
                random_floats(k.host_write_only(), k.size(), 3.0f, rng);
                random_floats(v.host_write_only(), v.size(), 3.0f, rng);
                // A few large channels, as in the keys of some models.
                for (long t = 0; t < n; ++t) k.host()[t * L.heads * hd + 5] *= 9.0f;
                std::vector<int32_t> s;
                while (static_cast<long>(s.size()) < n)
                {
                    const int32_t slot = static_cast<int32_t>(rng() % static_cast<uint32_t>(pages * L.block_positions));
                    if (std::find(s.begin(), s.end(), slot) == s.end()) s.push_back(slot);
                }
                put_integers(slots, s);
                dlib::tt::paged_kv_store(p, L, layer, k, v, slots);
                std::vector<uint8_t> want = before;
                for (long t = 0; t < n; ++t)
                    for (long kind = 0; kind < 2; ++kind)
                        for (long h = 0; h < L.heads; ++h)
                            host_write_row(want.data() + static_cast<size_t>(s[t] / L.block_positions) * L.page_bytes(),
                                L, kind, layer, h, s[t] % L.block_positions,
                                (kind == 0 ? k.host() : v.host()) + (t * L.heads + h) * hd);
                const uint8_t* got = reinterpret_cast<const uint8_t*>(p.host());
                long differ = 0, far = 0;
                for (size_t i = 0; i < bytes; ++i)
                {
                    if (got[i] == want[i]) continue;
                    ++differ;
                    // An integer of a rotated key one step away is a rounding of the rotation.
                    const int step = static_cast<int>(static_cast<int8_t>(got[i]))
                        - static_cast<int>(static_cast<int8_t>(want[i]));
                    if (!L.q8 || std::abs(step) != 1) ++far;
                }
                const long values = n * L.heads * hd;
                const char* format = q8 ? "8 bits" : "half precision";
                const std::string what = std::string(format) + ", heads of " + std::to_string(hd);
                expect(far == 0 && differ * 100 <= values, "paged_kv_store, " + what + " (" + std::to_string(differ)
                    + " bytes differ, " + std::to_string(far) + " by more than a step)");

                const size_t gathered_bytes = static_cast<size_t>(n) * 2 * L.layers * L.heads * L.row_bytes();
                dlib::resizable_tensor gathered(static_cast<long long>((gathered_bytes + 3) / 4));
                dlib::tt::paged_kv_gather(gathered, p, L, slots);
                const uint8_t* g = reinterpret_cast<const uint8_t*>(gathered.host());
                got = reinterpret_cast<const uint8_t*>(p.host());
                bool same = true;
                for (long t = 0; t < n; ++t)
                {
                    const uint8_t* page = got + static_cast<size_t>(s[t] / L.block_positions) * L.page_bytes();
                    const size_t r = static_cast<size_t>(s[t] % L.block_positions);
                    for (long kind = 0; kind < 2; ++kind)
                        for (long l = 0; l < L.layers; ++l)
                            for (long h = 0; h < L.heads; ++h)
                            {
                                const uint8_t* slab = page + L.slab_offset(kind, l, h);
                                same = same && std::memcmp(g, slab + r * L.data_bytes(), L.data_bytes()) == 0;
                                g += L.data_bytes();
                                if (!L.q8) continue;
                                same = same && std::memcmp(g, slab + static_cast<size_t>(L.block_positions)
                                    * L.data_bytes() + r * L.scale_bytes(), L.scale_bytes()) == 0;
                                g += L.scale_bytes();
                            }
                }
                expect(same, "paged_kv_gather, " + what);
                std::printf("  paged_kv_store %-14s heads of %3ld: %ld bytes differ by a step of a rotated key\n",
                    format, hd, differ);
            }
    }

    /*
        tt::paged_attention() against the attention in double precision over the same pages:
        tokens at positions 0, 17, 300 and 2999 of sequences whose blocks lie in pages taken in
        a shuffled order, queries scaled, and rotated for the 8-bit keys as the processor rotates
        them.  The long sequence splits the positions among parts on a card.
    */
    void check_attention(std::mt19937& rng)
    {
        struct case_t
        {
            long hd, kv_heads, q_heads;
        };
        const case_t cases[] = { { 32, 2, 4 }, { 64, 1, 6 }, { 96, 2, 2 }, { 128, 2, 8 }, { 256, 1, 3 } };
        const long positions[] = { 0, 17, 300, 2999 };
        const long n = 4;
        for (int q8 = 0; q8 < 2; ++q8)
            for (const case_t& c : cases)
            {
                dlib::kv_page_layout L;
                L.layers = 2;
                L.heads = c.kv_heads;
                L.head_dim = c.hd;
                L.block_positions = 64;
                L.q8 = q8 != 0;
                const long layer = 1, hd = c.hd, width = c.q_heads * c.hd;
                // The pages of each token: its own sequence, its blocks in shuffled pages.
                std::vector<int32_t> tables, tokens;
                long pages = 0;
                for (long t = 0; t < n; ++t)
                {
                    tokens.push_back(static_cast<int32_t>(positions[t]));
                    tokens.push_back(static_cast<int32_t>(tables.size()));
                    for (long b = 0; b <= positions[t] / L.block_positions; ++b)
                        tables.push_back(static_cast<int32_t>(pages++));
                }
                std::vector<int32_t> order(static_cast<size_t>(pages));
                for (long i = 0; i < pages; ++i) order[static_cast<size_t>(i)] = static_cast<int32_t>(i);
                std::shuffle(order.begin(), order.end(), rng);
                for (auto& e : tables) e = order[static_cast<size_t>(e)];
                std::vector<uint8_t> bytes(static_cast<size_t>(pages) * L.page_bytes());
                // The slab of kind of position j of token t.
                auto slab = [&](long t, long j, long kind, long g) {
                    const size_t page = static_cast<size_t>(tables[static_cast<size_t>(tokens[2 * t + 1]
                        + j / L.block_positions)]);
                    return bytes.data() + page * L.page_bytes() + L.slab_offset(kind, layer, g);
                };
                std::vector<float> row(static_cast<size_t>(hd));
                for (long t = 0; t < n; ++t)
                    for (long j = 0; j <= positions[t]; ++j)
                        for (long kind = 0; kind < 2; ++kind)
                            for (long h = 0; h < L.heads; ++h)
                            {
                                random_floats(row.data(), row.size(), 2.0f, rng);
                                if (kind == 0) row[3] *= 8.0f;
                                host_write_row(slab(t, j, kind, h) - L.slab_offset(kind, layer, h), L, kind, layer, h,
                                    j % L.block_positions, row.data());
                            }
                dlib::resizable_tensor p, tk, tb, q(n, width), out(n, width);
                load_weights(p, bytes);
                put_integers(tk, tokens);
                put_integers(tb, tables);
                random_floats(q.host_write_only(), q.size(), 1.0f, rng);
                const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
                dlib::tt::paged_attention(out, q, c.q_heads, scale, p, L, layer, tk, tb, 3000);
                const float* got = out.host();
                const long rep = c.q_heads / c.kv_heads;
                double worst = 0;
                std::vector<float> k(static_cast<size_t>(hd)), val(static_cast<size_t>(hd));
                std::vector<float> qr(static_cast<size_t>(hd));
                for (long t = 0; t < n; ++t)
                    for (long h = 0; h < c.q_heads; ++h)
                    {
                        const long g = h / rep;
                        const float* src = q.host() + t * width + h * hd;
                        for (long i = 0; i < hd; ++i) qr[static_cast<size_t>(i)] = src[i] * scale;
                        if (L.q8) qk_rotate_row(qr.data(), hd);
                        const long P = positions[t] + 1;
                        std::vector<double> a(static_cast<size_t>(P));
                        double mx = -1e300;
                        for (long j = 0; j < P; ++j)
                        {
                            host_read_row(slab(t, j, 0, g), L, j % L.block_positions, k.data());
                            double d = 0;
                            for (long i = 0; i < hd; ++i)
                                d += static_cast<double>(qr[static_cast<size_t>(i)]) * k[static_cast<size_t>(i)];
                            a[static_cast<size_t>(j)] = d;
                            mx = std::max(mx, d);
                        }
                        double sum = 0;
                        for (auto& x : a) sum += (x = std::exp(x - mx));
                        std::vector<double> want(static_cast<size_t>(hd), 0.0);
                        for (long j = 0; j < P; ++j)
                        {
                            host_read_row(slab(t, j, 1, g), L, j % L.block_positions, val.data());
                            const double w = a[static_cast<size_t>(j)] / sum;
                            for (size_t i = 0; i < want.size(); ++i) want[i] += w * val[i];
                        }
                        const float* o = got + t * width + h * hd;
                        for (long i = 0; i < hd; ++i)
                            worst = std::max(worst, std::fabs(o[i] - want[static_cast<size_t>(i)]));
                    }
                const char* format = q8 ? "8 bits" : "half precision";
                const std::string what = std::string(format) + ", heads of " + std::to_string(hd) + ", "
                    + std::to_string(c.q_heads) + "/" + std::to_string(c.kv_heads);
                expect(worst <= 2e-5, "paged_attention, " + what + " (error " + std::to_string(worst) + ")");
                std::printf("  paged_attention %-14s heads of %3ld, %ld/%ld: error %.2g\n", format, hd, c.q_heads,
                    c.kv_heads, worst);
            }
    }

    /*
        tt::paged_attention_rows() for the consecutive tokens of one sequence against
        tt::paged_attention(), which attends the same tokens one by one: keys and values in half
        precision and in 8 bits, several query heads per key/value head, tokens from the start of
        the sequence and from further on, over blocks in shuffled pages that other entries of
        the table precede, in one run of the tokens and in runs of seven.
    */
    void check_long_attention(std::mt19937& rng)
    {
        struct case_t
        {
            long hd, kv_heads, q_heads;
        };
        const case_t cases[] = { { 32, 2, 4 }, { 64, 1, 6 }, { 128, 2, 8 } };
        const long n = 40;
        for (int q8 = 0; q8 < 2; ++q8)
            for (const case_t& c : cases)
                for (long first_position : { 0L, 300L })
                {
                    dlib::kv_page_layout L;
                    L.layers = 2;
                    L.heads = c.kv_heads;
                    L.head_dim = c.hd;
                    L.block_positions = 64;
                    L.q8 = q8 != 0;
                    const long layer = 1, hd = c.hd, width = c.q_heads * hd, span = first_position + n;
                    const long blocks = (span + L.block_positions - 1) / L.block_positions;
                    const long first_entry = 3;
                    std::vector<int32_t> tables(static_cast<size_t>(first_entry), 0);
                    std::vector<int32_t> order(static_cast<size_t>(blocks));
                    for (long i = 0; i < blocks; ++i) order[static_cast<size_t>(i)] = static_cast<int32_t>(i);
                    std::shuffle(order.begin(), order.end(), rng);
                    tables.insert(tables.end(), order.begin(), order.end());
                    std::vector<uint8_t> bytes(static_cast<size_t>(blocks) * L.page_bytes());
                    std::vector<float> row(static_cast<size_t>(hd));
                    for (long j = 0; j < span; ++j)
                        for (long kind = 0; kind < 2; ++kind)
                            for (long h = 0; h < L.heads; ++h)
                            {
                                random_floats(row.data(), row.size(), 2.0f, rng);
                                if (kind == 0) row[3] *= 8.0f;
                                host_write_row(bytes.data() + static_cast<size_t>(order[static_cast<size_t>(
                                    j / L.block_positions)]) * L.page_bytes(), L, kind, layer, h, j % L.block_positions,
                                    row.data());
                            }
                    std::vector<int32_t> tokens;
                    for (long t = 0; t < n; ++t)
                    {
                        tokens.push_back(static_cast<int32_t>(first_position + t));
                        tokens.push_back(static_cast<int32_t>(first_entry));
                    }
                    dlib::resizable_tensor p, tk, tb, q(n, width), one_by_one(n, width), together(n, width);
                    load_weights(p, bytes);
                    put_integers(tk, tokens);
                    put_integers(tb, tables);
                    random_floats(q.host_write_only(), q.size(), 1.0f, rng);
                    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
                    dlib::tt::paged_attention(one_by_one, q, c.q_heads, scale, p, L, layer, tk, tb, span);
                    double worst = 0;
                    for (long run : { n, 7L })
                    {
                        dlib::resizable_tensor work;
                        work.set_size(static_cast<long long>(dlib::tt::paged_attention_rows_scratch(n, c.q_heads, L,
                            first_position, run)));
                        together = 1e30f;
                        dlib::tt::paged_attention_rows(together, q, c.q_heads, scale, p, L, layer, tb, first_entry,
                            first_position, work);
                        for (size_t i = 0; i < together.size(); ++i)
                            worst = std::max<double>(worst, std::fabs(together.host()[i] - one_by_one.host()[i]));
                    }
                    const char* format = q8 ? "8 bits" : "half precision";
                    expect(worst <= 5e-5, std::string("paged_attention_rows, ") + format + ", heads of "
                        + std::to_string(hd) + ", from position " + std::to_string(first_position) + " (error "
                        + std::to_string(worst) + ")");
                    std::printf("  paged_attention_rows %-14s heads of %3ld, %ld/%ld, from position %3ld: error %.2g\n",
                        format, hd, c.q_heads, c.kv_heads, first_position, worst);
                }
    }

    /*
        The attention of one generated token over 4,096 positions with the heads of a model of 4
        billion parameters (32 query heads, 8 key/value heads of 128 values), in half precision
        and in 8 bits: the time of a layer, and the rate at which it reads the keys and values.
    */
    void measure_attention(std::mt19937& rng)
    {
#ifdef DLIB_USE_CUDA
        const long positions = 4096;
        const int repeats = 50;
#else
        const long positions = 512;
        const int repeats = 1;
#endif
        for (int q8 = 0; q8 < 2; ++q8)
        {
            dlib::kv_page_layout L;
            L.layers = 1;
            L.heads = 8;
            L.head_dim = 128;
            L.block_positions = 256;
            L.q8 = q8 != 0;
            const long pages = positions / L.block_positions;
            std::vector<uint8_t> bytes(static_cast<size_t>(pages) * L.page_bytes());
            for (auto& b : bytes) b = static_cast<uint8_t>(rng() & 0x3F);
            dlib::resizable_tensor p, tk, tb, q(1, 32 * 128), out(1, 32 * 128);
            load_weights(p, bytes);
            std::vector<int32_t> tables;
            for (long i = 0; i < pages; ++i) tables.push_back(static_cast<int32_t>(i));
            put_integers(tk, { static_cast<int32_t>(positions - 1), 0 });
            put_integers(tb, tables);
            random_floats(q.host_write_only(), q.size(), 1.0f, rng);
            dlib::tt::paged_attention(out, q, 32, 0.088f, p, L, 0, tk, tb, positions);
            out.host();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < repeats; ++i) dlib::tt::paged_attention(out, q, 32, 0.088f, p, L, 0, tk, tb, positions);
            out.host();
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()
                / repeats;
            std::printf("  attention of a token over %ld positions, %s: %8.1f us per layer, %7.1f GB/s of keys and "
                "values\n", positions, q8 ? "8 bits" : "half precision", seconds * 1e6,
                static_cast<double>(bytes.size()) / seconds / 1e9);
        }
    }

    /*
        The operations of the mixtures of experts of the hybrid decoders: the routes of tokens
        over 8 to 1,000 experts against a sort of their ranked scores, with experts of equal
        rank; the products through picked matrices, for every format, with matrices whose rows
        fill their blocks of warps or not, activations on 16 bytes or one float further, one
        row of activations for several matrices and one row each; the squares and the weighted
        sums.
    */
    void check_experts(std::mt19937& rng)
    {
        const long routes[4][3] = { { 1, 8, 2 }, { 3, 256, 6 }, { 5, 1000, 64 }, { 2, 300, 1 } };
        for (const auto& c : routes)
        {
            const long n = c[0], experts = c[1], top_k = c[2];
            dlib::resizable_tensor logits(n, experts), bias(1, experts), picks(n, top_k), weights(n, top_k);
            random_floats(logits.host_write_only(), logits.size(), 4.0f, rng);
            random_floats(bias.host_write_only(), bias.size(), 0.1f, rng);
            // The second half of the experts of the first token share one rank.
            for (long e = experts / 2; e < experts; ++e)
            {
                logits.host()[e] = 2.5f;
                bias.host()[e] = 0.0f;
            }
            for (int normalize = 0; normalize < 2; ++normalize)
            {
                dlib::tt::expert_routes(picks, weights, logits, bias, top_k, normalize != 0, 2.45f);
                bool same = true;
                double worst = 0;
                for (long t = 0; t < n; ++t)
                {
                    std::vector<float> score(static_cast<size_t>(experts)), ranked(static_cast<size_t>(experts));
                    std::vector<long> order(static_cast<size_t>(experts));
                    for (long e = 0; e < experts; ++e)
                    {
                        const size_t at = static_cast<size_t>(e);
                        score[at] = static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(
                            logits.host()[t * experts + e]))));
                        ranked[at] = score[at] + bias.host()[e];
                        order[at] = e;
                    }
                    std::stable_sort(order.begin(), order.end(), [&](long a, long b) {
                        return ranked[static_cast<size_t>(a)] > ranked[static_cast<size_t>(b)];
                    });
                    float selected = 0;
                    for (long k = 0; k < top_k; ++k)
                        selected += score[static_cast<size_t>(order[static_cast<size_t>(k)])];
                    for (long k = 0; k < top_k; ++k)
                    {
                        int32_t pick;
                        std::memcpy(&pick, picks.host() + t * top_k + k, sizeof(pick));
                        const long expert = order[static_cast<size_t>(k)];
                        // Scores the device and the processor round apart may exchange two neighbours.
                        if (pick != expert && !(pick >= 0 && pick < experts
                            && std::fabs(ranked[static_cast<size_t>(pick)] - ranked[static_cast<size_t>(expert)])
                                < 1e-6f))
                            same = false;
                        if (pick < 0 || pick >= experts) continue;
                        float want = score[static_cast<size_t>(pick)];
                        if (normalize) want /= selected + 1e-20f;
                        worst = std::max<double>(worst, std::fabs(weights.host()[t * top_k + k] - want * 2.45f));
                    }
                }
                expect(same, "experts of " + std::to_string(experts) + ", " + std::to_string(top_k) + " a token");
                expect(worst <= 1e-5, "weights of the experts (error " + std::to_string(worst) + ")");
            }
        }

        double worst = 0;
        for (const format& f : formats())
        {
            const bool blocks_of_256 = f.block_values == 256;
            for (int shape = 0; shape < 2; ++shape)
            {
                const long cols = blocks_of_256 ? (shape ? 1536 : 256) : (shape ? 1120 : 32);
                const long rows = shape ? 21 : 16, matrices = 9;
                const size_t rb = gb::row_bytes(f.type, cols);
                std::vector<uint8_t> bytes(static_cast<size_t>(rows * matrices) * rb);
                for (long r = 0; r < rows * matrices; ++r)
                    random_row(f, bytes.data() + static_cast<size_t>(r) * rb, cols, rng);
                dlib::resizable_tensor w;
                load_weights(w, bytes);
                std::vector<float> ref(static_cast<size_t>(rows * matrices * cols));
                for (long r = 0; r < rows * matrices; ++r)
                    qk_dequantize_row(static_cast<dlib::ggml_type>(f.type), bytes.data() + static_cast<size_t>(r) * rb,
                        ref.data() + r * cols, cols);
                for (long per_row : { 1L, 4L })
                {
                    std::vector<int32_t> chosen(12);
                    for (auto& e : chosen) e = static_cast<int32_t>(rng() % static_cast<unsigned>(matrices));
                    const long p = static_cast<long>(chosen.size());
                    dlib::resizable_tensor picks, y(p, rows);
                    put_integers(picks, chosen);
                    for (int shift = 0; shift < 2; ++shift)
                    {
                        dlib::resizable_tensor x((p / per_row) * cols + shift);
                        random_floats(x.host_write_only(), x.size(), 1.0f, rng);
                        dlib::alias_tensor xa(p / per_row, cols);
                        const dlib::alias_tensor_instance xs = xa(x, static_cast<size_t>(shift));
                        dlib::tt::gguf_matvec_picked(y, xs, w, f.type, rows, cols, rb, picks, per_row);
                        const float* got = y.host();
                        const float* xp = x.host() + shift;
                        for (long j = 0; j < p; ++j)
                            for (long r = 0; r < rows; ++r)
                            {
                                const float* row = ref.data() + (chosen[static_cast<size_t>(j)] * rows + r) * cols;
                                double sum = 0, magnitude = 0;
                                for (long i = 0; i < cols; ++i)
                                {
                                    const double term = static_cast<double>(row[i]) * xp[(j / per_row) * cols + i];
                                    sum += term;
                                    magnitude += std::fabs(term);
                                }
                                worst = std::max(worst, std::fabs(got[j * rows + r] - sum) / (magnitude + 1e-6));
                            }
                    }
                }
            }
        }
        expect(worst <= 2e-5, "products through picked matrices (relative error " + std::to_string(worst) + ")");

        dlib::resizable_tensor x(5, 333), start;
        random_floats(x.host_write_only(), x.size(), 3.0f, rng);
        start = x;
        dlib::tt::squared_relu(x);
        double worst_square = 0;
        for (size_t i = 0; i < x.size(); ++i)
        {
            const float r = std::max(start.host()[i], 0.0f);
            worst_square = std::max<double>(worst_square, std::fabs(x.host()[i] - r * r));
        }
        expect(worst_square <= 1e-6, "squared_relu (error " + std::to_string(worst_square) + ")");
        const long n = 5, per_row = 6, width = 384;
        dlib::resizable_tensor src(n * per_row, width), weights(n, per_row), mixed(n, width);
        random_floats(src.host_write_only(), src.size(), 2.0f, rng);
        random_floats(weights.host_write_only(), weights.size(), 1.0f, rng);
        dlib::tt::mix_rows(mixed, src, weights, per_row);
        double worst_mix = 0;
        for (long t = 0; t < n; ++t)
            for (long i = 0; i < width; ++i)
            {
                double sum = 0;
                for (long j = 0; j < per_row; ++j)
                    sum += static_cast<double>(weights.host()[t * per_row + j])
                        * src.host()[(t * per_row + j) * width + i];
                worst_mix = std::max(worst_mix, std::fabs(mixed.host()[t * width + i] - sum));
            }
        expect(worst_mix <= 1e-5, "mix_rows (error " + std::to_string(worst_mix) + ")");
        std::printf("  experts: products through picked matrices within %.2g of their magnitude, squares %.2g, "
            "weighted sums %.2g\n", worst, worst_square, worst_mix);
    }

    // The tensors of a Mamba-3 layer of H heads of P channels, states of N values, R inputs and S turned pairs.
    struct mamba_layer
    {
        long H, P, N, R, S;
        dlib::resizable_tensor norms, bias, misc, mxz, mo;

        mamba_layer(long h, long p, long n, long r, long s, std::mt19937& rng) : H(h), P(p), N(n), R(r), S(s)
        {
            norms.set_size(1, 2 * N);
            bias.set_size(1, H * 2 * R * N);
            misc.set_size(1, 2 * H);
            mxz.set_size(1, H * 2 * R * P);
            mo.set_size(1, H * R * P);
            std::normal_distribution<float> g(0.0f, 1.0f);
            for (float& v : norms) v = 1 + 0.2f * g(rng);
            for (float& v : bias) v = 1 + 0.3f * g(rng);
            for (float& v : misc) v = 0.5f * g(rng);
            for (float& v : mxz) v = 0.7f + 0.3f * g(rng);
            for (float& v : mo) v = 0.5f + 0.2f * g(rng);
        }

        long state_floats() const { return H * S + H * P * N + H * R * N + H * P; }
    };

    /*
        tt::mamba3_step() and tt::geodesic_update() against the processor code of dlib over the
        tokens of a sequence, with a small geometry and with that of the layers of Olala 1.0 mini
        (48 heads of 64 channels, states of 128 values, 4 inputs and 32 turned pairs).
    */
    void check_mamba(std::mt19937& rng)
    {
        std::normal_distribution<float> g(0.0f, 1.0f);
        const long geometries[2][5] = { { 3, 5, 8, 2, 2 }, { 48, 64, 128, 4, 32 } };
        double worst_out = 0, worst_state = 0;
        for (const auto& c : geometries)
        {
            mamba_layer L(c[0], c[1], c[2], c[3], c[4], rng);
            dlib::resizable_tensor s1(1, L.state_floats()), s2;
            s1 = 0;
            s2 = s1;
            dlib::resizable_tensor o1(1, L.H * L.P), o2(1, L.H * L.P), in(1, L.H * (2 * L.P + 3));
            dlib::resizable_tensor dyn(1, 2 * L.R * L.N + L.S);
            for (int t = 0; t < 6; ++t)
            {
                for (float& v : in) v = g(rng);
                for (float& v : dyn) v = 1.5f * g(rng);
                dlib::cpu::mamba3_step(o1, s1, in, dyn, L.norms, L.bias, L.misc, L.mxz, L.mo, 1e-6f);
                dlib::tt::mamba3_step(o2, s2, in, dyn, L.norms, L.bias, L.misc, L.mxz, L.mo, 1e-6f);
                double scale_out = 1, scale_state = 1;
                for (size_t i = 0; i < o1.size(); ++i) scale_out = std::max<double>(scale_out, std::fabs(o1.host()[i]));
                for (size_t i = 0; i < s1.size(); ++i)
                    scale_state = std::max<double>(scale_state, std::fabs(s1.host()[i]));
                for (size_t i = 0; i < o1.size(); ++i)
                    worst_out = std::max(worst_out, std::fabs(o1.host()[i] - o2.host()[i]) / scale_out);
                for (size_t i = 0; i < s1.size(); ++i)
                    worst_state = std::max(worst_state, std::fabs(s1.host()[i] - s2.host()[i]) / scale_state);
            }
            // Then several tokens in one call, as the tokens of a prompt.
            const long T = 5;
            dlib::resizable_tensor many_in(T, L.H * (2 * L.P + 3)), many_dyn(T, 2 * L.R * L.N + L.S);
            dlib::resizable_tensor m1(T, L.H * L.P), m2(T, L.H * L.P);
            for (float& v : many_in) v = g(rng);
            for (float& v : many_dyn) v = 1.5f * g(rng);
            dlib::cpu::mamba3_step(m1, s1, many_in, many_dyn, L.norms, L.bias, L.misc, L.mxz, L.mo, 1e-6f);
            dlib::tt::mamba3_step(m2, s2, many_in, many_dyn, L.norms, L.bias, L.misc, L.mxz, L.mo, 1e-6f);
            double scale_out = 1, scale_state = 1;
            for (size_t i = 0; i < m1.size(); ++i) scale_out = std::max<double>(scale_out, std::fabs(m1.host()[i]));
            for (size_t i = 0; i < s1.size(); ++i) scale_state = std::max<double>(scale_state, std::fabs(s1.host()[i]));
            for (size_t i = 0; i < m1.size(); ++i)
                worst_out = std::max(worst_out, std::fabs(m1.host()[i] - m2.host()[i]) / scale_out);
            for (size_t i = 0; i < s1.size(); ++i)
                worst_state = std::max(worst_state, std::fabs(s1.host()[i] - s2.host()[i]) / scale_state);
        }
        expect(worst_out <= 1e-3 && worst_state <= 1e-3, "mamba3_step against the processor (outputs "
            + std::to_string(worst_out) + ", states " + std::to_string(worst_state) + ")");
        dlib::resizable_tensor x(3, 1, 1, 1536), y, turn(3, 1, 1, 1536);
        for (float& v : x) v = g(rng);
        for (float& v : turn) v = 3 * g(rng);
        y = x;
        dlib::cpu::geodesic_update(x, turn, 1.2f, 0.01f, 2);
        dlib::tt::geodesic_update(y, turn, 1.2f, 0.01f, 2);
        double worst_turn = 0;
        for (size_t i = 0; i < x.size(); ++i)
            worst_turn = std::max<double>(worst_turn, std::fabs(x.host()[i] - y.host()[i]));
        expect(worst_turn <= 1e-5, "geodesic_update against the processor (error " + std::to_string(worst_turn) + ")");
        std::printf("  mamba3_step within %.2g of the processor, its states %.2g, geodesic_update %.2g\n", worst_out,
            worst_state, worst_turn);
    }

    // The largest difference between two tensors, against the largest value of the first, at least 1.
    double relative_gap(const dlib::tensor& a, const dlib::tensor& b)
    {
        double scale = 1, worst = 0;
        for (size_t i = 0; i < a.size(); ++i) scale = std::max<double>(scale, std::fabs(a.host()[i]));
        for (size_t i = 0; i < a.size(); ++i) worst = std::max<double>(worst, std::fabs(a.host()[i] - b.host()[i]));
        return worst / scale;
    }

    void fill_normal(dlib::tensor& t, std::mt19937& rng, float scale)
    {
        std::normal_distribution<float> g(0.0f, scale);
        for (float& v : t) v = g(rng);
    }

    // Decays between exp(-0.6) and exp(-0.05), strengths between 0.1 and 0.9.
    void fill_delta_gates(dlib::tensor& gates, long heads, std::mt19937& rng)
    {
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        const size_t rows = gates.size() / static_cast<size_t>(2 * heads);
        float* p = gates.host();
        for (size_t r = 0; r < rows; ++r)
            for (long h = 0; h < heads; ++h)
            {
                p[r * 2 * heads + h] = -0.05f - 0.55f * u(rng);
                p[r * 2 * heads + heads + h] = 0.1f + 0.8f * u(rng);
            }
    }

    /*
        The operations of the gated delta networks and of the hyper-connections of the qwen4
        family against the processor code of dlib, then the time of the recurrence.
    */
    void check_delta_networks(std::mt19937& rng)
    {
        double worst = 0;
        auto note = [&](double gap, double bound, const std::string& what) {
            expect(gap <= bound, what + " against the processor (" + std::to_string(gap) + ")");
            worst = std::max(worst, gap);
        };
        // The geometry of Qwen 4 35B: token by token from a state, then a prompt with its checkpoints.
        const long Hk = 16, Dk = 128, Hv = 32, Dv = 128, W = 2 * Hk * Dk + Hv * Dv;
        const float scale = 1.0f / std::sqrt(static_cast<float>(Dk));
        dlib::resizable_tensor s1(1, Hv, Dk, Dv), s2, o1, o2, c1, c2;
        fill_normal(s1, rng, 0.05f);
        s2 = s1;
        for (int t = 0; t < 3; ++t)
        {
            dlib::resizable_tensor qkv(1, 1, 1, W), gates(1, 1, 1, 2 * Hv);
            fill_normal(qkv, rng, 1.0f);
            fill_delta_gates(gates, Hv, rng);
            dlib::cpu::gated_delta_rule(o1, s1, c1, qkv, gates, Hk, Dk, Hv, scale, true, 0);
            dlib::tt::gated_delta_rule(o2, s2, c2, qkv, gates, Hk, Dk, Hv, scale, true, 0);
            note(relative_gap(o1, o2), 1e-4, "gated_delta_rule of one token");
            note(relative_gap(s1, s2), 1e-4, "the state of gated_delta_rule");
        }
        {
            const long T = 40, chunk = 16;
            dlib::resizable_tensor qkv(1, 1, T, W), gates(1, 1, T, 2 * Hv), none;
            fill_normal(qkv, rng, 1.0f);
            fill_delta_gates(gates, Hv, rng);
            dlib::cpu::gated_delta_rule(o1, none, c1, qkv, gates, Hk, Dk, Hv, scale, true, chunk);
            dlib::tt::gated_delta_rule(o2, none, c2, qkv, gates, Hk, Dk, Hv, scale, true, chunk);
            note(relative_gap(o1, o2), 1e-4, "gated_delta_rule of a prompt");
            note(relative_gap(c1, c2), 1e-4, "the checkpoints of gated_delta_rule");
        }
        // The gradient, with a smaller geometry and columns that do not fill the warps.
        {
            const long gHk = 2, gDk = 40, gHv = 4, gDv = 37, gW = 2 * gHk * gDk + gHv * gDv, T = 21, chunk = 8;
            dlib::resizable_tensor qkv(2, 1, T, gW), gates(2, 1, T, 2 * gHv), none, out, ckpt, gi, q1, q2, g1, g2;
            fill_normal(qkv, rng, 1.0f);
            fill_delta_gates(gates, gHv, rng);
            dlib::cpu::gated_delta_rule(out, none, ckpt, qkv, gates, gHk, gDk, gHv, 0.3f, true, chunk);
            gi.copy_size(out);
            fill_normal(gi, rng, 1.0f);
            q1.copy_size(qkv);
            q2.copy_size(qkv);
            g1.copy_size(gates);
            g2.copy_size(gates);
            dlib::cpu::gated_delta_rule_gradient(q1, g1, gi, qkv, gates, ckpt, gHk, gDk, gHv, 0.3f, true, chunk);
            dlib::tt::gated_delta_rule_gradient(q2, g2, gi, qkv, gates, ckpt, gHk, gDk, gHv, 0.3f, true, chunk);
            note(relative_gap(q1, q2), 1e-3, "gated_delta_rule_gradient of qkv");
            note(relative_gap(g1, g2), 1e-3, "gated_delta_rule_gradient of the gates");
        }
        // The short convolutions, with the dilation of the per-layer embeddings too.
        for (long dilation : { 1L, 3L })
        {
            const long C = 1027, T = 9, K = 4;
            dlib::resizable_tensor x(2, 1, T, C), w(1, 1, C, K), hist(2, 1, (K - 1) * dilation, C), y1, y2;
            dlib::resizable_tensor gi(2, 1, T, C);
            dlib::resizable_tensor xg1(2, 1, T, C), xg2(2, 1, T, C), wg1(1, 1, C, K), wg2(1, 1, C, K);
            fill_normal(x, rng, 1.0f);
            fill_normal(w, rng, 0.5f);
            fill_normal(hist, rng, 1.0f);
            fill_normal(gi, rng, 1.0f);
            dlib::cpu::causal_conv1d(y1, x, w, dilation, true, hist);
            dlib::tt::causal_conv1d(y2, x, w, dilation, true, hist);
            note(relative_gap(y1, y2), 1e-5, "causal_conv1d");
            xg1 = 0;
            xg2 = 0;
            dlib::cpu::causal_conv1d_gradient(xg1, wg1, gi, x, w, dilation, true, hist);
            dlib::tt::causal_conv1d_gradient(xg2, wg2, gi, x, w, dilation, true, hist);
            note(relative_gap(xg1, xg2), 1e-4, "causal_conv1d_gradient of the input");
            note(relative_gap(wg1, wg2), 1e-4, "causal_conv1d_gradient of the taps");
        }
        // The gates of the recurrence, the mix and the injection of the streams.
        {
            const long H = 32, S = 4, D = 2048;
            dlib::resizable_tensor raw(3, 1, 5, 2 * H), A(H), dt(H), r1, r2, gi, rg1, rg2;
            dlib::resizable_tensor ag1(H), ag2(H), bg1(H), bg2(H);
            fill_normal(raw, rng, 2.0f);
            fill_normal(A, rng, 1.0f);
            fill_normal(dt, rng, 1.0f);
            r1.copy_size(raw);
            r2.copy_size(raw);
            dlib::cpu::delta_rule_gates(r1, raw, A, dt);
            dlib::tt::delta_rule_gates(r2, raw, A, dt);
            note(relative_gap(r1, r2), 1e-5, "delta_rule_gates");
            gi.copy_size(raw);
            fill_normal(gi, rng, 1.0f);
            rg1.copy_size(raw);
            rg2.copy_size(raw);
            dlib::cpu::delta_rule_gates_gradient(rg1, ag1, bg1, gi, raw, A, dt);
            dlib::tt::delta_rule_gates_gradient(rg2, ag2, bg2, gi, raw, A, dt);
            note(std::max({ relative_gap(rg1, rg2), relative_gap(ag1, ag2), relative_gap(bg1, bg2) }), 1e-4,
                "delta_rule_gates_gradient");
            dlib::resizable_tensor x(1, 1, 7, S * D), w(1, 1, 7, S * D), m1(1, 1, 7, D), m2(1, 1, 7, D), mg(1, 1, 7, D);
            dlib::resizable_tensor xg1, xg2, wg1, wg2, inj(1, 1, 7, S), i1, i2, ig(1, 1, 7, S * D), yg1(1, 1, 7, D),
                yg2(1, 1, 7, D), jg1, jg2;
            fill_normal(x, rng, 1.0f);
            fill_normal(w, rng, 1.0f);
            fill_normal(mg, rng, 1.0f);
            fill_normal(inj, rng, 1.0f);
            fill_normal(ig, rng, 1.0f);
            dlib::cpu::hyper_mix(m1, x, w, S);
            dlib::tt::hyper_mix(m2, x, w, S);
            note(relative_gap(m1, m2), 1e-5, "hyper_mix");
            xg1.copy_size(x);
            xg2.copy_size(x);
            wg1.copy_size(x);
            wg2.copy_size(x);
            dlib::cpu::hyper_mix_gradient(xg1, wg1, mg, x, w, S);
            dlib::tt::hyper_mix_gradient(xg2, wg2, mg, x, w, S);
            note(std::max(relative_gap(xg1, xg2), relative_gap(wg1, wg2)), 1e-5, "hyper_mix_gradient");
            i1.copy_size(x);
            i2.copy_size(x);
            dlib::cpu::hyper_inject(i1, x, mg, inj);
            dlib::tt::hyper_inject(i2, x, mg, inj);
            note(relative_gap(i1, i2), 1e-5, "hyper_inject");
            yg1 = 0;
            yg2 = 0;
            jg1.copy_size(inj);
            jg2.copy_size(inj);
            dlib::cpu::hyper_inject_gradient(yg1, jg1, ig, mg, inj);
            dlib::tt::hyper_inject_gradient(yg2, jg2, ig, mg, inj);
            note(std::max(relative_gap(yg1, yg2), relative_gap(jg1, jg2)), 1e-4, "hyper_inject_gradient");
        }
        std::printf("  the operations of the qwen4 layers within %.2g of the processor\n", worst);

        // The recurrence of one generated token over the 32 heads, then of a prompt of 512 tokens.
        dlib::resizable_tensor qkv1(1, 1, 1, W), gates1(1, 1, 1, 2 * Hv), qkv512(1, 1, 512, W),
            gates512(1, 1, 512, 2 * Hv), out, none, kept;
        fill_normal(qkv1, rng, 1.0f);
        fill_delta_gates(gates1, Hv, rng);
        fill_normal(qkv512, rng, 1.0f);
        fill_delta_gates(gates512, Hv, rng);
        auto time_of = [&](const std::function<void()>& run, int repeats) {
            run();
            wait_device();
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < repeats; ++i) run();
            wait_device();
            const auto spent = std::chrono::steady_clock::now() - start;
            return std::chrono::duration<double, std::milli>(spent).count() / repeats;
        };
        const double one = time_of([&]() {
            dlib::tt::gated_delta_rule(out, s2, kept, qkv1, gates1, Hk, Dk, Hv, scale, true, 0); }, 50);
        const double prompt = time_of([&]() {
            dlib::tt::gated_delta_rule(out, none, kept, qkv512, gates512, Hk, Dk, Hv, scale, true, 0); }, 3);
        std::printf("  gated_delta_rule of Qwen 4 35B: %.3f ms for a generated token, %.2f ms for 512 tokens\n", one,
            prompt);
    }

    /*
        The products of one generated token, and of the eight tokens of a pass that checks a
        draft, with the matrices of a layer of a model of 2 billion parameters in Q4_K and Q6_K,
        and with its output matrix: the time of each and the rate at which they read the
        weights.
    */
    void measure(std::mt19937& rng)
    {
        struct shape
        {
            const char* name;
            int type;
            long rows, cols;
        };
        const shape shapes[] = {
            { "attn_q   Q4_K", gb::q4_K, 2048, 2048 },
            { "ffn_up   Q4_K", gb::q4_K, 6144, 2048 },
            { "ffn_down Q6_K", gb::q6_K, 2048, 6144 },
            { "attn_q   Q8_0", gb::q8_0, 1536, 1536 },
            { "ffn_up   Q8_0", gb::q8_0, 8960, 1536 },
            { "ffn_down Q8_0", gb::q8_0, 1536, 8960 },
            { "output   Q6_K", gb::q6_K, 151936, 2048 }
        };
#ifdef DLIB_USE_CUDA
        const int repeats = 50;
#else
        const int repeats = 1;
#endif
        for (const shape& s : shapes)
        {
#ifndef DLIB_USE_CUDA
            if (s.rows > 10000) continue;
#endif
            const format* f = nullptr;
            for (const format& c : formats())
                if (c.type == s.type) f = &c;
            const size_t rb = gb::row_bytes(s.type, s.cols);
            std::vector<uint8_t> bytes(static_cast<size_t>(s.rows) * rb);
            for (long r = 0; r < s.rows; ++r) random_row(*f, bytes.data() + static_cast<size_t>(r) * rb, s.cols, rng);
            dlib::resizable_tensor w;
            load_weights(w, bytes);
            std::vector<uint8_t>().swap(bytes);
            for (long n : { 1L, 8L })
            {
                dlib::resizable_tensor x(n, s.cols), y(n, s.rows);
                random_floats(x.host_write_only(), x.size(), 1.0f, rng);
                // The first product moves the weights to the device.
                dlib::tt::gguf_matvec(y, x, w, s.type, s.rows, s.cols, rb);
                y.host();
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < repeats; ++i) dlib::tt::gguf_matvec(y, x, w, s.type, s.rows, s.cols, rb);
                y.host();
                const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()
                    / repeats;
                std::printf("  %s %6ldx%-5ld %ld token%s: %8.1f us, %7.1f GB/s of weights\n", s.name, s.rows, s.cols,
                    n, n > 1 ? "s" : " ", seconds * 1e6, static_cast<double>(s.rows) * rb / seconds / 1e9);
                if (n != 1 || !gb::integer_format(s.type)) continue;
                // The same product in whole numbers over the 8-bit form of the row, and the form alone.
                dlib::resizable_tensor form(1, static_cast<long>(gb::quantized_floats(s.cols)));
                dlib::tt::gguf_quantize_rows(form, x, s.cols);
                dlib::tt::gguf_matvec(y, x, w, s.type, s.rows, s.cols, rb, &form);
                y.host();
                const auto t1 = std::chrono::steady_clock::now();
                for (int i = 0; i < repeats; ++i) dlib::tt::gguf_matvec(y, x, w, s.type, s.rows, s.cols, rb, &form);
                y.host();
                const double integer = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count()
                    / repeats;
                const auto t2 = std::chrono::steady_clock::now();
                for (int i = 0; i < repeats; ++i) dlib::tt::gguf_quantize_rows(form, x, s.cols);
                form.host();
                const double formed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count()
                    / repeats;
                std::printf("  %s %6ldx%-5ld 1 token , whole numbers: %8.1f us, %7.1f GB/s of weights; the 8-bit form "
                    "of its row, %.1f us\n", s.name, s.rows, s.cols, integer * 1e6,
                    static_cast<double>(s.rows) * rb / integer / 1e9, formed * 1e6);
            }
        }
    }

    // A matrix of rows rows and cols columns of random weights in a format, on the device.
    void random_matrix(dlib::resizable_tensor& w, int type, long rows, long cols, std::mt19937& rng)
    {
        const format* f = nullptr;
        for (const format& c : formats())
            if (c.type == type) f = &c;
        const size_t rb = gb::row_bytes(type, cols);
        std::vector<uint8_t> bytes(static_cast<size_t>(rows) * rb);
        // The rows repeat a few random ones: the time of a product does not depend on their values.
        const long distinct = std::min<long>(rows, 64);
        for (long r = 0; r < distinct; ++r) random_row(*f, bytes.data() + static_cast<size_t>(r) * rb, cols, rng);
        for (long r = distinct; r < rows; ++r)
            std::memcpy(bytes.data() + static_cast<size_t>(r) * rb,
                bytes.data() + static_cast<size_t>(r % distinct) * rb, rb);
        load_weights(w, bytes);
    }

    /*
        One token in a block of a hybrid decoder of the size of those of Olala 1.0 mini (a width
        of 1,536, a Mamba-3 layer of 48 heads of 64 channels, 256 experts of 768 in a latent
        space of 384, 6 a token, beside a shared expert of 1,536), with the formats of its Q6_K
        file: the time of each operation alone, the device waited for after each, then the time
        of the block as the hybrid pass chains its operations, the device waited for once.
    */
    void measure_hybrid(std::mt19937& rng)
    {
#ifdef DLIB_USE_CUDA
        const int repeats = 50;
#else
        const int repeats = 1;
#endif
        const long d = 1536, E = 256, K = 6, dl = 384, df = 768, ds = 1536;
        mamba_layer L(48, 64, 128, 4, 32, rng);
        const long in_w = L.H * (2 * L.P + 3), dyn_w = 2 * L.R * L.N + L.S, inner = L.H * L.P;
        dlib::resizable_tensor ssm_in, ssm_dyn, wo, router, latent_down, shared_up, experts_up, experts_down, latent_up;
        dlib::resizable_tensor shared_down;
        random_matrix(ssm_in, gb::q6_K, in_w, d, rng);
        random_matrix(ssm_dyn, gb::q6_K, dyn_w, d, rng);
        random_matrix(wo, gb::q6_K, d, inner, rng);
        random_matrix(router, gb::f32, E, d, rng);
        random_matrix(latent_down, gb::q6_K, dl, d, rng);
        random_matrix(shared_up, gb::q6_K, ds, d, rng);
        random_matrix(experts_up, gb::q8_0, E * df, dl, rng);
        random_matrix(experts_down, gb::q6_K, E * dl, df, rng);
        random_matrix(latent_up, gb::bf16, d, dl, rng);
        random_matrix(shared_down, gb::q6_K, d, ds, rng);
        const size_t rb_q6 = gb::row_bytes(gb::q6_K, d);
        dlib::resizable_tensor x(1, 1, 1, d), g(1, 1, 1, d), up(1, 1, 1, d);
        dlib::resizable_tensor proj(1, in_w), dyn(1, dyn_w), mixed(1, inner);
        dlib::resizable_tensor state(1, L.state_floats()), scores(1, E), bias(1, E), picks(1, K), weights(1, K);
        dlib::resizable_tensor latent(1, dl), raised(K, df), lowered(K, dl), routed(1, dl), shared(1, ds);
        random_floats(x.host_write_only(), x.size(), 0.03f, rng);
        random_floats(bias.host_write_only(), bias.size(), 0.1f, rng);
        state = 0;

        struct step
        {
            const char* name;
            std::function<void()> run;
            const dlib::tensor* result;
        };
        const std::vector<step> steps = {
            { "ssm_in      Q6_K 6288x1536", [&]() {
                dlib::tt::gguf_matvec(proj, x, ssm_in, gb::q6_K, in_w, d, rb_q6); }, &proj },
            { "ssm_in_dyn  Q6_K 1056x1536", [&]() {
                dlib::tt::gguf_matvec(dyn, x, ssm_dyn, gb::q6_K, dyn_w, d, rb_q6); }, &dyn },
            { "step of the Mamba-3 layer ", [&]() {
                dlib::tt::mamba3_step(mixed, state, proj, dyn, L.norms, L.bias, L.misc, L.mxz, L.mo, 1e-6f); },
                &mixed },
            { "attn_output Q6_K 1536x3072", [&]() {
                dlib::tt::gguf_matvec(g, mixed, wo, gb::q6_K, d, inner, gb::row_bytes(gb::q6_K, inner)); }, &g },
            { "geodesic update           ", [&]() { dlib::tt::geodesic_update(x, g, 1.0f, 0.02f, 3); }, &x },
            { "router      F32  256x1536 ", [&]() {
                dlib::tt::gguf_matvec(scores, x, router, gb::f32, E, d, gb::row_bytes(gb::f32, d)); }, &scores },
            { "experts of the token      ", [&]() {
                dlib::tt::expert_routes(picks, weights, scores, bias, K, true, 2.45f); }, &weights },
            { "latent_down Q6_K 384x1536 ", [&]() {
                dlib::tt::gguf_matvec(latent, x, latent_down, gb::q6_K, dl, d, rb_q6); }, &latent },
            { "shared_up   Q6_K 1536x1536", [&]() {
                dlib::tt::gguf_matvec(shared, x, shared_up, gb::q6_K, ds, d, rb_q6); }, &shared },
            { "experts up  Q8_0 6x768x384", [&]() {
                dlib::tt::gguf_matvec_picked(raised, latent, experts_up, gb::q8_0, df, dl, gb::row_bytes(gb::q8_0, dl),
                    picks, K); }, &raised },
            { "squares of the experts    ", [&]() { dlib::tt::squared_relu(raised); }, &raised },
            { "experts down Q6_K 6x384x768", [&]() {
                dlib::tt::gguf_matvec_picked(lowered, raised, experts_down, gb::q6_K, dl, df,
                    gb::row_bytes(gb::q6_K, df), picks, 1); }, &lowered },
            { "weighted sum of the experts", [&]() { dlib::tt::mix_rows(routed, lowered, weights, K); }, &routed },
            { "latent_up   BF16 1536x384 ", [&]() {
                dlib::tt::gguf_matvec(g, routed, latent_up, gb::bf16, d, dl, gb::row_bytes(gb::bf16, dl)); }, &g },
            { "squares of the shared expert", [&]() { dlib::tt::squared_relu(shared); }, &shared },
            { "shared_down Q6_K 1536x1536", [&]() {
                dlib::tt::gguf_matvec(up, shared, shared_down, gb::q6_K, d, ds, gb::row_bytes(gb::q6_K, ds)); }, &up },
            { "sum of the two outputs    ", [&]() { dlib::tt::add(1, g, 1, up); }, &g },
            { "geodesic update           ", [&]() { dlib::tt::geodesic_update(x, g, 1.0f, 0.02f, 3); }, &x }
        };
        // Once through, so that the weights are on the device and every buffer holds values.
        for (const step& s : steps) s.run();
        x.host();
        double sum = 0;
        for (const step& s : steps)
        {
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < repeats; ++i)
            {
                s.run();
                s.result->host();
            }
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()
                / repeats;
            sum += seconds;
            std::printf("  hybrid block, %s: %8.1f us\n", s.name, seconds * 1e6);
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < repeats; ++i)
            for (const step& s : steps) s.run();
        x.host();
        const double chained = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / repeats;
        std::printf("  hybrid block, one token: %8.1f us with the device waited for once (%.1f us operation by "
            "operation); 36 such blocks, %.1f ms\n", chained * 1e6, sum * 1e6, chained * 36e3);

        // The step of the Mamba-3 layer over the 64 tokens of a part of a prompt, in one call.
        const long T = 64;
        dlib::resizable_tensor many_in(T, in_w), many_dyn(T, dyn_w), many_out(T, inner);
        random_floats(many_in.host_write_only(), many_in.size(), 1.0f, rng);
        random_floats(many_dyn.host_write_only(), many_dyn.size(), 1.5f, rng);
        dlib::tt::mamba3_step(many_out, state, many_in, many_dyn, L.norms, L.bias, L.misc, L.mxz, L.mo, 1e-6f);
        many_out.host();
        const auto t1 = std::chrono::steady_clock::now();
        for (int i = 0; i < repeats; ++i)
        {
            dlib::tt::mamba3_step(many_out, state, many_in, many_dyn, L.norms, L.bias, L.misc, L.mxz, L.mo, 1e-6f);
            many_out.host();
        }
        const double many = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count() / repeats;
        std::printf("  hybrid block, step of the Mamba-3 layer over %ld tokens in one call: %8.1f us, %.1f us a "
            "token\n", T, many * 1e6, many * 1e6 / T);
    }

    /*
        One token in a block of a dense decoder of the size of those of a model of 4 billion
        parameters (a width of 2,560, 32 query heads and 8 key/value heads of 128 values, a
        feed-forward block of 9,728), its matrices in Q4_K, the token attending 1,024 positions
        in half precision: the 13 operations of a block taken one by one, each alone with the
        device waited for after it, then chained; and the 9 launches of the layer pass, which
        computes the queries, keys and values in one launch and the two products of the
        feed-forward block with their gate in another (tt::gguf_matvec_group(),
        tt::gguf_matvec_swiglu()), with the same values.
    */
    void measure_dense(std::mt19937& rng)
    {
#ifdef DLIB_USE_CUDA
        const int repeats = 50;
#else
        const int repeats = 1;
#endif
        const long d = 2560, H = 32, KVH = 8, hd = 128, qd = H * hd, kvd = KVH * hd, df = 9728, positions = 1024;
        dlib::resizable_tensor wq, wk, wv, wo, w_gate, w_up, w_down;
        random_matrix(wq, gb::q4_K, qd, d, rng);
        random_matrix(wk, gb::q4_K, kvd, d, rng);
        random_matrix(wv, gb::q4_K, kvd, d, rng);
        random_matrix(wo, gb::q4_K, d, qd, rng);
        random_matrix(w_gate, gb::q4_K, df, d, rng);
        random_matrix(w_up, gb::q4_K, df, d, rng);
        random_matrix(w_down, gb::q4_K, d, df, rng);
        const size_t rb_d = gb::row_bytes(gb::q4_K, d);
        dlib::kv_page_layout L;
        L.layers = 1;
        L.heads = KVH;
        L.head_dim = hd;
        L.block_positions = 256;
        L.q8 = false;
        const long pages = positions / L.block_positions;
        std::vector<uint8_t> bytes(static_cast<size_t>(pages) * L.page_bytes());
        for (auto& b : bytes) b = static_cast<uint8_t>(rng() & 0x3F);
        dlib::resizable_tensor p, slots, tk, tb;
        load_weights(p, bytes);
        std::vector<int32_t> tables;
        for (long i = 0; i < pages; ++i) tables.push_back(static_cast<int32_t>(i));
        // The token writes the last row of the pages and attends every position.
        put_integers(slots, { static_cast<int32_t>(positions - 1) });
        put_integers(tk, { static_cast<int32_t>(positions - 1), 0 });
        put_integers(tb, tables);
        dlib::resizable_tensor x(1, d), xn(1, d), tmp(1, d), gamma(1, d), q(1, qd), k(1, kvd), v(1, kvd), ctx(1, qd);
        dlib::resizable_tensor gate(1, df), up(1, df), angles(1, hd);
        random_floats(x.host_write_only(), x.size(), 1.0f, rng);
        // The hidden state before any block, which the checks of the values start again from.
        const std::vector<float> x0(x.host(), x.host() + x.size());
        gamma = 1;
        // The output of the block before, which the first operation adds to the hidden state.
        tmp = 0;
        float* a = angles.host_write_only();
        for (long i = 0; i < hd / 2; ++i)
        {
            a[i] = std::cos(0.01f * static_cast<float>(i));
            a[hd / 2 + i] = std::sin(0.01f * static_cast<float>(i));
        }

        struct step
        {
            const char* name;
            std::function<void()> run;
        };
        const std::vector<step> steps = {
            { "residual sum and norm     ", [&]() {
                dlib::tt::add_rms_norm_rows(xn, x, tmp, 0.01f, gamma, 1e-6f); } },
            { "attn_q      Q4_K 4096x2560", [&]() { dlib::tt::gguf_matvec(q, xn, wq, gb::q4_K, qd, d, rb_d); } },
            { "attn_k      Q4_K 1024x2560", [&]() { dlib::tt::gguf_matvec(k, xn, wk, gb::q4_K, kvd, d, rb_d); } },
            { "attn_v      Q4_K 1024x2560", [&]() { dlib::tt::gguf_matvec(v, xn, wv, gb::q4_K, kvd, d, rb_d); } },
            { "rotation of queries, keys ", [&]() { dlib::tt::rope_rows(q, H, k, KVH, angles, hd, hd, true); } },
            { "keys and values to pages  ", [&]() { dlib::tt::paged_kv_store(p, L, 0, k, v, slots); } },
            { "attention, 1,024 positions", [&]() {
                dlib::tt::paged_attention(ctx, q, H, 0.088f, p, L, 0, tk, tb, positions); } },
            { "attn_output Q4_K 2560x4096", [&]() {
                dlib::tt::gguf_matvec(tmp, ctx, wo, gb::q4_K, d, qd, gb::row_bytes(gb::q4_K, qd)); } },
            { "residual sum and norm     ", [&]() {
                dlib::tt::add_rms_norm_rows(xn, x, tmp, 0.01f, gamma, 1e-6f); } },
            { "ffn_gate    Q4_K 9728x2560", [&]() {
                dlib::tt::gguf_matvec(gate, xn, w_gate, gb::q4_K, df, d, rb_d); } },
            { "ffn_up      Q4_K 9728x2560", [&]() {
                dlib::tt::gguf_matvec(up, xn, w_up, gb::q4_K, df, d, rb_d); } },
            { "gate times the raised rows", [&]() { dlib::tt::silu_multiply(gate, up); } },
            { "ffn_down    Q4_K 2560x9728", [&]() {
                dlib::tt::gguf_matvec(tmp, gate, w_down, gb::q4_K, d, df, gb::row_bytes(gb::q4_K, df)); } }
        };
        // Once through, so that the weights are on the device and every buffer holds values.
        for (const step& s : steps) s.run();
        wait_device();
        double sum = 0;
        for (const step& s : steps)
        {
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < repeats; ++i)
            {
                s.run();
                wait_device();
            }
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()
                / repeats;
            sum += seconds;
            std::printf("  dense block, %s: %8.1f us\n", s.name, seconds * 1e6);
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < repeats; ++i)
            for (const step& s : steps) s.run();
        wait_device();
        const double chained = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / repeats;
        std::printf("  dense block, one token: %8.1f us with the device waited for once (%.1f us operation by "
            "operation, %d operations); 36 such blocks, %.1f ms\n", chained * 1e6, sum * 1e6,
            static_cast<int>(steps.size()), chained * 36e3);

        dlib::tensor* qkv[3] = { &q, &k, &v };
        const dlib::tensor* qkv_weights[3] = { &wq, &wk, &wv };
        const long qkv_rows[3] = { qd, kvd, kvd };
        const std::vector<step> launches = {
            { "residual sum and norm     ", [&]() {
                dlib::tt::add_rms_norm_rows(xn, x, tmp, 0.01f, gamma, 1e-6f); } },
            { "attn_q, attn_k and attn_v ", [&]() {
                dlib::tt::gguf_matvec_group(qkv, xn, qkv_weights, 3, gb::q4_K, qkv_rows, d, rb_d); } },
            { "rotation of queries, keys ", [&]() { dlib::tt::rope_rows(q, H, k, KVH, angles, hd, hd, true); } },
            { "keys and values to pages  ", [&]() { dlib::tt::paged_kv_store(p, L, 0, k, v, slots); } },
            { "attention, 1,024 positions", [&]() {
                dlib::tt::paged_attention(ctx, q, H, 0.088f, p, L, 0, tk, tb, positions); } },
            { "attn_output Q4_K 2560x4096", [&]() {
                dlib::tt::gguf_matvec(tmp, ctx, wo, gb::q4_K, d, qd, gb::row_bytes(gb::q4_K, qd)); } },
            { "residual sum and norm     ", [&]() {
                dlib::tt::add_rms_norm_rows(xn, x, tmp, 0.01f, gamma, 1e-6f); } },
            { "ffn_gate, ffn_up, the gate", [&]() {
                dlib::tt::gguf_matvec_swiglu(gate, up, xn, w_gate, w_up, gb::q4_K, df, d, rb_d); } },
            { "ffn_down    Q4_K 2560x9728", [&]() {
                dlib::tt::gguf_matvec(tmp, gate, w_down, gb::q4_K, d, df, gb::row_bytes(gb::q4_K, df)); } }
        };
        /*
            The launch of the three matrices against the three products one by one, before the
            rotation turns their rows, then the gated values of one launch against the two
            products and their gate.
        */
        auto values = [](const dlib::tensor& t) { return std::vector<float>(t.host(), t.host() + t.size()); };
        // The values as bytes: a comparison of floats would take equal values that are no numbers for different ones.
        auto same = [](const std::vector<float>& a, const std::vector<float>& b) {
            return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
        };
        auto finite = [](const std::vector<float>& a) {
            for (float v : a)
                if (!std::isfinite(v)) return false;
            return true;
        };
        /*
            The measures above repeat each step alone, the gate in place and the residual sum
            among them: the values they leave grow beyond the floats.  The checks start again
            from the hidden state the block was given, as the first block of a token does.
        */
        auto restart = [&]() {
            std::memcpy(x.host_write_only(), x0.data(), sizeof(float) * x0.size());
            tmp = 0;
#ifdef DLIB_USE_CUDA
            // A graph that replays the launches calls no function that would bring these copies up to date.
            (void)x.device();
            (void)tmp.device();
#endif
            steps[0].run();
        };
        restart();
        steps[1].run();
        steps[2].run();
        steps[3].run();
        const std::vector<float> q_ref = values(q), k_ref = values(k), v_ref = values(v);
        launches[1].run();
        expect(finite(q_ref) && finite(k_ref) && finite(v_ref), "the products of the block are numbers");
        expect(same(values(q), q_ref) && same(values(k), k_ref) && same(values(v), v_ref),
            "the queries, keys and values of one launch equal the three products launched one by one");
        steps[9].run();
        steps[10].run();
        steps[11].run();
        const std::vector<float> gate_ref = values(gate);
        launches[7].run();
        const std::vector<float> gated = values(gate);
        float apart = 0, size = 1e-6f;
        for (size_t i = 0; i < gate_ref.size(); ++i)
        {
            apart = std::max(apart, std::abs(gate_ref[i] - gated[i]));
            size = std::max(size, std::abs(gate_ref[i]));
        }
        expect(finite(gate_ref) && finite(gated) && apart <= 1e-5f * size,
            "the gated values of one launch follow the two products and their gate");

        /*
            The block as the layer pass launches it for a token: its launches one by one, then the
            launches before the attention and those after it as two graphs of the device
            (tt::gguf_launch_graphs), recorded at a first call and replayed at the next, and the
            whole block as one graph.  The three ways must leave the same values.
        */
        auto block = [&](const std::function<void()>& run) {
            restart();
            run();
            return values(tmp);
        };
        const std::vector<float> one_by_one = block([&]() {
            for (const step& s : launches) s.run();
        });
        dlib::tt::gguf_launch_graphs graphs;
        graphs.set_slots(5);
        graphs.enable(true);
        auto around = [&]() {
            graphs.run(0, 1, [&]() {
                for (size_t i = 0; i < 4; ++i) launches[i].run();
            });
            graphs.direct(launches[4].run);
            graphs.run(1, 1, [&]() {
                for (size_t i = 5; i < launches.size(); ++i) launches[i].run();
            });
        };
        auto whole = [&]() {
            graphs.run(2, 1, [&]() {
                for (const step& s : launches) s.run();
            });
        };
        expect(finite(one_by_one), "the output of the block is made of numbers");
        // A first call records, a second one replays.
        expect(same(block(around), one_by_one) && same(block(around), one_by_one),
            "the block replayed as two graphs around its attention equals its launches one by one");
        expect(same(block(whole), one_by_one) && same(block(whole), one_by_one),
            "the block replayed as one graph equals its launches one by one");

        /*
            The same block with its products in whole numbers over the 8-bit forms of their rows
            (tt::gguf_quantize_rows()): the normalized state before the attention and before the
            feed-forward block, the outputs of the attention, and the gated values.  Each product
            against the same whole numbers multiplied on the processor from the form the device
            wrote; the queries and the feed-forward block from the same state against those of the
            floats; and the launches of the block replayed as two graphs against the launches
            themselves.  The output of the whole block is only reported against the one of the
            floats, with the gap of its attention: the attention in whole numbers stays close to
            the one of the floats, but the synthetic weights of this feed-forward block give its
            gated values and its output magnitudes far above those of the state it reads, so that
            the small difference of that state, which the 8-bit rounding of the queries and of the
            outputs of the attention leaves, comes out of the block amplified far beyond the
            rounding itself.
        */
        dlib::resizable_tensor form(1, static_cast<long>(gb::quantized_floats(std::max(d, std::max(qd, df)))));
        const std::vector<step> whole_numbers = {
            launches[0],
            { "the form of the state     ", [&]() { dlib::tt::gguf_quantize_rows(form, xn, d); } },
            { "attn_q, attn_k and attn_v ", [&]() {
                dlib::tt::gguf_matvec_group(qkv, xn, qkv_weights, 3, gb::q4_K, qkv_rows, d, rb_d, nullptr, &form); } },
            launches[2], launches[3], launches[4],
            { "the form of the attention ", [&]() { dlib::tt::gguf_quantize_rows(form, ctx, qd); } },
            { "attn_output Q4_K 2560x4096", [&]() {
                dlib::tt::gguf_matvec(tmp, ctx, wo, gb::q4_K, d, qd, gb::row_bytes(gb::q4_K, qd), &form); } },
            launches[6],
            { "the form of the state     ", [&]() { dlib::tt::gguf_quantize_rows(form, xn, d); } },
            { "ffn_gate, ffn_up, the gate", [&]() {
                dlib::tt::gguf_matvec_swiglu(gate, up, xn, w_gate, w_up, gb::q4_K, df, d, rb_d, &form); } },
            { "the form of the gated rows", [&]() { dlib::tt::gguf_quantize_rows(form, gate, df); } },
            { "ffn_down    Q4_K 2560x9728", [&]() {
                dlib::tt::gguf_matvec(tmp, gate, w_down, gb::q4_K, d, df, gb::row_bytes(gb::q4_K, df), &form); } }
        };
        // The largest gap between two rows of values, and the largest magnitude of the second one.
        auto gap = [](const std::vector<float>& a, const std::vector<float>& b, float& size) {
            float apart = 0;
            size = 1e-6f;
            for (size_t i = 0; i < a.size() && i < b.size(); ++i)
            {
                apart = std::max(apart, std::abs(a[i] - b[i]));
                size = std::max(size, std::abs(b[i]));
            }
            return apart;
        };
        // The product of the processor in whole numbers over the form the device wrote.
        auto processor_product = [&](const dlib::tensor& weights, long rows, long cols) {
            dlib::resizable_tensor want(1, rows);
            dlib::cpu::gguf_matvec_quantized(want, form, weights, gb::q4_K, rows, cols, gb::row_bytes(gb::q4_K, cols));
            return values(want);
        };
        float size_q = 0, size_o = 0, size_g = 0, size_d = 0, size_f = 0, size_c = 0, size_b = 0;
        // The queries, from the hidden state the block was given.
        restart();
        whole_numbers[1].run();
        whole_numbers[2].run();
        const float apart_q = gap(values(q), processor_product(wq, qd, d), size_q);
        expect(apart_q <= 1e-5f * size_q,
            "the queries in whole numbers equal those the processor takes from the same numbers");
        const float apart_floats = gap(values(q), q_ref, size_q);
        expect(apart_floats <= 0.05f * size_q, "the queries in whole numbers stay close to those of the floats");
        // The output of the attention.
        for (size_t i = 3; i <= 7; ++i) whole_numbers[i].run();
        const float apart_o = gap(values(tmp), processor_product(wo, d, qd), size_o);
        expect(apart_o <= 1e-5f * size_o,
            "the output of the attention in whole numbers equals the one the processor takes from the same numbers");
        /*
            The feed-forward block from the state the floats leave after the attention, in floats
            then in whole numbers: the gated values and the output against the processor on the
            same numbers, and the output against the one of the floats.
        */
        restart();
        for (size_t i = 1; i <= 6; ++i) launches[i].run();
        const std::vector<float> state = values(xn);
        launches[7].run();
        launches[8].run();
        const std::vector<float> ffn_floats = values(tmp);
        std::memcpy(xn.host_write_only(), state.data(), sizeof(float) * state.size());
        whole_numbers[9].run();
        whole_numbers[10].run();
        {
            const std::vector<float> g = processor_product(w_gate, df, d), u = processor_product(w_up, df, d);
            std::vector<float> want(g.size());
            for (size_t i = 0; i < g.size(); ++i) want[i] = g[i] / (1.0f + std::exp(-g[i])) * u[i];
            const float apart_g = gap(values(gate), want, size_g);
            expect(apart_g <= 1e-4f * size_g,
                "the gated values in whole numbers equal those the processor takes from the same numbers");
        }
        whole_numbers[11].run();
        whole_numbers[12].run();
        const std::vector<float> ffn_integer = values(tmp);
        const float apart_d = gap(ffn_integer, processor_product(w_down, d, df), size_d);
        expect(apart_d <= 1e-5f * size_d,
            "the output of the feed-forward block in whole numbers equals the one the processor takes from the same "
            "numbers");
        const float apart_f = gap(ffn_integer, ffn_floats, size_f);
        expect(finite(ffn_integer) && apart_f <= 0.1f * size_f,
            "the feed-forward block in whole numbers stays close to the one of the floats from the same state");
        // The whole block, against the floats and replayed as graphs.
        const std::vector<float> integer_block = block([&]() {
            for (const step& s : whole_numbers) s.run();
        });
        const std::vector<float> integer_context = values(ctx);
        (void)block([&]() {
            for (const step& s : launches) s.run();
        });
        const float apart_c = gap(integer_context, values(ctx), size_c);
        const float block_apart = gap(integer_block, one_by_one, size_b);
        expect(finite(integer_block), "the output of the block in whole numbers is made of numbers");
        auto around_integer = [&]() {
            graphs.run(3, 1, [&]() {
                for (size_t i = 0; i < 5; ++i) whole_numbers[i].run();
            });
            graphs.direct(whole_numbers[5].run);
            graphs.run(4, 1, [&]() {
                for (size_t i = 6; i < whole_numbers.size(); ++i) whole_numbers[i].run();
            });
        };
        expect(same(block(around_integer), integer_block) && same(block(around_integer), integer_block),
            "the block in whole numbers replayed as two graphs equals its launches one by one");
        std::printf("  dense block in whole numbers: its queries within %.2g of those of the floats, its feed-forward "
            "block within %.2g from the same state; the whole block within %.2g, its attention within %.2g\n",
            static_cast<double>(apart_floats / size_q), static_cast<double>(apart_f / size_f),
            static_cast<double>(block_apart / size_b), static_cast<double>(apart_c / size_c));
        wait_device();
        for (size_t i : { size_t(1), size_t(2), size_t(7), size_t(10), size_t(12) })
        {
            const auto start = std::chrono::steady_clock::now();
            for (int r = 0; r < repeats; ++r)
            {
                whole_numbers[i].run();
                wait_device();
            }
            std::printf("  dense block in whole numbers, %s: %8.1f us\n", whole_numbers[i].name,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / repeats * 1e6);
        }
        const auto t2 = std::chrono::steady_clock::now();
        for (int i = 0; i < repeats; ++i)
            for (const step& s : whole_numbers) s.run();
        wait_device();
        const double integer_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count()
            / repeats;

        wait_device();
        for (size_t i : { size_t(1), size_t(7) })
        {
            const auto start = std::chrono::steady_clock::now();
            for (int r = 0; r < repeats; ++r)
            {
                launches[i].run();
                wait_device();
            }
            std::printf("  dense block, %s in one launch: %8.1f us\n", launches[i].name,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / repeats * 1e6);
        }
        const auto t1 = std::chrono::steady_clock::now();
        for (int i = 0; i < repeats; ++i)
            for (const step& s : launches) s.run();
        wait_device();
        const double fewer = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count() / repeats;
        std::printf("  dense block, one token as the layer pass launches it: %8.1f us in %d launches, against %.1f us "
            "in %d; 36 such blocks, %.1f ms\n", fewer * 1e6, static_cast<int>(launches.size()), chained * 1e6,
            static_cast<int>(steps.size()), fewer * 36e3);
        std::printf("  dense block, one token in whole numbers: %8.1f us in %d launches, against %.1f us in floats; 36 "
            "such blocks, %.1f ms\n", integer_seconds * 1e6, static_cast<int>(whole_numbers.size()), fewer * 1e6,
            integer_seconds * 36e3);
#ifdef DLIB_USE_CUDA
        if (graphs.recorded() == 0 || !graphs.failure().empty())
        {
            std::printf("  dense block: the device replays no graph of launches (%s)\n", graphs.failure().c_str());
            return;
        }
        double graph_seconds[3];
        for (int way = 0; way < 3; ++way)
        {
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < repeats; ++i)
            {
                if (way == 0) around();
                else if (way == 1) whole();
                else around_integer();
            }
            graphs.wait();
            wait_device();
            graph_seconds[way] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
                / repeats;
        }
        std::printf("  dense block, one token replayed as two graphs around its attention: %8.1f us; as one graph, "
            "%.1f us; against %.1f us in %d launches (%llu graphs recorded, %llu launches of them)\n",
            graph_seconds[0] * 1e6, graph_seconds[1] * 1e6, fewer * 1e6, static_cast<int>(launches.size()),
            graphs.recorded(), graphs.replayed());
        std::printf("  dense block, one token in whole numbers replayed as two graphs around its attention: %8.1f us, "
            "against %.1f us in floats; 36 such blocks, %.1f ms\n", graph_seconds[2] * 1e6, graph_seconds[0] * 1e6,
            graph_seconds[2] * 36e3);
        if (!graphs.failure().empty())
            std::printf("  dense block: the device left the graphs of launches (%s)\n", graphs.failure().c_str());
#endif
    }

    /*
        The measures of the longer passes, on the device of the build: the time of a launch of a
        kernel, as the passes chain them; the products of 64 and of 512 tokens with a matrix of
        the feed-forward block of a decoder of 4 billion parameters, through tiles, in every
        arithmetic the device computes with, and the expansion of the matrix alone; the attention
        of 512 tokens that start a sequence with the heads of that decoder, token by token
        (tt::paged_attention()) and over all the tokens together (tt::paged_attention_rows()).
    */
    void measure_long_passes(std::mt19937& rng)
    {
#ifdef DLIB_USE_CUDA
        const int launches = 2000, repeats = 10;
        const long rows = 9728, cols = 2560, tokens = 512;
        const std::vector<long> counts = { 64, 512 };
#else
        const int launches = 200, repeats = 1;
        const long rows = 1024, cols = 512, tokens = 48;
        const std::vector<long> counts = { 64 };
#endif
        {
            // A kernel over one row of 32 values: its time is the one of its launch.
            dlib::resizable_tensor x(1, 32), gamma(1, 32), y(1, 32);
            x = 1;
            gamma = 1;
            dlib::tt::rms_norm_rows(y, x, gamma, 1e-6f);
            wait_device();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < launches; ++i) dlib::tt::rms_norm_rows(y, x, gamma, 1e-6f);
            wait_device();
            const double chained = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()
                / launches;
            const auto t1 = std::chrono::steady_clock::now();
            for (int i = 0; i < launches / 10; ++i)
            {
                dlib::tt::rms_norm_rows(y, x, gamma, 1e-6f);
                wait_device();
            }
            const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count()
                / (launches / 10);
            std::printf("  launch of a kernel: %6.2f us chained, %6.2f us with the device waited for\n", chained * 1e6,
                waited * 1e6);
        }

        dlib::resizable_tensor w;
        random_matrix(w, gb::q4_K, rows, cols, rng);
        const size_t rb = gb::row_bytes(gb::q4_K, cols);
        // Tiles of 64 MB of floats at most, as the engine expands them.
        const long tile = std::min<long>(rows, static_cast<long>((size_t(64) << 20) / (sizeof(float) * cols)));
        {
            dlib::resizable_tensor expanded(tile, cols);
            dlib::tt::gguf_dequantize(expanded, w, gb::q4_K, 0, tile, cols, rb);
            wait_device();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < repeats; ++i) dlib::tt::gguf_dequantize(expanded, w, gb::q4_K, 0, tile, cols, rb);
            wait_device();
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()
                / repeats;
            std::printf("  expansion of %ld rows of Q4_K %ldx%ld to floats: %8.1f us, %6.2f billion weights a second\n",
                tile, rows, cols, seconds * 1e6, static_cast<double>(tile) * cols / seconds / 1e9);
        }
        for (long n : counts)
        {
            dlib::resizable_tensor x(n, cols), y(n, rows), saturated(1);
            random_floats(x.host_write_only(), x.size(), 1.0f, rng);
            for (dlib::gguf_precision p : precisions)
            {
                if (!dlib::tt::gguf_gemm_computes(p)) continue;
                dlib::resizable_tensor work;
                work.set_size(static_cast<long long>(gemm_work(n, cols, tile, p)));
                saturated = 0;
                // Two products settle the kernels of the library.
                for (int i = 0; i < 2; ++i) dlib::tt::gguf_gemm(y, x, w, gb::q4_K, rows, cols, rb, work, p, saturated);
                wait_device();
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < repeats; ++i)
                    dlib::tt::gguf_gemm(y, x, w, gb::q4_K, rows, cols, rb, work, p, saturated);
                wait_device();
                const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()
                    / repeats;
                std::printf("  products of %3ld tokens with Q4_K %ldx%ld through tiles, %-6s: %9.1f us, %7.1f billion "
                    "products a second\n", n, rows, cols, precision_name(p), seconds * 1e6,
                    static_cast<double>(n) * rows * cols / seconds / 1e9);
            }
        }

        for (int q8 = 0; q8 < 2; ++q8)
        {
            dlib::kv_page_layout L;
            L.layers = 1;
            L.heads = 8;
            L.head_dim = 128;
            L.block_positions = 256;
            L.q8 = q8 != 0;
            const long q_heads = 32, width = q_heads * L.head_dim;
            const long pages = (tokens + L.block_positions - 1) / L.block_positions;
            std::vector<uint8_t> bytes(static_cast<size_t>(pages) * L.page_bytes());
            for (auto& b : bytes) b = static_cast<uint8_t>(rng() & 0x3F);
            dlib::resizable_tensor p, tk, tb, q(tokens, width), out(tokens, width), work;
            load_weights(p, bytes);
            std::vector<int32_t> tables, plan;
            for (long i = 0; i < pages; ++i) tables.push_back(static_cast<int32_t>(i));
            for (long t = 0; t < tokens; ++t)
            {
                plan.push_back(static_cast<int32_t>(t));
                plan.push_back(0);
            }
            put_integers(tk, plan);
            put_integers(tb, tables);
            random_floats(q.host_write_only(), q.size(), 1.0f, rng);
            work.set_size(static_cast<long long>(dlib::tt::paged_attention_rows_scratch(tokens, q_heads, L, 0,
                tokens)));
            double seconds[2] = { 0, 0 };
            for (int together = 0; together < 2; ++together)
            {
                auto attend = [&]() {
                    if (together)
                        dlib::tt::paged_attention_rows(out, q, q_heads, 0.088f, p, L, 0, tb, 0, 0, work);
                    else
                        dlib::tt::paged_attention(out, q, q_heads, 0.088f, p, L, 0, tk, tb, tokens);
                };
                attend();
                wait_device();
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < repeats; ++i) attend();
                wait_device();
                seconds[together] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()
                    / repeats;
            }
            std::printf("  attention of %ld tokens that start a sequence, %s: %9.1f us per layer token by token, "
                "%9.1f us over the tokens together\n", tokens, q8 ? "8 bits" : "half precision", seconds[0] * 1e6,
                seconds[1] * 1e6);
        }
    }
}

static int run_checks(int argc, char** argv)
{
#ifdef DLIB_USE_CUDA
    int card = argc > 1 ? std::atoi(argv[1]) : -1;
    if (card < 0)
    {
        // The card with the most memory, as the engine chooses it.
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess) count = 0;
        size_t most = 0;
        for (int i = 0; i < count; ++i)
        {
            cudaDeviceProp p;
            if (cudaGetDeviceProperties(&p, i) == cudaSuccess && (card < 0 || p.totalGlobalMem > most))
            {
                most = p.totalGlobalMem;
                card = i;
            }
        }
    }
    if (card < 0)
    {
        std::printf("no CUDA device\n");
        return 2;
    }
    dlib::cuda::set_device(card);
    std::printf("device %d: %s\n", card, dlib::cuda::get_device_name(card).c_str());
#else
    (void)argc;
    (void)argv;
    std::printf("host code of dlib\n");
#endif
    std::mt19937 rng(20261104u);
    const long shapes[][2] = { { 37, 256 }, { 9, 768 }, { 70, 2304 } };
    for (const format& f : formats())
        if (f.type == gb::q4_K || f.type == gb::q6_K)
        {
            check_lanes<1>(f, rng);
            check_lanes<8>(f, rng);
        }
    for (const format& f : formats())
        for (const auto& s : shapes) check_format(f, s[0], s[1], rng);
    for (const format& f : formats()) check_gemm(f, 19, 768, rng);
    for (const format& f : formats())
        if (gb::integer_format(f.type)) check_integer(f, 19, f.block_values == 256 ? 1280 : 1056, rng);
    check_row_operations(rng);
    check_rope(rng);
    check_kv_store(rng);
    check_attention(rng);
    check_long_attention(rng);
    check_experts(rng);
    check_mamba(rng);
    check_delta_networks(rng);
    measure(rng);
    measure_attention(rng);
    measure_hybrid(rng);
    measure_dense(rng);
    measure_long_passes(rng);
    if (failures)
    {
        std::printf("%d checks FAILED\n", failures);
        return 1;
    }
    std::printf("all checks passed\n");
    return 0;
}

int main(int argc, char** argv)
{
    // An error, such as a file that cannot be opened or a device that fails, ends the program
    // with its message.
    try
    {
        return run_checks(argc, argv);
    }
    catch (const std::exception& e)
    {
        std::printf("error: %s\n", e.what());
        return 2;
    }
}
