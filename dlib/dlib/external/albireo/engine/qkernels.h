// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_ENGINE_QKERNELS_H_
#define ALBIREO_ENGINE_QKERNELS_H_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#include <dlib/data_io/gguf_reader.h>

#include "../common/system_info.h"

namespace albireo
{
    class thread_pool;

    /*!
        Products of quantized weight matrices with activations, on the processor.

        A weight matrix is used in the layout a GGUF file stores it: one row per output
        feature, each row a sequence of blocks covering the input features.  Its bytes are
        read where they lie, in the memory mapping of the file, and never expanded to
        floats.  The activations are quantized once per product to 8-bit blocks matching
        the block structure of the weights (32 values for the legacy formats, 256 values
        with partial sums for the k-quants), and every dot product is then computed in
        integers, block by block, with one floating multiplication per block.  This is the
        scheme that makes a 4-bit model run at the speed of memory: a token reads each
        weight once, in its compact form.

        Formats with a dedicated kernel: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0,
        IQ4_NL, Q2_K, Q3_K, Q4_K, Q5_K and Q6_K.  The AVX2 build carries vector versions
        of the formats that the published models use most (Q4_0, Q8_0, Q4_K, Q5_K, Q6_K,
        F16, BF16 and F32); the others run their portable version, which the compiler
        still vectorizes in part.

        Products are distributed over the threads of a thread_pool by groups of output
        rows, so that each thread reads a disjoint part of the matrix.
    !*/

    enum class act_format { f32, q8_0, q8_k };

    struct weight_matrix
    {
        dlib::ggml_type type = dlib::ggml_type::F32;
        const uint8_t* data = nullptr;   // rows * row_bytes bytes
        long rows = 0;                   // output features
        long cols = 0;                   // input features
        size_t row_bytes = 0;

        bool valid() const { return data != nullptr && rows > 0 && cols > 0; }
    };

    // Whether the processor kernels support a tensor type, and the activation format they
    // need for it.
    bool qk_supported(dlib::ggml_type type);
    act_format qk_activation_format(dlib::ggml_type type);
    size_t qk_row_bytes(dlib::ggml_type type, long cols);

    // Bytes of one activation row of n values quantized to format f.
    size_t qk_activation_row_bytes(act_format f, long n);

    // Quantizes one row of n floats (n a multiple of the block size of f) into dst.
    void qk_quantize_row(act_format f, const float* src, void* dst, long n);

    // Dot product of weight row w (type t, n values) with an activation row prepared in
    // the matching format by qk_quantize_row(), or given as floats for F32, F16 and BF16.
    float qk_dot(dlib::ggml_type t, const uint8_t* w, const void* act, long n);

    // The portable version of qk_dot(), whatever the build: the reference against which
    // the vector kernels are checked.
    float qk_dot_portable(dlib::ggml_type t, const uint8_t* w, const void* act, long n);

    // Expands one weight row to floats (reference path and embedding lookup).
    void qk_dequantize_row(dlib::ggml_type t, const uint8_t* w, float* dst, long n);

    /*!
        An allocator whose blocks start on 64 bytes, the size of a cache line and of a vector
        of AVX-512.  The buffers of the activations and of the attention use it: a row whose
        length is a multiple of 16 floats then starts on a line, and no vector load of the
        kernels reads two lines at once, which costs up to twice the time of a load within one.
    !*/
    template <typename T>
    struct aligned_allocator
    {
        typedef T value_type;

        aligned_allocator() noexcept {}
        template <typename U> aligned_allocator(const aligned_allocator<U>&) noexcept {}

        T* allocate(size_t n)
        {
            if (n > (static_cast<size_t>(-1) - 128) / sizeof(T)) throw std::bad_alloc();
            // The address returned by operator new is kept just before the aligned block.
            char* raw = static_cast<char*>(::operator new(n * sizeof(T) + 64 + sizeof(void*)));
            const uintptr_t first = reinterpret_cast<uintptr_t>(raw) + sizeof(void*);
            char* p = raw + sizeof(void*) + (64 - first % 64) % 64;
            std::memcpy(p - sizeof(void*), &raw, sizeof(void*));
            return reinterpret_cast<T*>(p);
        }

        void deallocate(T* p, size_t) noexcept
        {
            void* raw;
            std::memcpy(&raw, reinterpret_cast<char*>(p) - sizeof(void*), sizeof(void*));
            ::operator delete(raw);
        }
    };

    template <typename T, typename U>
    bool operator==(const aligned_allocator<T>&, const aligned_allocator<U>&) { return true; }
    template <typename T, typename U>
    bool operator!=(const aligned_allocator<T>&, const aligned_allocator<U>&) { return false; }

    typedef std::vector<float, aligned_allocator<float>> aligned_floats;

    /*!
        Scratch memory a thread reuses between products, so that a token allocates nothing.
    !*/
    struct qk_scratch
    {
        std::vector<uint8_t> act;
        std::vector<float> row;

        // The activations of each product of a group and the rows of each of its tasks (qk_matmul_group()).
        struct group_item
        {
            const uint8_t* act;
            size_t act_bytes;
            // The product before it whose quantized activations it reads, or -1.
            long same;
        };
        struct group_task
        {
            long item, first, end;
        };
        std::vector<group_item> items;
        std::vector<group_task> tasks;
    };

    /*!
        From this number of tokens on, qk_matmul() lays out the weights a tile of rows at a
        time and computes the products of all the tokens with each tile, which then shares
        the cost of the layout: the kernels of the prompt passes.  For the formats of
        qk_integer_prompt(), the weights go into panels of 8-bit integers and the
        activations are quantized by groups of 32 values, the products of bytes computing
        four times as many products per instruction as the floats; for the other formats,
        the weights are expanded to floats and multiplied with the activations as they
        are.  Below this number, the activations are quantized and the integer kernels
        compute each dot product from the compact weights, which is what a generation step,
        bound by the reading of the weights, needs.  The answers of a pass hold one token
        less than this number at most with their drafts (draft_pass_tokens, engine.cpp): a
        pass of answers alone then stays on the integer kernels, which compute each token as
        a step of its own does, and a lower number shortens the drafts by as much.  On two
        cores of an x86 processor, the panels of Q4_K and Q6_K take less time than the
        integer kernels from five tokens on, and the products of floats of Q8_0 in a build
        for AVX2 from twelve (README.md).
    !*/
    const long qk_float_product_tokens = 8;

    /*!
        The weights a task of the integer kernels reads at least, times the tokens of its
        product: a few microseconds of one core, against the fraction of a microsecond a
        thread spends taking a task (thread_pool).  The rows of a product go to as many
        tasks as this leaves, eight a thread at most, so that a product of a few tens of
        thousands of weights runs whole on the calling thread and a product of a few hundred
        thousand on the threads it can feed.
    !*/
    const long qk_task_weights = 32768;

    /*!
        ensures
            - Computes Y[t][o] = sum_i W[o][i] * X[t][i] for t < n_tokens and o < W.rows.
            - X holds n_tokens rows of W.cols floats, x_stride floats apart; Y receives
              n_tokens rows of W.rows floats, y_stride floats apart.
            - When accumulate is true, the products are added to Y instead of replacing it.
            - path selects the kernels.  The experts of a mixture receive a varying share
              of the tokens of a pass; they follow the size of the whole pass, so that a
              token is computed the same way whichever expert it reaches.
            - With the integer kernels, and with the 8-bit kernels of the prompt, the result of a
              token never depends on the other tokens of the product; the automatic path changes
              kernels at qk_float_product_tokens tokens, and the kernels of floats change the
              order of their sums with the number of tokens.
    !*/
    enum class qk_path
    {
        automatic,  // the kernels of the prompt from qk_float_product_tokens tokens on, integers below
        integer,    // quantized activations and integer kernels
        floats,     // weights expanded to floats
        prompt      // the kernels of the prompt whatever the number of tokens
    };

    /*!
        ensures
            - Returns true when the kernels of the prompt compute the products of a matrix
              of type t and cols input features on 8-bit integers: weights of type Q4_0,
              Q4_K, Q5_K, Q6_K, or Q8_0 with the instructions of VNNI, in a build for AVX2,
              with cols a multiple of 256, and qk_set_integer_prompt() not turned off.
            - Each weight keeps its exact value, and the activations are rounded to 8 bits
              by groups of 32 values (act_format::q8_0): the results stand within the
              rounding of the activations of those of floats, as the integer kernels of the
              generation do.
    !*/
    bool qk_integer_prompt(dlib::ggml_type t, long cols);

    /*!
        ensures
            - Turns the 8-bit integer products of the prompt on or off (on by default) for
              every product that starts after the call: when off, the kernels of the prompt
              expand the weights to floats for every format.
    !*/
    void qk_set_integer_prompt(bool on);

    void qk_matmul(const weight_matrix& W, const float* X, long n_tokens, long x_stride,
        float* Y, long y_stride, thread_pool& pool, qk_scratch& scratch, bool accumulate = false,
        qk_path path = qk_path::automatic);

    // One product of a group (qk_matmul_group()), with the arguments of qk_matmul().
    struct qk_product
    {
        const weight_matrix* W;
        const float* X;
        long n_tokens;
        long x_stride;
        float* Y;
        long y_stride;
    };

    /*!
        requires
            - No product of the group writes what another one reads or writes.
        ensures
            - Computes each product of items as qk_matmul() does with the integer kernels, bit
              for bit, the rows of all the matrices sharing one parallel section of the pool.
            - A generation step computes several hundred products, most of them over a few
              hundred rows in the experts of a mixture, each of which alone feeds a few
              threads or none (qk_task_weights): the products of a layer that read nothing
              of one another share one section, whose tasks are sized over the rows of all
              of them.  The activations are quantized on the calling thread, which suits
              the few tokens of a generation step.
            - Computes the products one after the other when qk_set_grouped_products() turned
              the common sections off, and with the exact products of
              qk_set_exact_products().
    !*/
    void qk_matmul_group(const qk_product* items, long count, thread_pool& pool, qk_scratch& scratch);

    /*!
        ensures
            - Turns the common sections of qk_matmul_group() on or off (on by default) for
              every group that starts after the call, for the tests that compare both ways.
              qk_grouped_products() tells which: a runtime that lays out its buffers for a
              group computes its products in turn, each in its own buffers, when they are off.
    !*/
    void qk_set_grouped_products(bool on);
    bool qk_grouped_products();

    // Name of the instruction set the kernels were compiled for.
    const char* qk_isa();

    /*!
        ensures
            - Returns the qk_isa_flags of this build, which the processor must have.  The
              function holds no instruction of these sets: a program checks them before it
              calls a kernel.
    !*/
    unsigned qk_required_isa();

    /*!
        ensures
            - Returns the first of the qk_isa_flags that the kernels of this build, plus the
              flags of extra, use and that cpu lacks, or 0 when cpu runs them.  Defined here,
              it is compiled with the instructions of the program that calls it, as are the
              two functions that follow.
    !*/
    inline unsigned qk_missing_isa(const cpu_info& cpu, unsigned extra = 0)
    {
        return qk_lacking_isa(cpu, qk_required_isa() | extra);
    }

    /*!
        ensures
            - When on is true, qk_matmul() expands every weight row to floats and computes
              single precision dot products with the activations as given, instead of
              quantizing the activations.  It is slow and only meant for validation: the
              results can then be compared with a floating point reference at the level of
              rounding errors.
    !*/
    void qk_set_exact_products(bool on);
    bool qk_exact_products();

    // Half and bfloat16 conversions used throughout the engine.
    float qk_half_to_float(uint16_t h);
    uint16_t qk_float_to_half(float f);
    void qk_half_to_float_row(const uint16_t* src, float* dst, long n);
    void qk_float_to_half_row(const float* src, uint16_t* dst, long n);

    /*!
        The 8-bit keys and values of the cache: rows of n values, n a multiple of 32, each
        group of 32 values stored as 8-bit integers with one scale in half precision, the
        largest magnitude of the group over 127.

        qk_float_to_q8_row() ensures:
            - dst[i] == round(src[i] / d), within [-127, 127], for i < n, d being the scale of
              the group of i as stored in scales[i / 32]: the largest magnitude of the group
              over 127 in half precision, raised to the next half when the rounding of a
              subnormal half would bring the largest value beyond 127.5 steps.
        qk_q8_to_float_row() ensures:
            - dst[i] == half_to_float(scales[i / 32]) * src[i] for i < n.
    !*/
    void qk_float_to_q8_row(const float* src, int8_t* dst, uint16_t* scales, long n);
    void qk_q8_to_float_row(const int8_t* src, const uint16_t* scales, float* dst, long n);

    /*!
        requires
            - n > 0
        ensures
            - Rotates the row x of n values: the signs of a fixed pattern, then the normalized
              Walsh-Hadamard transform on each block of the largest power of two dividing n.
              The map is orthogonal, so that a key and a query rotated alike keep their dot
              product.  The keys of the 8-bit cache are stored rotated, with the queries
              rotated alike before the scores: a few channels of the keys of some models hold
              values ten times larger than the others, which the rotation spreads over the
              row, so that the groups of the 8-bit format round them with a finer step.
    !*/
    void qk_rotate_row(float* x, long n);

    // Vector helpers of the attention and normalization code.
    float qk_dot_f32(const float* a, const float* b, long n);
    void qk_scale(float* x, float s, long n);
    float qk_max(const float* x, long n);
    // x[i] = exp(x[i] - m), returns the sum of the results.
    float qk_exp_shift_sum(float* x, float m, long n);
    // g[i] = silu(g[i]) * u[i], the gate of a SwiGLU block, silu(x) = x / (1 + exp(-x)).
    void qk_silu_mul(float* g, const float* u, long n);
    // x[i] = cap * tanh(x[i] / cap), the cap of the scores of an attention; cap > 0.
    void qk_softcap(float* x, float cap, long n);

    // The inputs and outputs of the state of a channel that qk_state_step() takes at most.
    const long qk_state_rank = 8;

    /*!
        requires
            - 0 < rank <= qk_state_rank, n > 0
            - s holds n floats; kb, k and q hold rank rows of n floats; before, now and y hold
              rank floats.
        ensures
            - One step of the state s of a channel of a Mamba-3 layer with rank inputs and
              outputs:
                s[i] = alpha * s[i] + sum over r of (before[r] * kb[r][i] + now[r] * k[r][i])
                y[r] = sum over i of s[i] * q[r][i], with the new s
              The state is read and written once for all its inputs and outputs: kb holds the
              inputs of the previous token (the second point of the trapezoid rule), k those
              of this one.
    !*/
    void qk_state_step(float* s, float alpha, const float* before, const float* kb, const float* now, const float* k,
        const float* q, long rank, long n, float* y);

    /*!
        The attention by tiles of the processor runtime.  A tile holds rows of queries, the
        heads that share one key/value head for consecutive tokens of one sequence, and
        reads the cache block after block: every key and every value taken from memory
        serves all the rows of the tile.  K and V hold m rows of hd halves, Q and O rows of
        hd floats, and scratch qk_attention_scratch(hd) floats private to the caller.

        qk_attention_scores() ensures:
            - S[r * lds + j] == dot(Q + r * hd, K + j * hd), for r < rows and j < m.
        qk_attention_values() ensures:
            - O[r * hd + i] += sum over j < m of P[r * lds + j] * V[j * hd + i], for
              r < rows and i < hd.
    !*/
    long qk_attention_scratch(long hd);
    void qk_attention_scores(const float* Q, long rows, const uint16_t* K, long m, long hd, float* S, long lds,
        float* scratch);
    void qk_attention_values(const float* P, long lds, long rows, const uint16_t* V, long m, long hd, float* O,
        float* scratch);
    // The same over 8-bit keys and values (qk_float_to_q8_row), hd a multiple of 32.
    void qk_attention_scores_q8(const float* Q, long rows, const int8_t* K, const uint16_t* K_scales, long m, long hd,
        float* S, long lds, float* scratch);
    void qk_attention_values_q8(const float* P, long lds, long rows, const int8_t* V, const uint16_t* V_scales, long m,
        long hd, float* O, float* scratch);

    /*!
        The vector helpers of the image encoders, whose blocks normalize with a mean and a
        bias and activate with GELU.

        qk_layer_norm() ensures:
            - y[i] == (x[i] - mean) / sqrt(var + eps) * gamma[i] + beta[i] for i < n, mean and
              var being the mean of x and the mean of its squared deviations.  x and y may be
              the same row.
        qk_gelu_tanh() ensures:
            - x[i] == x[i] / (1 + exp(-2 u)) with u == sqrt(2 / pi) * (x[i] + 0.044715 x[i]^3),
              which is 0.5 x[i] (1 + tanh(u)), the tanh approximation of GELU.
        qk_gelu_erf() ensures:
            - x[i] == 0.5 x[i] (1 + erf(x[i] / sqrt(2))), the exact GELU, with erf within 1.5e-7
              (Abramowitz and Stegun 7.1.26).
        qk_add() ensures:
            - y[i] += x[i] for i < n.
    !*/
    void qk_layer_norm(const float* x, const float* gamma, const float* beta, float* y, long n, float eps);
    void qk_gelu_tanh(float* x, long n);
    void qk_gelu_erf(float* x, long n);
    void qk_add(float* y, const float* x, long n);

    /*!
        The attention of an encoder, whose tokens all see each other, for a tile of query rows
        of one head: O = softmax(Q K^T) V.

        Q holds rows rows of hd floats, already scaled; Kt holds the keys transposed, hd rows
        of m floats, ldk floats apart, so that the scores of a row of queries against a run of
        keys are vector products; V holds m rows of hd floats, ldv floats apart; O receives
        rows rows of hd floats, ldo floats apart.  The keys are read by blocks with a running
        maximum and sum, so that the work memory does not grow with m.

        requires
            - 0 < rows <= qk_encoder_tile_rows
            - work holds qk_encoder_attention_work(hd) floats private to the caller
    !*/
    const long qk_encoder_tile_rows = 64;
    long qk_encoder_attention_work(long hd);
    void qk_encoder_attention(const float* Q, long rows, const float* Kt, long ldk, const float* V, long ldv, long m,
        long hd, float* O, long ldo, float* work);

}

#endif // ALBIREO_ENGINE_QKERNELS_H_
