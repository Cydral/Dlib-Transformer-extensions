// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#include "cuda_utils.h"
#include "cuda_data_ptr.h"
#include "cuda_gguf.h"
#include "gguf_blocks.h"
#include "kv_pages.h"

// CUDART_INF_F: the INFINITY of the headers of Visual Studio is a constant beyond the range of a float,
// which nvcc warns of in every kernel that uses it.
#include <math_constants.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <mutex>
#include <string>
#include <type_traits>
#include <vector>

// The partial sums of the split attention rely on the order of the legacy default stream (partial_store).
#if defined(CUDA_API_PER_THREAD_DEFAULT_STREAM)
#error "cuda_gguf.cu requires the legacy default stream: build it without --default-stream per-thread"
#endif

namespace dlib
{
    namespace cuda
    {
        namespace
        {
            /*
                The stream the functions of this file launch on for the calling thread: the default
                one, or the stream of a gguf_launch_graphs that records or routes the launches of
                the thread.  Every launch of the file takes its stream from next_launch(), which
                counts it, so that a recording knows the launches it must hold.
            */
            thread_local cudaStream_t launch_stream = nullptr;
            thread_local unsigned long long launches_made = 0;

            inline cudaStream_t next_launch()
            {
                ++launches_made;
                return launch_stream;
            }

            // The rows a block of gguf_matvec_kernel computes, one warp each.
            const int warps_per_block = 8;

            // The rows of src a launch of gguf_matvec_kernel reads at most: the weights of a row
            // are decoded once for all of them.
            const int max_matvec_rows = 8;

            // The groups of 32 columns of src a block copies to its shared memory at a time, one
            // for each lane of a warp.
            const int matvec_chunk = 32;

            /*
                The floats of a group of 32 columns in the shared memory of gguf_matvec_kernel: 4
                floats after its values, so that the eight lanes of a quarter of a warp, which read
                16 bytes each at the same place of eight neighbouring groups, use the 32 banks once.
            */
            const int matvec_stride = 36;

            __device__ __forceinline__ float warp_sum(float s)
            {
                for (int offset = 16; offset > 0; offset >>= 1) s += __shfl_down_sync(0xffffffffu, s, offset);
                return s;
            }

            // The matrices a launch of gguf_matvec_kernel or of gguf_matvec_k_kernel computes at most.
            const int matvec_parts = 3;

            /*
                The matrices of one format and one width that a launch multiplies by the same rows
                of x: their blocks, their rows, the blocks of the grid that compute each of them,
                a matrix after the other, where their products go, and the bias of rows[p] values
                that the launch adds to the products of matrix p, or null.  A paired launch (PAIR)
                reads two matrices of rows[0] rows and writes to y[0], for its single row of x,
                silu(w[0] x) * (w[1] x), the gated values of a SwiGLU block.
            */
            struct matvec_set
            {
                const uint8_t* w[matvec_parts];
                float* y[matvec_parts];
                const float* b[matvec_parts];
                int rows[matvec_parts];
                int blocks[matvec_parts];
            };

            /*
                acc[t] += the products of the 32 values v of a group with the group lane of row t
                of the chunk that xs holds, for t < n.
            */
            template <int N>
            __device__ __forceinline__ void add_group_products(
                const float* v,
                const float* xs,
                int lane,
                int n,
                float* acc
            )
            {
#pragma unroll
                for (int t = 0; t < N; ++t)
                {
                    if (t < n)
                    {
                        const float4* x4 = reinterpret_cast<const float4*>(xs + (t * matvec_chunk + lane)
                            * matvec_stride);
                        float s = 0;
#pragma unroll
                        for (int i = 0; i < 8; ++i)
                        {
                            const float4 a = x4[i];
                            s += v[4 * i] * a.x + v[4 * i + 1] * a.y + v[4 * i + 2] * a.z + v[4 * i + 3] * a.w;
                        }
                        acc[t] += s;
                    }
                }
            }

            /*
                y[t * rows + r] = sum over i of W[r][i] * x[t * cols + i], for t < n <= N and r < rows.

                A warp computes a row, and the warps of a block neighbouring rows.  The block copies
                the columns of the n rows of x to its shared memory by chunks of 32 groups of 32
                columns, with loads of 16 bytes when x starts on 16 bytes, which its rows then do
                too since cols is a multiple of 32.  Lane l of a warp decodes the group l of each
                chunk of its row once and takes its products with the n rows of x from the shared
                memory; the lanes of a warp decode neighbouring groups, so that the warp reads a run
                of contiguous blocks, and the warp adds the sums of its lanes.  A lane adds the
                products of a group in the same order for every token and every n, so that a token
                gets the same result in any launch.

                The launch computes the matrices of set, each by its own blocks, or with PAIR the
                gated values of its two matrices (matvec_set), a warp then computing the row of
                both.
            */
            template <int TYPE, int N, bool PAIR>
            __global__ void __launch_bounds__(32 * warps_per_block) gguf_matvec_kernel(
                matvec_set set,
                size_t row_bytes,
                int cols,
                const float* __restrict__ x,
                int n,
                bool aligned
            )
            {
                __shared__ __align__(16) float xs[N * matvec_chunk * matvec_stride];
                const int lane = threadIdx.x;
                const int thread = threadIdx.y * 32 + lane;
                int part = 0;
                int block = blockIdx.x;
                if (!PAIR && block >= set.blocks[0])
                {
                    block -= set.blocks[0];
                    part = 1;
                    if (block >= set.blocks[1])
                    {
                        block -= set.blocks[1];
                        part = 2;
                    }
                }
                const int rows = set.rows[part];
                const int row = block * warps_per_block + threadIdx.y;
                // A warp past the matrix copies its share of x and computes nothing.
                const bool computes = row < rows;
                const uint8_t* wr = set.w[part] + static_cast<size_t>(computes ? row : 0) * row_bytes;
                const uint8_t* wr2 = set.w[PAIR ? 1 : part] + static_cast<size_t>(computes ? row : 0) * row_bytes;
                const int groups = cols / 32;
                float acc[N], acc2[N];
#pragma unroll
                for (int t = 0; t < N; ++t) acc[t] = acc2[t] = 0;
                for (int first = 0; first < groups; first += matvec_chunk)
                {
                    const int count = groups - first < matvec_chunk ? groups - first : matvec_chunk;
                    const float* xc = x + static_cast<size_t>(first) * 32;
                    // The warps have read the previous chunk.
                    __syncthreads();
                    if (aligned)
                    {
                        const int quads = count * 8;
                        for (int i = thread; i < n * quads; i += 32 * warps_per_block)
                        {
                            const int t = i / quads;
                            const int q = i - t * quads;
                            const float4 a = reinterpret_cast<const float4*>(xc + static_cast<size_t>(t) * cols)[q];
                            *reinterpret_cast<float4*>(xs + (t * matvec_chunk + (q >> 3)) * matvec_stride
                                + (q & 7) * 4) = a;
                        }
                    }
                    else
                    {
                        const int values = count * 32;
                        for (int i = thread; i < n * values; i += 32 * warps_per_block)
                        {
                            const int t = i / values;
                            const int j = i - t * values;
                            xs[(t * matvec_chunk + (j >> 5)) * matvec_stride + (j & 31)]
                                = xc[static_cast<size_t>(t) * cols + j];
                        }
                    }
                    __syncthreads();
                    if (computes && lane < count)
                    {
                        float v[32];
                        gguf_blocks::decode_group<TYPE>(wr, first + lane, v);
                        add_group_products<N>(v, xs, lane, n, acc);
                        if (PAIR)
                        {
                            gguf_blocks::decode_group<TYPE>(wr2, first + lane, v);
                            add_group_products<N>(v, xs, lane, n, acc2);
                        }
                    }
                }
                // A warp past the matrix leaves once the last barrier is behind it.
                if (!computes) return;
                if (PAIR)
                {
                    // The expression of silu_multiply_kernel, so that both ways give the same values.
                    const float g = warp_sum(acc[0]);
                    const float u = warp_sum(acc2[0]);
                    if (lane == 0) set.y[0][row] = g / (1.0f + expf(-g)) * u;
                    return;
                }
                float* y = set.y[part];
                const float* b = set.b[part];
#pragma unroll
                for (int t = 0; t < N; ++t)
                {
                    const float s = warp_sum(acc[t]);
                    if (lane == 0 && t < n) y[static_cast<size_t>(t) * rows + row] = b ? s + b[row] : s;
                }
            }

            // The super-blocks of 256 columns of x that gguf_matvec_k_kernel copies to shared memory at a time.
            const int matvec_supers = 4;

            /*
                gguf_matvec_kernel for the matrices in Q4_K and Q6_K, whose super-blocks the lanes of a
                warp read in a few contiguous accesses (gguf_blocks::lane_products()), where a lane of
                gguf_matvec_kernel reads a group of 32 values byte after byte: a warp computes a row,
                one super-block at a time, each lane taking the products of its 8 values with the n
                rows of x, which the block copies to its shared memory by chunks of 4 super-blocks.
                The warp adds the sums of its lanes.  A lane adds its products in the same order for
                every token and every n, so that a token gets the same result in any launch.  set
                and PAIR as for gguf_matvec_kernel.
            */
            template <int TYPE, int N, bool PAIR>
            __global__ void __launch_bounds__(32 * warps_per_block) gguf_matvec_k_kernel(
                matvec_set set,
                size_t row_bytes,
                int cols,
                const float* __restrict__ x,
                int n,
                bool aligned
            )
            {
                const int span = matvec_supers * 256;
                __shared__ __align__(16) float xs[N * matvec_supers * 256];
                const int lane = threadIdx.x;
                const int thread = threadIdx.y * 32 + lane;
                int part = 0;
                int block = blockIdx.x;
                if (!PAIR && block >= set.blocks[0])
                {
                    block -= set.blocks[0];
                    part = 1;
                    if (block >= set.blocks[1])
                    {
                        block -= set.blocks[1];
                        part = 2;
                    }
                }
                const int rows = set.rows[part];
                const int row = block * warps_per_block + threadIdx.y;
                // A warp past the matrix copies its share of x and computes nothing.
                const bool computes = row < rows;
                const uint8_t* wr = set.w[part] + static_cast<size_t>(computes ? row : 0) * row_bytes;
                const uint8_t* wr2 = set.w[PAIR ? 1 : part] + static_cast<size_t>(computes ? row : 0) * row_bytes;
                const size_t block_bytes = TYPE == gguf_blocks::q4_K ? 144 : 210;
                const int supers = cols / 256;
                float acc[N], acc2[N];
#pragma unroll
                for (int t = 0; t < N; ++t) acc[t] = acc2[t] = 0;
                for (int first = 0; first < supers; first += matvec_supers)
                {
                    const int count = supers - first < matvec_supers ? supers - first : matvec_supers;
                    const float* xc = x + static_cast<size_t>(first) * 256;
                    // The warps have read the previous chunk.
                    __syncthreads();
                    if (aligned)
                    {
                        const int quads = count * 64;
                        for (int i = thread; i < n * quads; i += 32 * warps_per_block)
                        {
                            const int t = i / quads;
                            const int q = i - t * quads;
                            reinterpret_cast<float4*>(xs + t * span)[q]
                                = reinterpret_cast<const float4*>(xc + static_cast<size_t>(t) * cols)[q];
                        }
                    }
                    else
                    {
                        const int values = count * 256;
                        for (int i = thread; i < n * values; i += 32 * warps_per_block)
                        {
                            const int t = i / values;
                            const int j = i - t * values;
                            xs[t * span + j] = xc[static_cast<size_t>(t) * cols + j];
                        }
                    }
                    __syncthreads();
                    if (computes)
                    {
#pragma unroll
                        for (int s = 0; s < matvec_supers; ++s)
                        {
                            if (s < count)
                            {
                                gguf_blocks::lane_products<TYPE, N>(wr + static_cast<size_t>(first + s) * block_bytes,
                                    xs + s * 256, span, n, lane, acc);
                                if (PAIR)
                                    gguf_blocks::lane_products<TYPE, N>(wr2 + static_cast<size_t>(first + s)
                                        * block_bytes, xs + s * 256, span, n, lane, acc2);
                            }
                        }
                    }
                }
                // A warp past the matrix leaves once the last barrier is behind it.
                if (!computes) return;
                if (PAIR)
                {
                    // The expression of silu_multiply_kernel, so that both ways give the same values.
                    const float g = warp_sum(acc[0]);
                    const float u = warp_sum(acc2[0]);
                    if (lane == 0) set.y[0][row] = g / (1.0f + expf(-g)) * u;
                    return;
                }
                float* y = set.y[part];
                const float* b = set.b[part];
#pragma unroll
                for (int t = 0; t < N; ++t)
                {
                    const float s = warp_sum(acc[t]);
                    if (lane == 0 && t < n) y[static_cast<size_t>(t) * rows + row] = b ? s + b[row] : s;
                }
            }

            /*
                The 8-bit forms of the n rows of cols values of x, one after the other in form
                (gguf_blocks::quantized_floats()).  A warp takes a group of 32 values, a lane a
                value: the lanes share the largest magnitude of the group, round their value by
                its 127th, pack their whole numbers four to a word, and add them by halves of
                the group.
            */
            __global__ void __launch_bounds__(32 * warps_per_block) gguf_quantize_rows_kernel(
                const float* __restrict__ x,
                int cols,
                int n,
                float* __restrict__ form
            )
            {
                const int lane = threadIdx.x;
                const int groups = cols / 32;
                const long long group = static_cast<long long>(blockIdx.x) * warps_per_block + threadIdx.y;
                if (group >= static_cast<long long>(n) * groups) return;
                const int t = static_cast<int>(group / groups);
                const int g = static_cast<int>(group - static_cast<long long>(t) * groups);
                const float v = x[static_cast<size_t>(t) * cols + static_cast<size_t>(g) * 32 + lane];
                const float a = fabsf(v);
                // Written so that a value that is not a number fails the test.
                const bool finite = __all_sync(0xffffffffu, a <= 3.4028234e38f) != 0;
                float amax = a;
                for (int offset = 16; offset > 0; offset >>= 1)
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
                const float inverse = amax > 0 ? 127.0f / amax : 0.0f;
                const float scaled = v * inverse;
                // Half a unit away from zero, then the whole part: the rounding of gguf_blocks::quantize_group().
                int r = finite ? static_cast<int>(scaled < 0 ? scaled - 0.5f : scaled + 0.5f) : 0;
                r = r > 127 ? 127 : (r < -127 ? -127 : r);
                int word = (r & 255) << (8 * (lane & 3));
                word |= __shfl_xor_sync(0xffffffffu, word, 1);
                word |= __shfl_xor_sync(0xffffffffu, word, 2);
                int low = lane < 16 ? r : 0;
                int high = lane < 16 ? 0 : r;
                for (int offset = 16; offset > 0; offset >>= 1)
                {
                    low += __shfl_xor_sync(0xffffffffu, low, offset);
                    high += __shfl_xor_sync(0xffffffffu, high, offset);
                }
                float* row = form + static_cast<size_t>(t) * gguf_blocks::quantized_floats(cols);
                if ((lane & 3) == 0) reinterpret_cast<int*>(row)[g * 8 + (lane >> 2)] = word;
                if (lane == 0)
                {
                    const float d = finite ? amax / 127.0f : CUDART_NAN_F;
                    float* scales = row + cols / 4;
                    scales[g] = d;
                    scales[groups + 2 * g] = d * static_cast<float>(low);
                    scales[groups + 2 * g + 1] = d * static_cast<float>(high);
                }
            }

            /*
                The products of gguf_matvec_kernel with a single row of activations, read in its
                8-bit form (gguf_blocks::quantized_floats()): y[r] = sum over i of W[r][i] * d * q[i],
                d and q being the scale and the whole number of column i in form.  A warp computes
                a row, lane l the products of the groups l, l + 32, ... of the row, in whole
                numbers (gguf_blocks::group_product()), and the warp adds the sums of its lanes.
                The form holds a quarter of the bytes of the floats it stands for, which every
                warp reads where they lie.  set and PAIR as for gguf_matvec_kernel.
            */
            template <int TYPE, bool PAIR>
            __global__ void __launch_bounds__(32 * warps_per_block) gguf_matvec_q8_kernel(
                matvec_set set,
                size_t row_bytes,
                int cols,
                const float* __restrict__ form
            )
            {
                const int lane = threadIdx.x;
                int part = 0;
                int block = blockIdx.x;
                if (!PAIR && block >= set.blocks[0])
                {
                    block -= set.blocks[0];
                    part = 1;
                    if (block >= set.blocks[1])
                    {
                        block -= set.blocks[1];
                        part = 2;
                    }
                }
                const int rows = set.rows[part];
                const int row = block * warps_per_block + threadIdx.y;
                if (row >= rows) return;
                const uint8_t* wr = set.w[part] + static_cast<size_t>(row) * row_bytes;
                const uint8_t* wr2 = set.w[PAIR ? 1 : part] + static_cast<size_t>(row) * row_bytes;
                const int groups = cols / 32;
                float acc = 0, acc2 = 0;
                for (int g = lane; g < groups; g += 32)
                {
                    acc += gguf_blocks::group_product<TYPE>(wr, g, form, cols);
                    if (PAIR) acc2 += gguf_blocks::group_product<TYPE>(wr2, g, form, cols);
                }
                if (PAIR)
                {
                    // The expression of silu_multiply_kernel, so that both ways give the same values.
                    const float g = warp_sum(acc);
                    const float u = warp_sum(acc2);
                    if (lane == 0) set.y[0][row] = g / (1.0f + expf(-g)) * u;
                    return;
                }
                const float s = warp_sum(acc);
                const float* b = set.b[part];
                if (lane == 0) set.y[part][row] = b ? s + b[row] : s;
            }

            /*
                gguf_matvec_q8_kernel for the matrices in Q4_K and Q6_K: a warp computes a row, one
                super-block at a time, whose bytes its lanes read in a few contiguous accesses
                (gguf_blocks::lane_integer_products()), each lane with the whole numbers of its
                values in the form.  The warp adds the shares of its lanes.
            */
            template <int TYPE, bool PAIR>
            __global__ void __launch_bounds__(32 * warps_per_block) gguf_matvec_q8_k_kernel(
                matvec_set set,
                size_t row_bytes,
                int cols,
                const float* __restrict__ form
            )
            {
                const int lane = threadIdx.x;
                int part = 0;
                int block = blockIdx.x;
                if (!PAIR && block >= set.blocks[0])
                {
                    block -= set.blocks[0];
                    part = 1;
                    if (block >= set.blocks[1])
                    {
                        block -= set.blocks[1];
                        part = 2;
                    }
                }
                const int rows = set.rows[part];
                const int row = block * warps_per_block + threadIdx.y;
                if (row >= rows) return;
                const uint8_t* wr = set.w[part] + static_cast<size_t>(row) * row_bytes;
                const uint8_t* wr2 = set.w[PAIR ? 1 : part] + static_cast<size_t>(row) * row_bytes;
                const size_t block_bytes = TYPE == gguf_blocks::q4_K ? 144 : 210;
                const int supers = cols / 256;
                float acc = 0, acc2 = 0;
#pragma unroll 2
                for (int s = 0; s < supers; ++s)
                {
                    acc += gguf_blocks::lane_integer_products<TYPE>(wr + static_cast<size_t>(s) * block_bytes, s, form,
                        cols, lane);
                    if (PAIR)
                        acc2 += gguf_blocks::lane_integer_products<TYPE>(wr2 + static_cast<size_t>(s) * block_bytes, s,
                            form, cols, lane);
                }
                if (PAIR)
                {
                    // The expression of silu_multiply_kernel, so that both ways give the same values.
                    const float g = warp_sum(acc);
                    const float u = warp_sum(acc2);
                    if (lane == 0) set.y[0][row] = g / (1.0f + expf(-g)) * u;
                    return;
                }
                const float s = warp_sum(acc);
                const float* b = set.b[part];
                if (lane == 0) set.y[part][row] = b ? s + b[row] : s;
            }

            /*
                dst[r * cols + i] = W[first + r][i], for r < count and i < cols: a thread decodes
                one group of 32 values at a time, and writes them four at a time when dst starts
                on 16 bytes.
            */
            template <int TYPE>
            __global__ void gguf_dequantize_kernel(
                const uint8_t* __restrict__ w,
                size_t row_bytes,
                long first,
                long count,
                long cols,
                bool aligned,
                float* __restrict__ dst
            )
            {
                const long groups = cols / 32;
                const size_t total = static_cast<size_t>(count) * static_cast<size_t>(groups);
                const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
                for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += step)
                {
                    const long r = static_cast<long>(i / static_cast<size_t>(groups));
                    const long g = static_cast<long>(i % static_cast<size_t>(groups));
                    float v[32];
                    gguf_blocks::decode_group<TYPE>(w + static_cast<size_t>(first + r) * row_bytes, g, v);
                    float* out = dst + static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(g) * 32;
                    if (aligned)
                    {
                        float4* out4 = reinterpret_cast<float4*>(out);
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                            out4[j] = make_float4(v[4 * j], v[4 * j + 1], v[4 * j + 2], v[4 * j + 3]);
                    }
                    else
                    {
#pragma unroll
                        for (int j = 0; j < 32; ++j) out[j] = v[j];
                    }
                }
            }

            /*
                Whether v lies beyond the largest magnitude a half holds (65504), or is not a
                number.  The limit stays inside the function: with the Microsoft compiler as its
                host, nvcc refuses in device code a floating point constant of namespace scope.
            */
            __device__ inline bool beyond_halves(float v)
            {
                return !(fabsf(v) <= 65504.0f);
            }

            /*
                gguf_dequantize_kernel with the values rounded to half precision, eight at a time
                when dst starts on 16 bytes.  A value beyond the halves, or that is not a number,
                sets *saturated to 1.
            */
            template <int TYPE>
            __global__ void gguf_dequantize_half_kernel(
                const uint8_t* __restrict__ w,
                size_t row_bytes,
                long first,
                long count,
                long cols,
                bool aligned,
                uint16_t* __restrict__ dst,
                float* saturated
            )
            {
                const long groups = cols / 32;
                const size_t total = static_cast<size_t>(count) * static_cast<size_t>(groups);
                const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
                bool beyond = false;
                for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += step)
                {
                    const long r = static_cast<long>(i / static_cast<size_t>(groups));
                    const long g = static_cast<long>(i % static_cast<size_t>(groups));
                    float v[32];
                    gguf_blocks::decode_group<TYPE>(w + static_cast<size_t>(first + r) * row_bytes, g, v);
                    uint32_t h[16];
#pragma unroll
                    for (int j = 0; j < 16; ++j)
                    {
                        beyond = beyond || beyond_halves(v[2 * j]) || beyond_halves(v[2 * j + 1]);
                        h[j] = static_cast<uint32_t>(kv_pages::float_to_half(v[2 * j]))
                            | (static_cast<uint32_t>(kv_pages::float_to_half(v[2 * j + 1])) << 16);
                    }
                    uint16_t* out = dst + static_cast<size_t>(r) * static_cast<size_t>(cols)
                        + static_cast<size_t>(g) * 32;
                    if (aligned)
                    {
                        uint4* out4 = reinterpret_cast<uint4*>(out);
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            out4[j] = make_uint4(h[4 * j], h[4 * j + 1], h[4 * j + 2], h[4 * j + 3]);
                    }
                    else
                    {
#pragma unroll
                        for (int j = 0; j < 16; ++j)
                        {
                            out[2 * j] = static_cast<uint16_t>(h[j]);
                            out[2 * j + 1] = static_cast<uint16_t>(h[j] >> 16);
                        }
                    }
                }
                // Every thread that sets the flag writes the same value.
                if (beyond) *saturated = 1.0f;
            }

            // dst[i] = src[i] rounded to half precision, *saturated as gguf_dequantize_half_kernel sets it.
            __global__ void floats_to_halves_kernel(
                const float* __restrict__ src,
                uint16_t* __restrict__ dst,
                size_t n,
                float* saturated
            )
            {
                bool beyond = false;
                for (auto i : grid_stride_range(0, n))
                {
                    const float v = src[i];
                    beyond = beyond || beyond_halves(v);
                    dst[i] = kv_pages::float_to_half(v);
                }
                if (beyond) *saturated = 1.0f;
            }

            /*
                Calls f with std::integral_constant<int, type>, so that f instantiates its kernels
                for the format of the weights.
            */
            template <typename F>
            void with_format(int type, F&& f)
            {
                switch (type)
                {
                case gguf_blocks::f32: f(std::integral_constant<int, gguf_blocks::f32>()); break;
                case gguf_blocks::f16: f(std::integral_constant<int, gguf_blocks::f16>()); break;
                case gguf_blocks::bf16: f(std::integral_constant<int, gguf_blocks::bf16>()); break;
                case gguf_blocks::q4_0: f(std::integral_constant<int, gguf_blocks::q4_0>()); break;
                case gguf_blocks::q4_1: f(std::integral_constant<int, gguf_blocks::q4_1>()); break;
                case gguf_blocks::q5_0: f(std::integral_constant<int, gguf_blocks::q5_0>()); break;
                case gguf_blocks::q5_1: f(std::integral_constant<int, gguf_blocks::q5_1>()); break;
                case gguf_blocks::q8_0: f(std::integral_constant<int, gguf_blocks::q8_0>()); break;
                case gguf_blocks::iq4_nl: f(std::integral_constant<int, gguf_blocks::iq4_nl>()); break;
                case gguf_blocks::q4_K: f(std::integral_constant<int, gguf_blocks::q4_K>()); break;
                case gguf_blocks::q5_K: f(std::integral_constant<int, gguf_blocks::q5_K>()); break;
                case gguf_blocks::q6_K: f(std::integral_constant<int, gguf_blocks::q6_K>()); break;
                default: DLIB_CASSERT(false, "unknown GGUF weight format " << type);
                }
            }

            // The blocks of the grid that compute the rows of a matrix, a warp a row.
            inline int matvec_blocks(int rows)
            {
                return (rows + warps_per_block - 1) / warps_per_block;
            }

            /*
                Launches the products of the count matrices of set, which share type, row_bytes and
                cols, with the n <= N rows of x; with PAIR, the gated values of its two matrices
                with the single row of x (matvec_set).
            */
            template <int N, bool PAIR>
            void launch_matvec(
                int type,
                matvec_set set,
                int count,
                size_t row_bytes,
                int cols,
                const float* x,
                int n
            )
            {
                // The rows of x start on 16 bytes when x does: cols is a multiple of 32.
                const bool aligned = reinterpret_cast<uintptr_t>(x) % 16 == 0;
                const dim3 threads(32, warps_per_block);
                int total = 0;
                bool words = true;
                for (int p = 0; p < matvec_parts; ++p)
                {
                    if (p >= count)
                    {
                        set.w[p] = nullptr;
                        set.y[p] = nullptr;
                        set.b[p] = nullptr;
                        set.rows[p] = 0;
                    }
                    set.blocks[p] = PAIR ? 0 : matvec_blocks(set.rows[p]);
                    total += set.blocks[p];
                    words = words && reinterpret_cast<uintptr_t>(set.w[p]) % 4 == 0;
                }
                if (PAIR) total = matvec_blocks(set.rows[0]);
                const dim3 blocks(total);
                /*
                    The K-quants of most models read their super-blocks in contiguous accesses: Q6_K by
                    bytes, Q4_K by words of 4 bytes, which its rows start on when the matrix does, a row
                    of Q4_K holding a multiple of 16 bytes.
                */
                if (type == gguf_blocks::q4_K && words)
                {
                    gguf_matvec_k_kernel<gguf_blocks::q4_K, N, PAIR><<<blocks, threads, 0, next_launch()>>>(set,
                        row_bytes, cols, x, n, aligned);
                    return;
                }
                if (type == gguf_blocks::q6_K)
                {
                    gguf_matvec_k_kernel<gguf_blocks::q6_K, N, PAIR><<<blocks, threads, 0, next_launch()>>>(set,
                        row_bytes, cols, x, n, aligned);
                    return;
                }
                with_format(type, [&](auto format) {
                    gguf_matvec_kernel<decltype(format)::value, N, PAIR><<<blocks, threads, 0, next_launch()>>>(set,
                        row_bytes, cols, x, n, aligned);
                });
            }

            /*
                Calls f with std::integral_constant<int, type> for a format whose products have an
                integer version (gguf_blocks::integer_format()).
            */
            template <typename F>
            void with_integer_format(int type, F&& f)
            {
                switch (type)
                {
                case gguf_blocks::q4_0: f(std::integral_constant<int, gguf_blocks::q4_0>()); break;
                case gguf_blocks::q4_1: f(std::integral_constant<int, gguf_blocks::q4_1>()); break;
                case gguf_blocks::q5_0: f(std::integral_constant<int, gguf_blocks::q5_0>()); break;
                case gguf_blocks::q5_1: f(std::integral_constant<int, gguf_blocks::q5_1>()); break;
                case gguf_blocks::q8_0: f(std::integral_constant<int, gguf_blocks::q8_0>()); break;
                case gguf_blocks::q4_K: f(std::integral_constant<int, gguf_blocks::q4_K>()); break;
                case gguf_blocks::q5_K: f(std::integral_constant<int, gguf_blocks::q5_K>()); break;
                case gguf_blocks::q6_K: f(std::integral_constant<int, gguf_blocks::q6_K>()); break;
                default: DLIB_CASSERT(false, "no integer products for the GGUF weight format " << type);
                }
            }

            /*
                Whether the products of the count matrices of set with one row of activations go
                through the integer kernels: a format that has them, and matrices that start on 4
                bytes, where the kernels read their words.
            */
            inline bool integer_launch(int type, const matvec_set& set, int count)
            {
                if (!gguf_blocks::integer_format(type)) return false;
                for (int p = 0; p < count; ++p)
                    if (reinterpret_cast<uintptr_t>(set.w[p]) % 4 != 0) return false;
                return true;
            }

            // The integer kernel of a format: the one of the super-blocks for Q4_K and Q6_K (true).
            template <int TYPE, bool PAIR>
            void launch_q8_kernel(std::true_type, dim3 blocks, dim3 threads, const matvec_set& set, size_t row_bytes,
                int cols, const float* form)
            {
                gguf_matvec_q8_k_kernel<TYPE, PAIR><<<blocks, threads, 0, next_launch()>>>(set, row_bytes, cols, form);
            }

            template <int TYPE, bool PAIR>
            void launch_q8_kernel(std::false_type, dim3 blocks, dim3 threads, const matvec_set& set, size_t row_bytes,
                int cols, const float* form)
            {
                gguf_matvec_q8_kernel<TYPE, PAIR><<<blocks, threads, 0, next_launch()>>>(set, row_bytes, cols, form);
            }

            /*
                launch_matvec() for the single row of activations whose 8-bit form is form
                (gguf_quantize_rows()), through the integer kernels: integer_launch() is true.
            */
            template <bool PAIR>
            void launch_matvec_q8(
                int type,
                matvec_set set,
                int count,
                size_t row_bytes,
                int cols,
                const float* form
            )
            {
                const dim3 threads(32, warps_per_block);
                int total = 0;
                for (int p = 0; p < matvec_parts; ++p)
                {
                    if (p >= count)
                    {
                        set.w[p] = nullptr;
                        set.y[p] = nullptr;
                        set.b[p] = nullptr;
                        set.rows[p] = 0;
                    }
                    set.blocks[p] = PAIR ? 0 : matvec_blocks(set.rows[p]);
                    total += set.blocks[p];
                }
                if (PAIR) total = matvec_blocks(set.rows[0]);
                const dim3 blocks(total);
                with_integer_format(type, [&](auto format) {
                    constexpr int TYPE = decltype(format)::value;
                    launch_q8_kernel<TYPE, PAIR>(std::integral_constant<bool, TYPE == gguf_blocks::q4_K
                        || TYPE == gguf_blocks::q6_K>(), blocks, threads, set, row_bytes, cols, form);
                });
            }

            // launch_matvec() for the n <= max_matvec_rows rows of x, with the kernels of the least N that holds them.
            inline void launch_matvec_rows(
                int type,
                const matvec_set& set,
                int count,
                size_t row_bytes,
                int cols,
                const float* x,
                int n
            )
            {
                if (n == 1) launch_matvec<1, false>(type, set, count, row_bytes, cols, x, n);
                else if (n == 2) launch_matvec<2, false>(type, set, count, row_bytes, cols, x, n);
                else if (n <= 4) launch_matvec<4, false>(type, set, count, row_bytes, cols, x, n);
                else launch_matvec<8, false>(type, set, count, row_bytes, cols, x, n);
            }

            void launch_dequantize(
                int type,
                const uint8_t* w,
                size_t row_bytes,
                long first,
                long count,
                long cols,
                float* dst
            )
            {
                const size_t groups = static_cast<size_t>(count) * static_cast<size_t>(cols / 32);
                const bool aligned = reinterpret_cast<uintptr_t>(dst) % 16 == 0;
                const int threads = 256;
                const int blocks = static_cast<int>(std::min<size_t>((groups + threads - 1) / threads, 65535));
                with_format(type, [&](auto format) {
                    gguf_dequantize_kernel<decltype(format)::value><<<blocks, threads, 0, next_launch()>>>(w, row_bytes,
                        first, count, cols, aligned, dst);
                });
            }

            void launch_dequantize_half(
                int type,
                const uint8_t* w,
                size_t row_bytes,
                long first,
                long count,
                long cols,
                uint16_t* dst,
                float* saturated
            )
            {
                const size_t groups = static_cast<size_t>(count) * static_cast<size_t>(cols / 32);
                const bool aligned = reinterpret_cast<uintptr_t>(dst) % 16 == 0;
                const int threads = 256;
                const int blocks = static_cast<int>(std::min<size_t>((groups + threads - 1) / threads, 65535));
                with_format(type, [&](auto format) {
                    gguf_dequantize_half_kernel<decltype(format)::value><<<blocks, threads, 0, next_launch()>>>(w,
                        row_bytes, first, count, cols, aligned, dst, saturated);
                });
            }

            /*
                gguf_matvec_kernel for the rows of one matrix among several that lie one after
                the other (tt::gguf_matvec_picked()), a token at a time.  The blocks of pick
                blockIdx.x / blocks_per_pick compute the rows of the matrix of index picks[pick]
                with row (first_pick + pick) / per_row of x, a warp per row, as the blocks of
                gguf_matvec_kernel compute the rows of their matrix with one row of x.
            */
            template <int TYPE>
            __global__ void __launch_bounds__(32 * warps_per_block) gguf_matvec_picked_kernel(
                const uint8_t* __restrict__ w,
                size_t row_bytes,
                int rows,
                int cols,
                const float* __restrict__ x,
                const int32_t* __restrict__ picks,
                int first_pick,
                int per_row,
                int blocks_per_pick,
                bool aligned,
                float* __restrict__ y
            )
            {
                __shared__ __align__(16) float xs[matvec_chunk * matvec_stride];
                const int lane = threadIdx.x;
                const int thread = threadIdx.y * 32 + lane;
                const int pick = blockIdx.x / blocks_per_pick;
                const int row = (blockIdx.x - pick * blocks_per_pick) * warps_per_block + threadIdx.y;
                // A warp past the matrix copies its share of x and computes nothing.
                const bool computes = row < rows;
                const uint8_t* wr = w + (static_cast<size_t>(picks[pick]) * static_cast<size_t>(rows)
                    + static_cast<size_t>(computes ? row : 0)) * row_bytes;
                const float* xr = x + static_cast<size_t>((first_pick + pick) / per_row) * static_cast<size_t>(cols);
                const int groups = cols / 32;
                float acc = 0;
                for (int first = 0; first < groups; first += matvec_chunk)
                {
                    const int count = groups - first < matvec_chunk ? groups - first : matvec_chunk;
                    const float* xc = xr + static_cast<size_t>(first) * 32;
                    // The warps have read the previous chunk.
                    __syncthreads();
                    if (aligned)
                    {
                        const int quads = count * 8;
                        for (int q = thread; q < quads; q += 32 * warps_per_block)
                            *reinterpret_cast<float4*>(xs + (q >> 3) * matvec_stride + (q & 7) * 4)
                                = reinterpret_cast<const float4*>(xc)[q];
                    }
                    else
                    {
                        const int values = count * 32;
                        for (int j = thread; j < values; j += 32 * warps_per_block)
                            xs[(j >> 5) * matvec_stride + (j & 31)] = xc[j];
                    }
                    __syncthreads();
                    if (computes && lane < count)
                    {
                        float v[32];
                        gguf_blocks::decode_group<TYPE>(wr, first + lane, v);
                        const float4* x4 = reinterpret_cast<const float4*>(xs + lane * matvec_stride);
                        float s = 0;
#pragma unroll
                        for (int i = 0; i < 8; ++i)
                        {
                            const float4 a = x4[i];
                            s += v[4 * i] * a.x + v[4 * i + 1] * a.y + v[4 * i + 2] * a.z + v[4 * i + 3] * a.w;
                        }
                        acc += s;
                    }
                }
                // A warp past the matrix leaves once the last barrier is behind it.
                if (!computes) return;
                const float s = warp_sum(acc);
                if (lane == 0) y[static_cast<size_t>(pick) * static_cast<size_t>(rows) + row] = s;
            }

            // gguf_matvec_picked_kernel for the matrices in Q4_K and Q6_K, as gguf_matvec_k_kernel reads them.
            template <int TYPE>
            __global__ void __launch_bounds__(32 * warps_per_block) gguf_matvec_picked_k_kernel(
                const uint8_t* __restrict__ w,
                size_t row_bytes,
                int rows,
                int cols,
                const float* __restrict__ x,
                const int32_t* __restrict__ picks,
                int first_pick,
                int per_row,
                int blocks_per_pick,
                bool aligned,
                float* __restrict__ y
            )
            {
                const int span = matvec_supers * 256;
                __shared__ __align__(16) float xs[matvec_supers * 256];
                const int lane = threadIdx.x;
                const int thread = threadIdx.y * 32 + lane;
                const int pick = blockIdx.x / blocks_per_pick;
                const int row = (blockIdx.x - pick * blocks_per_pick) * warps_per_block + threadIdx.y;
                // A warp past the matrix copies its share of x and computes nothing.
                const bool computes = row < rows;
                const uint8_t* wr = w + (static_cast<size_t>(picks[pick]) * static_cast<size_t>(rows)
                    + static_cast<size_t>(computes ? row : 0)) * row_bytes;
                const float* xr = x + static_cast<size_t>((first_pick + pick) / per_row) * static_cast<size_t>(cols);
                const size_t block_bytes = TYPE == gguf_blocks::q4_K ? 144 : 210;
                const int supers = cols / 256;
                float acc[1];
                acc[0] = 0;
                for (int first = 0; first < supers; first += matvec_supers)
                {
                    const int count = supers - first < matvec_supers ? supers - first : matvec_supers;
                    const float* xc = xr + static_cast<size_t>(first) * 256;
                    // The warps have read the previous chunk.
                    __syncthreads();
                    if (aligned)
                    {
                        const int quads = count * 64;
                        for (int q = thread; q < quads; q += 32 * warps_per_block)
                            reinterpret_cast<float4*>(xs)[q] = reinterpret_cast<const float4*>(xc)[q];
                    }
                    else
                    {
                        const int values = count * 256;
                        for (int j = thread; j < values; j += 32 * warps_per_block) xs[j] = xc[j];
                    }
                    __syncthreads();
                    if (computes)
                    {
#pragma unroll
                        for (int s = 0; s < matvec_supers; ++s)
                            if (s < count)
                                gguf_blocks::lane_products<TYPE, 1>(wr + static_cast<size_t>(first + s) * block_bytes,
                                    xs + s * 256, span, 1, lane, acc);
                    }
                }
                // A warp past the matrix leaves once the last barrier is behind it.
                if (!computes) return;
                const float s = warp_sum(acc[0]);
                if (lane == 0) y[static_cast<size_t>(pick) * static_cast<size_t>(rows) + row] = s;
            }

            // The blocks of a launch of the kernels above, at most.
            const long max_picked_blocks = 1L << 22;

            void launch_matvec_picked(
                int type,
                const uint8_t* w,
                size_t row_bytes,
                int rows,
                int cols,
                const float* x,
                const int32_t* picks,
                int first_pick,
                int count,
                int per_row,
                float* y
            )
            {
                // The rows of x start on 16 bytes when x does: cols is a multiple of 32.
                const bool aligned = reinterpret_cast<uintptr_t>(x) % 16 == 0;
                const dim3 threads(32, warps_per_block);
                const int blocks_per_pick = (rows + warps_per_block - 1) / warps_per_block;
                const dim3 blocks(static_cast<unsigned>(count) * static_cast<unsigned>(blocks_per_pick));
                // The matrices start on 4 bytes when the first one does and each holds a multiple of 4 bytes.
                if (type == gguf_blocks::q4_K && reinterpret_cast<uintptr_t>(w) % 4 == 0)
                {
                    gguf_matvec_picked_k_kernel<gguf_blocks::q4_K><<<blocks, threads, 0, next_launch()>>>(w, row_bytes,
                        rows, cols, x, picks, first_pick, per_row, blocks_per_pick, aligned, y);
                    return;
                }
                if (type == gguf_blocks::q6_K)
                {
                    gguf_matvec_picked_k_kernel<gguf_blocks::q6_K><<<blocks, threads, 0, next_launch()>>>(w, row_bytes,
                        rows, cols, x, picks, first_pick, per_row, blocks_per_pick, aligned, y);
                    return;
                }
                with_format(type, [&](auto format) {
                    gguf_matvec_picked_kernel<decltype(format)::value><<<blocks, threads, 0, next_launch()>>>(w,
                        row_bytes, rows, cols, x, picks, first_pick, per_row, blocks_per_pick, aligned, y);
                });
            }

            // The experts of a router and the experts a token takes, at most (tt::expert_routes()).
            const int max_route_experts = 1024;
            const int max_route_picks = 64;

            /*
                The experts of the token of each block (tt::expert_routes()): the threads share the
                scores of the experts, each thread counts the experts ranked before its own, and
                the first top_k threads write the experts of the first ranks with their weights.
                Two experts never share a rank; scores that are not numbers may leave a rank
                without an expert, which then keeps expert 0.
            */
            __global__ void expert_routes_kernel(
                const float* __restrict__ logits,
                const float* __restrict__ bias,
                int experts,
                int top_k,
                bool normalize,
                float scale,
                int32_t* __restrict__ picks,
                float* __restrict__ weights
            )
            {
                __shared__ float scores[max_route_experts];
                __shared__ float ranked[max_route_experts];
                __shared__ int chosen[max_route_picks];
                const float* row = logits + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(experts);
                for (int e = threadIdx.x; e < experts; e += blockDim.x)
                {
                    const float s = static_cast<float>(1.0 / (1.0 + ::exp(-static_cast<double>(row[e]))));
                    scores[e] = s;
                    ranked[e] = s + bias[e];
                }
                if (static_cast<int>(threadIdx.x) < top_k) chosen[threadIdx.x] = 0;
                __syncthreads();
                for (int e = threadIdx.x; e < experts; e += blockDim.x)
                {
                    const float mine = ranked[e];
                    int rank = 0;
                    for (int o = 0; o < experts; ++o)
                    {
                        const float other = ranked[o];
                        if (other > mine || (other == mine && o < e)) ++rank;
                    }
                    if (rank < top_k) chosen[rank] = e;
                }
                __syncthreads();
                if (static_cast<int>(threadIdx.x) < top_k)
                {
                    float selected = 0;
                    for (int k = 0; k < top_k; ++k) selected += scores[chosen[k]];
                    const int e = chosen[threadIdx.x];
                    float share = scores[e];
                    if (normalize) share /= selected + 1e-20f;
                    const size_t at = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(top_k) + threadIdx.x;
                    picks[at] = e;
                    weights[at] = share * scale;
                }
            }

            // x[i] = max(x[i], 0)^2, the activation of the experts of a hybrid decoder.
            __global__ void squared_relu_kernel(float* x, size_t n)
            {
                for (auto i : grid_stride_range(0, n))
                {
                    const float r = x[i] > 0.0f ? x[i] : 0.0f;
                    x[i] = r * r;
                }
            }

            // d[t * width + i] = sum over j < per_row of w[t * per_row + j] * s[(t * per_row + j) * width + i].
            __global__ void mix_rows_kernel(
                const float* __restrict__ s,
                const float* __restrict__ w,
                int per_row,
                size_t width,
                float* __restrict__ d,
                size_t n
            )
            {
                for (auto k : grid_stride_range(0, n))
                {
                    const size_t t = k / width;
                    const size_t i = k - t * width;
                    float sum = 0;
                    for (int j = 0; j < per_row; ++j)
                    {
                        const size_t row = t * static_cast<size_t>(per_row) + static_cast<size_t>(j);
                        sum += w[row] * s[row * width + i];
                    }
                    d[k] = sum;
                }
            }

            /*
                The experts of the token of each block from the scores the router gave them
                (tt::expert_select()), ranked as expert_routes_kernel ranks them.
            */
            __global__ void expert_select_kernel(
                const float* __restrict__ scores,
                const float* __restrict__ bias,
                int experts,
                int top_k,
                bool normalize,
                float scale,
                int32_t* __restrict__ picks,
                float* __restrict__ weights
            )
            {
                __shared__ float ranked[max_route_experts];
                __shared__ int chosen[max_route_picks];
                const float* row = scores + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(experts);
                for (int e = threadIdx.x; e < experts; e += blockDim.x) ranked[e] = row[e] + bias[e];
                if (static_cast<int>(threadIdx.x) < top_k) chosen[threadIdx.x] = 0;
                __syncthreads();
                for (int e = threadIdx.x; e < experts; e += blockDim.x)
                {
                    const float mine = ranked[e];
                    int rank = 0;
                    for (int o = 0; o < experts && rank < top_k; ++o)
                    {
                        const float other = ranked[o];
                        if (other > mine || (other == mine && o < e)) ++rank;
                    }
                    if (rank < top_k) chosen[rank] = e;
                }
                __syncthreads();
                if (static_cast<int>(threadIdx.x) < top_k)
                {
                    float selected = 0;
                    for (int k = 0; k < top_k; ++k) selected += row[chosen[k]];
                    const int e = chosen[threadIdx.x];
                    float share = row[e];
                    if (normalize) share /= selected + 1e-20f;
                    const size_t at = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(top_k) + threadIdx.x;
                    picks[at] = e;
                    weights[at] = share * scale;
                }
            }

            // The gradient of the scores of the token of each block (tt::expert_select_gradient()).
            __global__ void expert_select_gradient_kernel(
                float* __restrict__ grad,
                const float* __restrict__ weights_grad,
                const float* __restrict__ scores,
                const int32_t* __restrict__ picks,
                const float* __restrict__ balance,
                int experts,
                int top_k,
                bool normalize,
                float scale
            )
            {
                const size_t t = blockIdx.x;
                float* row = grad + t * static_cast<size_t>(experts);
                const float* srow = scores + t * static_cast<size_t>(experts);
                for (int e = threadIdx.x; e < experts; e += blockDim.x) row[e] = balance ? balance[e] : 0.0f;
                __syncthreads();
                if (threadIdx.x == 0)
                {
                    const int32_t* pk = picks + t * static_cast<size_t>(top_k);
                    const float* gw = weights_grad + t * static_cast<size_t>(top_k);
                    double selected = 0, weighed = 0;
                    for (int k = 0; k < top_k; ++k)
                    {
                        selected += srow[pk[k]];
                        weighed += static_cast<double>(gw[k]) * srow[pk[k]];
                    }
                    const double z = selected + 1e-20;
                    for (int k = 0; k < top_k; ++k)
                    {
                        const double g = gw[k];
                        const double v = normalize ? (g / z - weighed / (z * z)) : g;
                        row[pk[k]] += static_cast<float>(scale * v);
                    }
                }
            }

            // d row j = s row index[j].
            __global__ void gather_rows_kernel(float* __restrict__ d, const float* __restrict__ s,
                const int32_t* __restrict__ index, size_t w, size_t n)
            {
                for (auto i : grid_stride_range(0, n))
                {
                    const size_t j = i / w;
                    d[i] = s[static_cast<size_t>(index[j]) * w + (i - j * w)];
                }
            }

            // d row index[j] += s row j, the rows that meet adding atomically.
            __global__ void scatter_add_rows_kernel(float* __restrict__ d, const float* __restrict__ s,
                const int32_t* __restrict__ index, size_t w, size_t n)
            {
                for (auto i : grid_stride_range(0, n))
                {
                    const size_t j = i / w;
                    atomicAdd(d + static_cast<size_t>(index[j]) * w + (i - j * w), s[i]);
                }
            }

            // The gradient of the rows mixed by mix_rows_kernel.
            __global__ void mix_rows_grad_src_kernel(float* __restrict__ ds, const float* __restrict__ g,
                const float* __restrict__ w, int per_row, size_t width, size_t n)
            {
                for (auto i : grid_stride_range(0, n))
                {
                    const size_t row = i / width;
                    const size_t t = row / static_cast<size_t>(per_row);
                    ds[i] = w[row] * g[t * width + (i - row * width)];
                }
            }

            // The gradient of the weights of mix_rows_kernel, one weight per thread.
            __global__ void mix_rows_grad_weights_kernel(float* __restrict__ dw, const float* __restrict__ g,
                const float* __restrict__ s, int per_row, size_t width, size_t n)
            {
                for (auto row : grid_stride_range(0, n))
                {
                    const float* gt = g + row / static_cast<size_t>(per_row) * width;
                    const float* sr = s + row * width;
                    float sum = 0;
                    for (size_t i = 0; i < width; ++i) sum += gt[i] * sr[i];
                    dw[row] = sum;
                }
            }

            // The gradient of squared_relu_kernel, read from its output.
            __global__ void squared_relu_grad_kernel(float* __restrict__ grad, const float* __restrict__ d,
                const float* __restrict__ gi, bool assign, size_t n)
            {
                for (auto i : grid_stride_range(0, n))
                {
                    const float v = d[i] > 0.0f ? 2.0f * ::sqrtf(d[i]) * gi[i] : 0.0f;
                    if (assign) grad[i] = v;
                    else grad[i] += v;
                }
            }

            /*
                dst[r][i] = src[r][i] / sqrt(mean over j of src[r][j]^2 + eps) * gamma[i]: a block
                per row, which sums the squares of its row before it scales it.  dst may be src.
            */
            __global__ void rms_norm_rows_kernel(
                const float* src,
                const float* __restrict__ gamma,
                float* dst,
                int width,
                float eps
            )
            {
                __shared__ float partial[32];
                const float* x = src + static_cast<size_t>(blockIdx.x) * width;
                float* y = dst + static_cast<size_t>(blockIdx.x) * width;
                float s = 0;
                for (int i = threadIdx.x; i < width; i += blockDim.x) s += x[i] * x[i];
                s = warp_sum(s);
                const int lane = threadIdx.x % 32;
                const int warp = threadIdx.x / 32;
                if (lane == 0) partial[warp] = s;
                __syncthreads();
                if (warp == 0)
                {
                    s = lane < static_cast<int>(blockDim.x / 32) ? partial[lane] : 0.0f;
                    s = warp_sum(s);
                    if (lane == 0) partial[0] = s;
                }
                __syncthreads();
                const float scale = 1.0f / sqrtf(partial[0] / static_cast<float>(width) + eps);
                for (int i = threadIdx.x; i < width; i += blockDim.x) y[i] = x[i] * scale * gamma[i];
            }

            /*
                x[r][i] += factor * addend[r][i], then rms_norm_rows_kernel of the rows of x into
                dst: a block per row, which adds, sums the squares of its row and scales it.
            */
            __global__ void add_rms_norm_rows_kernel(
                float* __restrict__ x,
                const float* __restrict__ addend,
                float factor,
                const float* __restrict__ gamma,
                float* __restrict__ dst,
                int width,
                float eps
            )
            {
                __shared__ float partial[32];
                float* xr = x + static_cast<size_t>(blockIdx.x) * width;
                const float* a = addend + static_cast<size_t>(blockIdx.x) * width;
                float* y = dst + static_cast<size_t>(blockIdx.x) * width;
                float s = 0;
                for (int i = threadIdx.x; i < width; i += blockDim.x)
                {
                    const float v = xr[i] + factor * a[i];
                    xr[i] = v;
                    s += v * v;
                }
                s = warp_sum(s);
                const int lane = threadIdx.x % 32;
                const int warp = threadIdx.x / 32;
                if (lane == 0) partial[warp] = s;
                __syncthreads();
                if (warp == 0)
                {
                    s = lane < static_cast<int>(blockDim.x / 32) ? partial[lane] : 0.0f;
                    s = warp_sum(s);
                    if (lane == 0) partial[0] = s;
                }
                __syncthreads();
                const float scale = 1.0f / sqrtf(partial[0] / static_cast<float>(width) + eps);
                for (int i = threadIdx.x; i < width; i += blockDim.x) y[i] = xr[i] * scale * gamma[i];
            }

            // g[i] = g[i] / (1 + exp(-g[i])) * u[i], the gate of a SwiGLU block.
            __global__ void silu_multiply_kernel(float* g, const float* __restrict__ u, size_t n)
            {
                for (auto i : grid_stride_range(0, n))
                {
                    const float a = g[i];
                    g[i] = a / (1.0f + expf(-a)) * u[i];
                }
            }

            /*
                Turns the pairs of the first rope_dims values of each row of hd values by the
                angles of its token (tt::rope_rows()): a thread per pair, pair k being pair k %
                (rope_dims/2) of row k / (rope_dims/2), which belongs to token row / heads.
            */
            __global__ void rope_rows_kernel(
                float* rows,
                const float* __restrict__ angles,
                int heads,
                int hd,
                int rope_dims,
                bool neox,
                size_t pairs
            )
            {
                const size_t half = static_cast<size_t>(rope_dims / 2);
                for (auto k : grid_stride_range(0, pairs))
                {
                    const size_t i = k % half;
                    const size_t row = k / half;
                    const float* a = angles + row / static_cast<size_t>(heads) * static_cast<size_t>(rope_dims);
                    const float c = a[i], s = a[half + i];
                    float* x = rows + row * static_cast<size_t>(hd);
                    const size_t i0 = neox ? i : 2 * i;
                    const size_t i1 = neox ? i + half : 2 * i + 1;
                    const float x0 = x[i0], x1 = x[i1];
                    x[i0] = x0 * c - x1 * s;
                    x[i1] = x0 * s + x1 * c;
                }
            }

            /*
                rope_rows_kernel for two sets of rows that share the angles of their tokens, the
                queries and the keys of an attention: the pairs of the first set come first, pair k
                of the second set being pair k - first_pairs of its rows.
            */
            __global__ void rope_rows_pair_kernel(
                float* first_rows,
                int first_heads,
                size_t first_pairs,
                float* second_rows,
                int second_heads,
                const float* __restrict__ angles,
                int hd,
                int rope_dims,
                bool neox,
                size_t pairs
            )
            {
                const size_t half = static_cast<size_t>(rope_dims / 2);
                for (auto k : grid_stride_range(0, pairs))
                {
                    const bool second = k >= first_pairs;
                    const size_t local = second ? k - first_pairs : k;
                    const size_t heads = static_cast<size_t>(second ? second_heads : first_heads);
                    const size_t i = local % half;
                    const size_t row = local / half;
                    const float* a = angles + row / heads * static_cast<size_t>(rope_dims);
                    const float c = a[i], s = a[half + i];
                    float* x = (second ? second_rows : first_rows) + row * static_cast<size_t>(hd);
                    const size_t i0 = neox ? i : 2 * i;
                    const size_t i1 = neox ? i + half : 2 * i + 1;
                    const float x0 = x[i0], x1 = x[i1];
                    x[i0] = x0 * c - x1 * s;
                    x[i1] = x0 * s + x1 * c;
                }
            }

            // The sum and the maximum of s over the lanes of a warp, which every lane receives.
            __device__ __forceinline__ float warp_sum_all(float s)
            {
                for (int offset = 16; offset > 0; offset >>= 1) s += __shfl_xor_sync(0xffffffffu, s, offset);
                return s;
            }

            __device__ __forceinline__ float warp_max_all(float s)
            {
                for (int offset = 16; offset > 0; offset >>= 1) s = fmaxf(s, __shfl_xor_sync(0xffffffffu, s, offset));
                return s;
            }

            /*
                Completes the rotation of kv_pages::rotate_row() on count rows of n values in
                shared memory, whose signs the caller changed as it filled them: the threads of
                the block share the butterflies of each stage of the transform, in the order of
                the processor, so that both give the same values.  Every thread of the block
                calls it.
            */
            __device__ void rotate_rows_shared(float* x, int count, int n)
            {
                const int block = n & -n;
                const int half = n / 2;
                const int pairs = count * half;
                for (int len = 1; len < block; len <<= 1)
                {
                    __syncthreads();
                    for (int b = threadIdx.x; b < pairs; b += blockDim.x)
                    {
                        const int within = b % half;
                        const int lb = within % (block / 2);
                        const int i = within / (block / 2) * block + lb / len * 2 * len + lb % len;
                        float* y = x + b / half * n;
                        const float a = y[i], c = y[i + len];
                        y[i] = a + c;
                        y[i + len] = a - c;
                    }
                }
                __syncthreads();
                const float norm = 1.0f / sqrtf(static_cast<float>(block));
                for (int i = threadIdx.x; i < count * n; i += blockDim.x) x[i] *= norm;
                __syncthreads();
            }

            /*
                Writes the row of the keys (blockIdx.z == 0) or of the values (1) of head blockIdx.y
                of token blockIdx.x at the slot of the token (tt::paged_kv_store()): in half
                precision, or in the 8-bit format, a warp quantizing each group of 32 values, the
                keys rotated before.  row holds head_dim floats of shared memory.
            */
            __global__ void paged_kv_store_kernel(
                uint8_t* pages,
                kv_page_layout layout,
                int layer,
                const float* __restrict__ keys,
                const float* __restrict__ values,
                const int32_t* __restrict__ slots
            )
            {
                extern __shared__ float row[];
                const int kind = blockIdx.z;
                const int hd = static_cast<int>(layout.head_dim);
                const float* src = (kind == 0 ? keys : values)
                    + (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(layout.heads) + blockIdx.y) * hd;
                const int32_t slot = slots[blockIdx.x];
                const size_t r = static_cast<size_t>(slot % layout.block_positions);
                uint8_t* slab = pages + static_cast<size_t>(slot / layout.block_positions) * layout.page_bytes()
                    + layout.slab_offset(kind, layer, blockIdx.y);
                uint8_t* data = slab + r * layout.data_bytes();
                if (!layout.q8)
                {
                    uint16_t* dst = reinterpret_cast<uint16_t*>(data);
                    for (int i = threadIdx.x; i < hd; i += blockDim.x) dst[i] = kv_pages::float_to_half(src[i]);
                    return;
                }
                for (int i = threadIdx.x; i < hd; i += blockDim.x)
                    row[i] = kind == 0 && kv_pages::flipped(i) ? -src[i] : src[i];
                if (kind == 0)
                    rotate_rows_shared(row, 1, hd);
                else
                    __syncthreads();
                uint16_t* scales = reinterpret_cast<uint16_t*>(slab
                    + static_cast<size_t>(layout.block_positions) * layout.data_bytes() + r * layout.scale_bytes());
                const int lane = threadIdx.x % 32;
                for (int g = threadIdx.x / 32; g < hd / 32; g += blockDim.x / 32)
                {
                    const float x = row[g * 32 + lane];
                    const uint16_t stored = kv_pages::q8_scale(warp_max_all(fabsf(x)));
                    const float d = gguf_blocks::half_to_float(stored);
                    const float inv = d > 0.0f ? 1.0f / d : 0.0f;
                    reinterpret_cast<int8_t*>(data)[g * 32 + lane] = kv_pages::q8_level(x, inv);
                    if (lane == 0) scales[g] = stored;
                }
            }

            /*
                Copies the bytes of the rows of the slots, every kind, layer and head of each, in
                the order of tt::paged_kv_gather(): a thread per byte.
            */
            __global__ void paged_kv_gather_kernel(
                uint8_t* __restrict__ dest,
                const uint8_t* __restrict__ pages,
                kv_page_layout layout,
                const int32_t* __restrict__ slots,
                size_t total
            )
            {
                const size_t row_bytes = layout.row_bytes();
                const size_t data = layout.data_bytes();
                const size_t slabs = 2 * static_cast<size_t>(layout.layers) * static_cast<size_t>(layout.heads);
                const size_t B = static_cast<size_t>(layout.block_positions);
                for (auto i : grid_stride_range(0, total))
                {
                    const size_t byte = i % row_bytes;
                    const size_t row = i / row_bytes;
                    const int32_t slot = slots[row / slabs];
                    const size_t r = static_cast<size_t>(slot) % B;
                    // The slabs of a page follow the order of the rows of a slot: kind, layer, head.
                    const uint8_t* slab = pages + static_cast<size_t>(slot) / B * layout.page_bytes()
                        + row % slabs * layout.slab_bytes();
                    dest[i] = byte < data ? slab[r * data + byte]
                        : slab[B * data + r * layout.scale_bytes() + byte - data];
                }
            }

            // The warps of a block of paged_attention_kernel, and the query heads it attends at most.
            const int attention_warps = 4;
            const int attention_heads = 4;

            /*
                The values of row r of a slab of keys or values that lane holds: the values lane,
                lane + 32, lane + 64... of the row, as floats.  scales_at is the offset of the
                scales of the 8-bit format in the slab.
            */
            template <int DPL, bool Q8>
            __device__ __forceinline__ void load_row(const uint8_t* slab, int r, size_t scales_at, int lane, float* x)
            {
                if (Q8)
                {
                    const int8_t* data = reinterpret_cast<const int8_t*>(slab) + static_cast<size_t>(r) * (32 * DPL);
                    const uint16_t* scales = reinterpret_cast<const uint16_t*>(slab + scales_at)
                        + static_cast<size_t>(r) * DPL;
#pragma unroll
                    for (int i = 0; i < DPL; ++i)
                        x[i] = gguf_blocks::half_to_float(scales[i]) * static_cast<float>(data[i * 32 + lane]);
                }
                else
                {
                    const uint16_t* data = reinterpret_cast<const uint16_t*>(slab)
                        + static_cast<size_t>(r) * (32 * DPL);
#pragma unroll
                    for (int i = 0; i < DPL; ++i) x[i] = gguf_blocks::half_to_float(data[i * 32 + lane]);
                }
            }

            /*
                The attention of up to attention_heads query heads that share a key/value head,
                for one token, over a range of its positions (tt::paged_attention()): token
                blockIdx.z, head group blockIdx.y, part blockIdx.x of the positions [0, p] of the
                token.  The queries, scaled and rotated as the keys of the 8-bit format are, go
                through shared memory into registers, lane l of a warp holding the values l, l +
                32, l + 64... of each row, the head dimension being 32*DPL.  The warps take the
                positions in turn, each keeping the running maximum, sum and weighted values of
                its positions (the online softmax), which the block merges at the end: into the
                output, or, for a split along the positions, into partial, unnormalized, with
                their maximum and sum, for paged_attention_merge_kernel.
            */
            template <int DPL, bool Q8>
            __global__ void __launch_bounds__(32 * attention_warps) paged_attention_kernel(
                const uint8_t* __restrict__ pages,
                kv_page_layout layout,
                int layer,
                const float* __restrict__ queries,
                int q_heads,
                float scale,
                const int32_t* __restrict__ tokens,
                const int32_t* __restrict__ tables,
                int parts,
                float* __restrict__ out,
                float* __restrict__ partial
            )
            {
                const int HD = 32 * DPL;
                const int G = attention_heads;
                __shared__ float q_shared[G * HD];
                __shared__ float m_shared[attention_warps][G];
                __shared__ float l_shared[attention_warps][G];
                __shared__ float o_shared[attention_warps][G][HD];

                const int rep = q_heads / static_cast<int>(layout.heads);
                const int groups = (rep + G - 1) / G;
                const int kvh = blockIdx.y / groups;
                const int h0 = kvh * rep + blockIdx.y % groups * G;
                const int heads = kvh * rep + rep - h0 < G ? kvh * rep + rep - h0 : G;
                const int t = blockIdx.z;
                const int position = tokens[2 * t];
                const int first = tokens[2 * t + 1];
                // ceil((position + 1) / parts) positions per part.
                const int per = (position + parts) / parts;
                const int begin = blockIdx.x * per;
                const int end = position + 1 < begin + per ? position + 1 : begin + per;

                for (int i = threadIdx.x; i < heads * HD; i += blockDim.x)
                {
                    const int e = i % HD;
                    float x = queries[(static_cast<size_t>(t) * q_heads + h0 + i / HD) * HD + e] * scale;
                    if (Q8 && kv_pages::flipped(e)) x = -x;
                    q_shared[i] = x;
                }
                if (Q8)
                    rotate_rows_shared(q_shared, heads, HD);
                else
                    __syncthreads();

                const int lane = threadIdx.x % 32;
                const int warp = threadIdx.x / 32;
                float q[G][DPL], o[G][DPL], m[G], l[G];
#pragma unroll
                for (int g = 0; g < G; ++g)
                {
                    m[g] = -CUDART_INF_F;
                    l[g] = 0;
#pragma unroll
                    for (int i = 0; i < DPL; ++i)
                    {
                        q[g][i] = g < heads ? q_shared[g * HD + i * 32 + lane] : 0.0f;
                        o[g][i] = 0;
                    }
                }

                const int B = static_cast<int>(layout.block_positions);
                const size_t page_bytes = layout.page_bytes();
                const size_t key_slab = layout.slab_offset(0, layer, kvh);
                const size_t value_slab = layout.slab_offset(1, layer, kvh);
                const size_t scales_at = static_cast<size_t>(B) * layout.data_bytes();
                for (int p = begin + warp; p < end; p += attention_warps)
                {
                    const uint8_t* page = pages + static_cast<size_t>(tables[first + p / B]) * page_bytes;
                    const int r = p % B;
                    float k[DPL], v[DPL];
                    load_row<DPL, Q8>(page + key_slab, r, scales_at, lane, k);
                    load_row<DPL, Q8>(page + value_slab, r, scales_at, lane, v);
#pragma unroll
                    for (int g = 0; g < G; ++g)
                    {
                        if (g >= heads) break;
                        float d = 0;
#pragma unroll
                        for (int i = 0; i < DPL; ++i) d += q[g][i] * k[i];
                        const float s = warp_sum_all(d);
                        const float mx = fmaxf(m[g], s);
                        const float shrink = expf(m[g] - mx);
                        const float e = expf(s - mx);
                        l[g] = l[g] * shrink + e;
#pragma unroll
                        for (int i = 0; i < DPL; ++i) o[g][i] = o[g][i] * shrink + e * v[i];
                        m[g] = mx;
                    }
                }

#pragma unroll
                for (int g = 0; g < G; ++g)
                {
                    if (lane == 0)
                    {
                        m_shared[warp][g] = m[g];
                        l_shared[warp][g] = l[g];
                    }
#pragma unroll
                    for (int i = 0; i < DPL; ++i) o_shared[warp][g][i * 32 + lane] = o[g][i];
                }
                __syncthreads();
                for (int i = threadIdx.x; i < heads * HD; i += blockDim.x)
                {
                    const int g = i / HD;
                    const int e = i % HD;
                    float mx = -CUDART_INF_F;
                    for (int w = 0; w < attention_warps; ++w) mx = fmaxf(mx, m_shared[w][g]);
                    float sum = 0, acc = 0;
                    // A part without positions has no maximum: its sums stay 0.
                    if (mx > -CUDART_INF_F)
                        for (int w = 0; w < attention_warps; ++w)
                        {
                            const float f = expf(m_shared[w][g] - mx);
                            sum += l_shared[w][g] * f;
                            acc += o_shared[w][g][e] * f;
                        }
                    const size_t row = static_cast<size_t>(t) * q_heads + h0 + g;
                    if (parts == 1)
                    {
                        out[row * HD + e] = acc / sum;
                    }
                    else
                    {
                        float* dst = partial + (row * parts + blockIdx.x) * (HD + 2);
                        dst[e] = acc;
                        if (e == 0)
                        {
                            dst[HD] = mx;
                            dst[HD + 1] = sum;
                        }
                    }
                }
            }

            /*
                Merges the parts of the positions of a row of the output, block blockIdx.x being
                the row of a query head of a token: each part weighs by the exponential of its
                maximum less the largest one, the parts without positions left out.
            */
            __global__ void paged_attention_merge_kernel(
                const float* __restrict__ partial,
                int parts,
                int hd,
                float* __restrict__ out
            )
            {
                const size_t row = blockIdx.x;
                const float* first = partial + row * static_cast<size_t>(parts) * (hd + 2);
                float mx = -CUDART_INF_F;
                for (int q = 0; q < parts; ++q)
                    if (first[q * (hd + 2) + hd + 1] > 0.0f) mx = fmaxf(mx, first[q * (hd + 2) + hd]);
                for (int e = threadIdx.x; e < hd; e += blockDim.x)
                {
                    float sum = 0, acc = 0;
                    for (int q = 0; q < parts; ++q)
                    {
                        const float* range = first + q * (hd + 2);
                        if (range[hd + 1] <= 0.0f) continue;
                        const float f = expf(range[hd] - mx);
                        sum += range[hd + 1] * f;
                        acc += range[e] * f;
                    }
                    out[row * hd + e] = acc / sum;
                }
            }

            /*
                The keys, then the values, of the positions [0, span) of a sequence for a layer, as
                floats and head after head (tt::paged_attention_rows()):
                    dst[((kind * heads + h) * span + p) * hd + e]
                is value e of head h at position p, kind 0 for the keys and 1 for the values, read
                in the page table[p / block_positions].  The keys of the 8-bit format stay rotated,
                as the pages store them.
            */
            __global__ void paged_kv_expand_kernel(
                const uint8_t* __restrict__ pages,
                kv_page_layout layout,
                int layer,
                const int32_t* __restrict__ table,
                int span,
                float* __restrict__ dst,
                size_t total
            )
            {
                const size_t hd = static_cast<size_t>(layout.head_dim);
                const size_t heads = static_cast<size_t>(layout.heads);
                const size_t B = static_cast<size_t>(layout.block_positions);
                const size_t page_bytes = layout.page_bytes();
                const size_t per_head = static_cast<size_t>(span) * hd;
                for (auto i : grid_stride_range(0, total))
                {
                    const size_t e = i % hd;
                    const size_t p = i / hd % static_cast<size_t>(span);
                    const size_t head = i / per_head;
                    const long kind = head >= heads ? 1 : 0;
                    const long h = static_cast<long>(head - (kind ? heads : 0));
                    const uint8_t* slab = pages + static_cast<size_t>(table[p / B]) * page_bytes
                        + layout.slab_offset(kind, layer, h);
                    const size_t r = p % B;
                    if (layout.q8)
                    {
                        const float d = gguf_blocks::half_to_float(reinterpret_cast<const uint16_t*>(slab + B * hd)[
                            r * (hd / 32) + e / 32]);
                        dst[i] = d * static_cast<float>(reinterpret_cast<const int8_t*>(slab)[r * hd + e]);
                    }
                    else
                    {
                        dst[i] = gguf_blocks::half_to_float(reinterpret_cast<const uint16_t*>(slab)[r * hd + e]);
                    }
                }
            }

            /*
                The queries of tokens tokens, head after head: row blockIdx.x of dst, the row of
                head blockIdx.x / tokens of token blockIdx.x % tokens, is the row of that head of
                that token in queries, rotated as the keys of the 8-bit format are when rotate is
                true.  row holds hd floats of shared memory.
            */
            __global__ void attention_queries_kernel(
                const float* __restrict__ queries,
                int q_heads,
                int tokens,
                int hd,
                bool rotate,
                float* __restrict__ dst
            )
            {
                extern __shared__ float row[];
                const int h = blockIdx.x / tokens;
                const int t = blockIdx.x % tokens;
                const float* src = queries + (static_cast<size_t>(t) * q_heads + h) * hd;
                float* out = dst + static_cast<size_t>(blockIdx.x) * hd;
                if (!rotate)
                {
                    for (int i = threadIdx.x; i < hd; i += blockDim.x) out[i] = src[i];
                    return;
                }
                for (int i = threadIdx.x; i < hd; i += blockDim.x) row[i] = kv_pages::flipped(i) ? -src[i] : src[i];
                rotate_rows_shared(row, 1, hd);
                for (int i = threadIdx.x; i < hd; i += blockDim.x) out[i] = row[i];
            }

            // The threads of a block of attention_softmax_kernel.
            const int softmax_threads = 256;

            /*
                The weights of the attention of a row of scores, in place: row blockIdx.x of s holds
                span scores of token blockIdx.x % tokens, which attends the positions [0, limit),
                limit == first_limit + blockIdx.x % tokens; they become their softmax, and the
                scores of the positions from limit on become 0.
            */
            __global__ void __launch_bounds__(softmax_threads) attention_softmax_kernel(
                float* s,
                int span,
                int tokens,
                int first_limit
            )
            {
                __shared__ float reduced[softmax_threads];
                float* row = s + static_cast<size_t>(blockIdx.x) * span;
                const int limit = first_limit + static_cast<int>(blockIdx.x % tokens);
                float mx = -CUDART_INF_F;
                for (int p = threadIdx.x; p < limit; p += softmax_threads) mx = fmaxf(mx, row[p]);
                reduced[threadIdx.x] = mx;
                __syncthreads();
                for (int width = softmax_threads / 2; width > 0; width >>= 1)
                {
                    if (static_cast<int>(threadIdx.x) < width)
                        reduced[threadIdx.x] = fmaxf(reduced[threadIdx.x], reduced[threadIdx.x + width]);
                    __syncthreads();
                }
                mx = reduced[0];
                // Every thread has read the maximum before the sums take its place.
                __syncthreads();
                float sum = 0;
                for (int p = threadIdx.x; p < limit; p += softmax_threads)
                {
                    const float e = expf(row[p] - mx);
                    row[p] = e;
                    sum += e;
                }
                reduced[threadIdx.x] = sum;
                __syncthreads();
                for (int width = softmax_threads / 2; width > 0; width >>= 1)
                {
                    if (static_cast<int>(threadIdx.x) < width) reduced[threadIdx.x] += reduced[threadIdx.x + width];
                    __syncthreads();
                }
                const float inverse = 1.0f / reduced[0];
                for (int p = threadIdx.x; p < span; p += softmax_threads) row[p] = p < limit ? row[p] * inverse : 0.0f;
            }

            // dst[(t * heads + h) * hd + e] = src[(h * tokens + t) * hd + e]: the rows of the heads, token after token.
            __global__ void rows_from_heads_kernel(
                const float* __restrict__ src,
                int heads,
                int tokens,
                int hd,
                float* __restrict__ dst,
                size_t total
            )
            {
                for (auto i : grid_stride_range(0, total))
                {
                    const size_t e = i % static_cast<size_t>(hd);
                    const size_t row = i / static_cast<size_t>(hd);
                    const size_t h = row % static_cast<size_t>(heads);
                    const size_t t = row / static_cast<size_t>(heads);
                    dst[i] = src[(h * static_cast<size_t>(tokens) + t) * static_cast<size_t>(hd) + e];
                }
            }

            /*
                The partial sums of the split attention: one buffer per card for the process, kept
                from one call to the next and grown by half at least, so that the steps of a
                generation neither allocate nor free memory of the device, whose release waits for
                the device.  The buffers are never released, the driver taking their memory back
                with the process: the storage of a thread is released on Windows under the lock of
                the loader, where the calls of CUDA fail.  A caller holds the lock from the launch
                of the attention to the launch of the merge, both on the default stream, so that
                the kernels of another thread run before or after them.
            */
            struct partial_store
            {
                std::mutex m;
                std::vector<cuda_data_void_ptr> buffers;
            };

            partial_store& partial_buffers()
            {
                static partial_store* store = new partial_store();
                return *store;
            }

            float* partial_sums(const std::unique_lock<std::mutex>& lock, size_t bytes)
            {
                DLIB_CASSERT(lock.owns_lock() && lock.mutex() == &partial_buffers().m);
                int device = 0;
                CHECK_CUDA(cudaGetDevice(&device));
                std::vector<cuda_data_void_ptr>& buffers = partial_buffers().buffers;
                if (buffers.size() <= static_cast<size_t>(device)) buffers.resize(static_cast<size_t>(device) + 1);
                cuda_data_void_ptr& held = buffers[static_cast<size_t>(device)];
                if (held.size() < bytes) held = cuda_data_void_ptr(std::max(bytes, held.size() + held.size() / 2));
                return static_cast<float*>(held.data());
            }

            // The multiprocessors of the current card, which the split of the attention fills.
            int multiprocessors()
            {
                static thread_local int device = -1;
                static thread_local int count = 0;
                int current = 0;
                CHECK_CUDA(cudaGetDevice(&current));
                if (current != device)
                {
                    CHECK_CUDA(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, current));
                    device = current;
                }
                return std::max(1, count);
            }

            template <int DPL>
            void launch_attention(
                bool q8,
                dim3 blocks,
                const uint8_t* pages,
                const kv_page_layout& layout,
                int layer,
                const float* queries,
                int q_heads,
                float scale,
                const int32_t* tokens,
                const int32_t* tables,
                int parts,
                float* out,
                float* partial
            )
            {
                if (q8)
                    paged_attention_kernel<DPL, true><<<blocks, 32 * attention_warps, 0, next_launch()>>>(pages, layout,
                        layer, queries, q_heads, scale, tokens, tables, parts, out, partial);
                else
                    paged_attention_kernel<DPL, false><<<blocks, 32 * attention_warps, 0, next_launch()>>>(pages,
                        layout, layer, queries, q_heads, scale, tokens, tables, parts, out, partial);
            }
        }

    // ----------------------------------------------------------------------------------------

        void gguf_matvec (
            tensor& dest,
            const tensor& src,
            const tensor& weights,
            int type,
            long rows,
            long cols,
            size_t row_bytes,
            const tensor* quantized
        )
        {
            DLIB_CASSERT(gguf_blocks::known_format(type) && rows > 0 && cols > 0);
            DLIB_CASSERT(static_cast<long long>(rows) <= std::numeric_limits<int>::max()
                && static_cast<long long>(cols) <= std::numeric_limits<int>::max());
            DLIB_CASSERT(row_bytes != 0 && row_bytes == gguf_blocks::row_bytes(type, cols));
            DLIB_CASSERT(!is_same_object(dest, src) && !is_same_object(dest, weights));
            DLIB_CASSERT(src.size() % static_cast<size_t>(cols) == 0);
            const long n = static_cast<long>(src.size() / static_cast<size_t>(cols));
            DLIB_CASSERT(dest.size() == static_cast<size_t>(n) * static_cast<size_t>(rows));
            DLIB_CASSERT(weights.size() * sizeof(float) >= static_cast<size_t>(rows) * row_bytes);
            if (n == 0) return;
            tensor* dests[1] = { &dest };
            const tensor* matrices[1] = { &weights };
            gguf_matvec_group(dests, src, matrices, 1, type, &rows, cols, row_bytes, nullptr, quantized);
        }

        void gguf_quantize_rows (
            tensor& dest,
            const tensor& src,
            long cols
        )
        {
            DLIB_CASSERT(cols > 0 && cols % 32 == 0 && static_cast<long long>(cols) <= std::numeric_limits<int>::max());
            DLIB_CASSERT(src.size() % static_cast<size_t>(cols) == 0 && !is_same_object(dest, src));
            const size_t n = src.size() / static_cast<size_t>(cols);
            DLIB_CASSERT(dest.size() >= n * gguf_blocks::quantized_floats(cols));
            DLIB_CASSERT(n * static_cast<size_t>(cols / 32) <= static_cast<size_t>(std::numeric_limits<int>::max()));
            if (n == 0) return;
            const size_t warps = n * static_cast<size_t>(cols / 32);
            const dim3 threads(32, warps_per_block);
            const dim3 blocks(static_cast<unsigned int>((warps + warps_per_block - 1) / warps_per_block));
            const float* x = src.device();
            gguf_quantize_rows_kernel<<<blocks, threads, 0, next_launch()>>>(x, static_cast<int>(cols),
                static_cast<int>(n), dest.device());
            CHECK_CUDA(cudaGetLastError());
        }

        void gguf_matvec_group (
            tensor* const* dests,
            const tensor& src,
            const tensor* const* weights,
            int count,
            int type,
            const long* rows,
            long cols,
            size_t row_bytes,
            const tensor* const* biases,
            const tensor* quantized
        )
        {
            DLIB_CASSERT(count >= 1 && count <= matvec_parts && dests && weights && rows);
            DLIB_CASSERT(gguf_blocks::known_format(type) && cols > 0);
            DLIB_CASSERT(static_cast<long long>(cols) <= std::numeric_limits<int>::max());
            DLIB_CASSERT(row_bytes != 0 && row_bytes == gguf_blocks::row_bytes(type, cols));
            DLIB_CASSERT(src.size() % static_cast<size_t>(cols) == 0);
            const long n = static_cast<long>(src.size() / static_cast<size_t>(cols));
            for (int p = 0; p < count; ++p)
            {
                DLIB_CASSERT(dests[p] && weights[p] && rows[p] > 0
                    && static_cast<long long>(rows[p]) <= std::numeric_limits<int>::max());
                DLIB_CASSERT(!is_same_object(*dests[p], src) && !is_same_object(*dests[p], *weights[p]));
                DLIB_CASSERT(dests[p]->size() == static_cast<size_t>(n) * static_cast<size_t>(rows[p]));
                DLIB_CASSERT(weights[p]->size() * sizeof(float) >= static_cast<size_t>(rows[p]) * row_bytes);
                for (int q = 0; q < p; ++q) DLIB_CASSERT(!is_same_object(*dests[p], *dests[q]));
                DLIB_CASSERT(!biases || !biases[p] || biases[p]->size() == static_cast<size_t>(rows[p]));
                DLIB_CASSERT(!quantized || !is_same_object(*dests[p], *quantized));
            }
            DLIB_CASSERT(!quantized
                || quantized->size() >= static_cast<size_t>(n) * gguf_blocks::quantized_floats(cols));
            if (n == 0) return;
            matvec_set set = {};
            float* y[matvec_parts] = {};
            for (int p = 0; p < count; ++p)
            {
                set.w[p] = reinterpret_cast<const uint8_t*>(weights[p]->device());
                set.b[p] = biases && biases[p] ? biases[p]->device() : nullptr;
                set.rows[p] = static_cast<int>(rows[p]);
                y[p] = dests[p]->device_write_only();
            }
            if (quantized && n == 1 && integer_launch(type, set, count))
            {
                for (int p = 0; p < count; ++p) set.y[p] = y[p];
                launch_matvec_q8<false>(type, set, count, row_bytes, static_cast<int>(cols), quantized->device());
                CHECK_CUDA(cudaGetLastError());
                return;
            }
            const float* x = src.device();
            for (long t0 = 0; t0 < n; t0 += max_matvec_rows)
            {
                const int k = static_cast<int>(std::min<long>(max_matvec_rows, n - t0));
                for (int p = 0; p < count; ++p)
                    set.y[p] = y[p] + static_cast<size_t>(t0) * static_cast<size_t>(rows[p]);
                launch_matvec_rows(type, set, count, row_bytes, static_cast<int>(cols),
                    x + static_cast<size_t>(t0) * static_cast<size_t>(cols), k);
                CHECK_CUDA(cudaGetLastError());
            }
        }

        void gguf_matvec_swiglu (
            tensor& dest,
            tensor& work,
            const tensor& src,
            const tensor& gate_weights,
            const tensor& up_weights,
            int type,
            long rows,
            long cols,
            size_t row_bytes,
            const tensor* quantized
        )
        {
            DLIB_CASSERT(gguf_blocks::known_format(type) && rows > 0 && cols > 0);
            DLIB_CASSERT(static_cast<long long>(rows) <= std::numeric_limits<int>::max()
                && static_cast<long long>(cols) <= std::numeric_limits<int>::max());
            DLIB_CASSERT(row_bytes != 0 && row_bytes == gguf_blocks::row_bytes(type, cols));
            DLIB_CASSERT(src.size() % static_cast<size_t>(cols) == 0);
            DLIB_CASSERT(dest.size() == src.size() / static_cast<size_t>(cols) * static_cast<size_t>(rows)
                && work.size() == dest.size());
            DLIB_CASSERT(!quantized || (!is_same_object(dest, *quantized) && quantized->size()
                >= src.size() / static_cast<size_t>(cols) * gguf_blocks::quantized_floats(cols)));
            DLIB_CASSERT(!is_same_object(dest, src) && !is_same_object(work, src) && !is_same_object(dest, work));
            DLIB_CASSERT(!is_same_object(dest, gate_weights) && !is_same_object(dest, up_weights)
                && !is_same_object(work, gate_weights) && !is_same_object(work, up_weights));
            DLIB_CASSERT(gate_weights.size() * sizeof(float) >= static_cast<size_t>(rows) * row_bytes
                && up_weights.size() * sizeof(float) >= static_cast<size_t>(rows) * row_bytes);
            if (src.size() == 0) return;
            if (src.size() != static_cast<size_t>(cols))
            {
                // More rows than the paired kernels take: the two products, then their gate.
                gguf_matvec(dest, src, gate_weights, type, rows, cols, row_bytes, nullptr);
                gguf_matvec(work, src, up_weights, type, rows, cols, row_bytes, nullptr);
                silu_multiply(dest, work);
                return;
            }
            matvec_set set = {};
            set.w[0] = reinterpret_cast<const uint8_t*>(gate_weights.device());
            set.w[1] = reinterpret_cast<const uint8_t*>(up_weights.device());
            set.rows[0] = set.rows[1] = static_cast<int>(rows);
            if (quantized && integer_launch(type, set, 2))
            {
                set.y[0] = dest.device_write_only();
                launch_matvec_q8<true>(type, set, 2, row_bytes, static_cast<int>(cols), quantized->device());
                CHECK_CUDA(cudaGetLastError());
                return;
            }
            const float* x = src.device();
            set.y[0] = dest.device_write_only();
            launch_matvec<1, true>(type, set, 2, row_bytes, static_cast<int>(cols), x, 1);
            CHECK_CUDA(cudaGetLastError());
        }

    // ----------------------------------------------------------------------------------------

        struct gguf_launch_graphs::state
        {
            struct slot
            {
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                unsigned long long signature = 0;
            };

            std::vector<slot> slots;
            cudaStream_t stream = nullptr;
            // The stream the thread launched on before a recording or a routing.
            cudaStream_t outer = nullptr;
            bool on = false;
            bool recording = false;
            size_t current = 0;
            unsigned long long current_signature = 0;
            unsigned long long launches_before = 0;
            unsigned long long recorded = 0;
            unsigned long long replayed = 0;
            std::string failure;

            void forget(slot& sl)
            {
                if (sl.exec) cudaGraphExecDestroy(sl.exec);
                if (sl.graph) cudaGraphDestroy(sl.graph);
                sl = slot();
            }

            void forget_all()
            {
                for (slot& sl : slots) forget(sl);
            }

            // Turns the object off with the reason of the device, and takes its error so that the launches go on.
            bool refuse(const std::string& what, cudaError_t e)
            {
                failure = e == cudaSuccess ? what : what + ": " + cudaGetErrorString(e);
                cudaGetLastError();
                on = false;
                forget_all();
                return false;
            }
        };

        gguf_launch_graphs::gguf_launch_graphs() : s(new state())
        {
        }

        gguf_launch_graphs::~gguf_launch_graphs()
        {
            abort();
            s->forget_all();
            if (s->stream) cudaStreamDestroy(s->stream);
        }

        void gguf_launch_graphs::set_slots(size_t slots)
        {
            abort();
            s->forget_all();
            s->slots.assign(slots, state::slot());
        }

        void gguf_launch_graphs::enable(bool on)
        {
            if (on == s->on) return;
            if (!on)
            {
                abort();
                s->on = false;
                s->forget_all();
                return;
            }
            if (!s->stream)
            {
                // A blocking stream: the legacy default stream orders its work with the other work of the thread.
                const cudaError_t e = cudaStreamCreate(&s->stream);
                if (e != cudaSuccess)
                {
                    s->stream = nullptr;
                    s->refuse("no stream for the graphs of launches", e);
                    return;
                }
            }
            s->failure.clear();
            s->on = true;
        }

        bool gguf_launch_graphs::enabled() const
        {
            return s->on;
        }

        const std::string& gguf_launch_graphs::failure() const
        {
            return s->failure;
        }

        unsigned long long gguf_launch_graphs::recorded() const
        {
            return s->recorded;
        }

        unsigned long long gguf_launch_graphs::replayed() const
        {
            return s->replayed;
        }

        void gguf_launch_graphs::wait()
        {
            if (s->stream) CHECK_CUDA(cudaStreamSynchronize(s->stream));
        }

        bool gguf_launch_graphs::replay(size_t slot, unsigned long long signature)
        {
            if (!s->on || s->recording || slot >= s->slots.size()) return false;
            const state::slot& sl = s->slots[slot];
            if (!sl.exec || sl.signature != signature) return false;
            const cudaError_t e = cudaGraphLaunch(sl.exec, s->stream);
            if (e != cudaSuccess) return s->refuse("launch of a graph of launches", e);
            ++s->replayed;
            return true;
        }

        bool gguf_launch_graphs::begin(size_t slot, unsigned long long signature)
        {
            if (!s->on || s->recording || slot >= s->slots.size()) return false;
            s->forget(s->slots[slot]);
            /*
                The relaxed mode: the calls of the thread that do not launch on the stream, as a
                tensor that brings its device copy up to date, run at once without ending the
                recording.
            */
            const cudaError_t e = cudaStreamBeginCapture(s->stream, cudaStreamCaptureModeRelaxed);
            if (e != cudaSuccess) return s->refuse("recording of a sequence of launches", e);
            s->recording = true;
            s->current = slot;
            s->current_signature = signature;
            s->outer = launch_stream;
            launch_stream = s->stream;
            s->launches_before = launches_made;
            return true;
        }

        bool gguf_launch_graphs::end()
        {
            if (!s->recording) return false;
            launch_stream = s->outer;
            s->recording = false;
            const unsigned long long expected = launches_made - s->launches_before;
            cudaGraph_t graph = nullptr;
            cudaError_t e = cudaStreamEndCapture(s->stream, &graph);
            if (e != cudaSuccess || !graph) return s->refuse("end of the recording of a sequence of launches", e);
            // A launch that went to another stream ran at once, out of its place: the graph must hold them all.
            size_t nodes = 0;
            e = cudaGraphGetNodes(graph, nullptr, &nodes);
            if (e != cudaSuccess || nodes == 0 || nodes != expected)
            {
                cudaGraphDestroy(graph);
                if (e != cudaSuccess) return s->refuse("count of the launches of a recording", e);
                return s->refuse("a recording holds " + std::to_string(nodes) + " of the "
                    + std::to_string(expected) + " launches of its sequence", cudaSuccess);
            }
            cudaGraphExec_t exec = nullptr;
#if CUDART_VERSION >= 12000
            e = cudaGraphInstantiate(&exec, graph, 0);
#else
            e = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
#endif
            if (e != cudaSuccess)
            {
                cudaGraphDestroy(graph);
                return s->refuse("preparation of a graph of launches", e);
            }
            // The recording launched nothing: the graph runs the sequence for the call that recorded it.
            e = cudaGraphLaunch(exec, s->stream);
            if (e != cudaSuccess)
            {
                cudaGraphExecDestroy(exec);
                cudaGraphDestroy(graph);
                return s->refuse("first launch of a graph of launches", e);
            }
            state::slot& sl = s->slots[s->current];
            sl.graph = graph;
            sl.exec = exec;
            sl.signature = s->current_signature;
            ++s->recorded;
            return true;
        }

        void gguf_launch_graphs::abort()
        {
            if (!s->recording) return;
            launch_stream = s->outer;
            s->recording = false;
            cudaGraph_t graph = nullptr;
            if (cudaStreamEndCapture(s->stream, &graph) == cudaSuccess && graph) cudaGraphDestroy(graph);
            cudaGetLastError();
        }

        bool gguf_launch_graphs::route(bool on)
        {
            if (!on)
            {
                launch_stream = s->outer;
                return true;
            }
            if (!s->on || s->recording) return false;
            s->outer = launch_stream;
            launch_stream = s->stream;
            return true;
        }

        void gguf_dequantize (
            tensor& dest,
            const tensor& weights,
            int type,
            long first,
            long count,
            long cols,
            size_t row_bytes
        )
        {
            DLIB_CASSERT(gguf_blocks::known_format(type) && first >= 0 && count >= 0 && cols > 0);
            DLIB_CASSERT(row_bytes != 0 && row_bytes == gguf_blocks::row_bytes(type, cols));
            DLIB_CASSERT(!is_same_object(dest, weights));
            DLIB_CASSERT(dest.size() == static_cast<size_t>(count) * static_cast<size_t>(cols));
            DLIB_CASSERT(weights.size() * sizeof(float) >= static_cast<size_t>(first + count) * row_bytes);
            if (count == 0) return;
            launch_dequantize(type, reinterpret_cast<const uint8_t*>(weights.device()), row_bytes, first, count, cols,
                dest.device_write_only());
            CHECK_CUDA(cudaGetLastError());
        }

        void gguf_expand_tile (
            const tensor& weights,
            int type,
            long first,
            long count,
            long cols,
            size_t row_bytes,
            float* tile
        )
        {
            DLIB_CASSERT(gguf_blocks::known_format(type) && first >= 0 && count > 0 && cols > 0 && tile);
            DLIB_CASSERT(row_bytes != 0 && row_bytes == gguf_blocks::row_bytes(type, cols));
            DLIB_CASSERT(weights.size() * sizeof(float) >= static_cast<size_t>(first + count) * row_bytes);
            launch_dequantize(type, reinterpret_cast<const uint8_t*>(weights.device()), row_bytes, first, count, cols,
                tile);
            CHECK_CUDA(cudaGetLastError());
        }

        void gguf_expand_half_tile (
            const tensor& weights,
            int type,
            long first,
            long count,
            long cols,
            size_t row_bytes,
            uint16_t* tile,
            float* saturated
        )
        {
            DLIB_CASSERT(gguf_blocks::known_format(type) && first >= 0 && count > 0 && cols > 0 && tile && saturated);
            DLIB_CASSERT(row_bytes != 0 && row_bytes == gguf_blocks::row_bytes(type, cols));
            DLIB_CASSERT(weights.size() * sizeof(float) >= static_cast<size_t>(first + count) * row_bytes);
            launch_dequantize_half(type, reinterpret_cast<const uint8_t*>(weights.device()), row_bytes, first, count,
                cols, tile, saturated);
            CHECK_CUDA(cudaGetLastError());
        }

        void floats_to_halves (
            const float* src,
            uint16_t* dst,
            size_t n,
            float* saturated
        )
        {
            DLIB_CASSERT(src && dst && saturated);
            if (n == 0) return;
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((n + 255) / 256, 4096));
            floats_to_halves_kernel<<<blocks, 256, 0, next_launch()>>>(src, dst, n, saturated);
            CHECK_CUDA(cudaGetLastError());
        }

        void paged_kv_expand (
            const tensor& pages,
            const kv_page_layout& layout,
            long layer,
            const int32_t* table,
            long span,
            float* dst
        )
        {
            DLIB_CASSERT(layout.valid() && 0 <= layer && layer < layout.layers && table && dst);
            DLIB_CASSERT(span > 0 && span <= std::numeric_limits<int>::max());
            const size_t total = 2 * static_cast<size_t>(layout.heads) * static_cast<size_t>(span)
                * static_cast<size_t>(layout.head_dim);
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((total + 255) / 256, 16384));
            paged_kv_expand_kernel<<<blocks, 256, 0, next_launch()>>>(reinterpret_cast<const uint8_t*>(pages.device()),
                layout, static_cast<int>(layer), table, static_cast<int>(span), dst, total);
            CHECK_CUDA(cudaGetLastError());
        }

        void attention_queries (
            const float* queries,
            long q_heads,
            long tokens,
            long hd,
            bool rotate,
            float* dst
        )
        {
            DLIB_CASSERT(queries && dst && q_heads > 0 && tokens > 0 && hd > 0 && hd <= 4096);
            DLIB_CASSERT(static_cast<long long>(q_heads) * tokens <= std::numeric_limits<int>::max());
            attention_queries_kernel<<<static_cast<unsigned>(q_heads * tokens), 128,
                sizeof(float) * static_cast<size_t>(hd), next_launch()>>>(queries, static_cast<int>(q_heads),
                static_cast<int>(tokens), static_cast<int>(hd), rotate, dst);
            CHECK_CUDA(cudaGetLastError());
        }

        void attention_softmax (
            float* scores,
            long span,
            long rows,
            long tokens,
            long first_limit
        )
        {
            DLIB_CASSERT(scores && span > 0 && rows > 0 && tokens > 0 && first_limit > 0);
            DLIB_CASSERT(first_limit + tokens - 1 <= span && span <= std::numeric_limits<int>::max()
                && rows <= std::numeric_limits<int>::max());
            attention_softmax_kernel<<<static_cast<unsigned>(rows), softmax_threads, 0, next_launch()>>>(scores,
                static_cast<int>(span), static_cast<int>(tokens), static_cast<int>(first_limit));
            CHECK_CUDA(cudaGetLastError());
        }

        void rows_from_heads (
            const float* src,
            long heads,
            long tokens,
            long hd,
            float* dst
        )
        {
            DLIB_CASSERT(src && dst && heads > 0 && tokens > 0 && hd > 0);
            DLIB_CASSERT(heads <= std::numeric_limits<int>::max() && tokens <= std::numeric_limits<int>::max()
                && hd <= std::numeric_limits<int>::max());
            const size_t total = static_cast<size_t>(heads) * static_cast<size_t>(tokens) * static_cast<size_t>(hd);
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((total + 255) / 256, 4096));
            rows_from_heads_kernel<<<blocks, 256, 0, next_launch()>>>(src, static_cast<int>(heads),
                static_cast<int>(tokens), static_cast<int>(hd), dst, total);
            CHECK_CUDA(cudaGetLastError());
        }

        void add_rms_norm_rows (
            tensor& dest,
            tensor& x,
            const tensor& addend,
            float factor,
            const tensor& gamma,
            float eps
        )
        {
            const size_t width = gamma.size();
            DLIB_CASSERT(width > 0 && x.size() % width == 0 && dest.size() == x.size() && addend.size() == x.size()
                && eps >= 0);
            DLIB_CASSERT(!is_same_object(dest, x) && !is_same_object(dest, addend) && !is_same_object(x, addend));
            const size_t rows = x.size() / width;
            if (rows == 0) return;
            add_rms_norm_rows_kernel<<<static_cast<unsigned int>(rows), 256, 0, next_launch()>>>(x.device(),
                addend.device(), factor, gamma.device(), dest.device_write_only(), static_cast<int>(width), eps);
            CHECK_CUDA(cudaGetLastError());
        }

        void rms_norm_rows (
            tensor& dest,
            const tensor& src,
            const tensor& gamma,
            float eps
        )
        {
            const size_t width = gamma.size();
            DLIB_CASSERT(width > 0 && src.size() % width == 0 && dest.size() == src.size() && eps >= 0);
            const size_t rows = src.size() / width;
            if (rows == 0) return;
            // dest may be src: its memory is then read before it is written, by the same thread.
            float* y = is_same_object(dest, src) ? dest.device() : dest.device_write_only();
            const float* x = src.device();
            rms_norm_rows_kernel<<<static_cast<unsigned int>(rows), 256, 0, next_launch()>>>(x, gamma.device(), y,
                static_cast<int>(width), eps);
            CHECK_CUDA(cudaGetLastError());
        }

        void silu_multiply (
            tensor& gate,
            const tensor& up
        )
        {
            DLIB_CASSERT(gate.size() == up.size() && !is_same_object(gate, up));
            if (gate.size() == 0) return;
            // Every layer of a step calls it: no occupancy query of launch_kernel().
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((gate.size() + 255) / 256, 4096));
            silu_multiply_kernel<<<blocks, 256, 0, next_launch()>>>(gate.device(), up.device(), gate.size());
            CHECK_CUDA(cudaGetLastError());
        }

        void rope_rows (
            tensor& rows,
            const tensor& angles,
            long heads,
            long head_dim,
            long rope_dims,
            bool neox
        )
        {
            DLIB_CASSERT(heads > 0 && head_dim > 0 && rope_dims > 0 && rope_dims <= head_dim && rope_dims % 2 == 0);
            DLIB_CASSERT(angles.size() % static_cast<size_t>(rope_dims) == 0);
            const size_t n = angles.size() / static_cast<size_t>(rope_dims);
            DLIB_CASSERT(rows.size() == n * static_cast<size_t>(heads) * static_cast<size_t>(head_dim));
            DLIB_CASSERT(!is_same_object(rows, angles));
            const size_t pairs = n * static_cast<size_t>(heads) * static_cast<size_t>(rope_dims / 2);
            if (pairs == 0) return;
            // Every layer of a step calls it twice: no occupancy query of launch_kernel().
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((pairs + 255) / 256, 4096));
            rope_rows_kernel<<<blocks, 256, 0, next_launch()>>>(rows.device(), angles.device(), static_cast<int>(heads),
                static_cast<int>(head_dim), static_cast<int>(rope_dims), neox, pairs);
            CHECK_CUDA(cudaGetLastError());
        }

        void rope_rows (
            tensor& first_rows,
            long first_heads,
            tensor& second_rows,
            long second_heads,
            const tensor& angles,
            long head_dim,
            long rope_dims,
            bool neox
        )
        {
            DLIB_CASSERT(first_heads > 0 && second_heads > 0 && head_dim > 0 && rope_dims > 0 && rope_dims <= head_dim
                && rope_dims % 2 == 0);
            DLIB_CASSERT(angles.size() % static_cast<size_t>(rope_dims) == 0);
            const size_t n = angles.size() / static_cast<size_t>(rope_dims);
            DLIB_CASSERT(first_rows.size() == n * static_cast<size_t>(first_heads) * static_cast<size_t>(head_dim)
                && second_rows.size() == n * static_cast<size_t>(second_heads) * static_cast<size_t>(head_dim));
            DLIB_CASSERT(!is_same_object(first_rows, angles) && !is_same_object(second_rows, angles)
                && !is_same_object(first_rows, second_rows));
            const size_t half = static_cast<size_t>(rope_dims / 2);
            const size_t first_pairs = n * static_cast<size_t>(first_heads) * half;
            const size_t pairs = first_pairs + n * static_cast<size_t>(second_heads) * half;
            if (pairs == 0) return;
            // Every layer of a step calls it: no occupancy query of launch_kernel().
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((pairs + 255) / 256, 4096));
            rope_rows_pair_kernel<<<blocks, 256, 0, next_launch()>>>(first_rows.device(), static_cast<int>(first_heads),
                first_pairs, second_rows.device(), static_cast<int>(second_heads), angles.device(),
                static_cast<int>(head_dim), static_cast<int>(rope_dims), neox, pairs);
            CHECK_CUDA(cudaGetLastError());
        }

        void paged_kv_store (
            tensor& pages,
            const kv_page_layout& layout,
            long layer,
            const tensor& keys,
            const tensor& values,
            const tensor& slots
        )
        {
            DLIB_CASSERT(layout.valid() && 0 <= layer && layer < layout.layers);
            DLIB_CASSERT(layout.head_dim <= 4096 && layout.heads <= 65535);
            const size_t n = slots.size();
            const size_t width = static_cast<size_t>(layout.heads) * static_cast<size_t>(layout.head_dim);
            DLIB_CASSERT(keys.size() == n * width && values.size() == n * width);
            DLIB_CASSERT(!is_same_object(pages, keys) && !is_same_object(pages, values)
                && !is_same_object(pages, slots));
            DLIB_CASSERT(n <= 65535);
            if (n == 0) return;
            const dim3 blocks(static_cast<unsigned>(n), static_cast<unsigned>(layout.heads), 2);
            paged_kv_store_kernel<<<blocks, 128, sizeof(float) * static_cast<size_t>(layout.head_dim), next_launch()>>>(
                reinterpret_cast<uint8_t*>(pages.device()), layout, static_cast<int>(layer), keys.device(),
                values.device(), reinterpret_cast<const int32_t*>(slots.device()));
            CHECK_CUDA(cudaGetLastError());
        }

        void paged_kv_gather (
            tensor& dest,
            const tensor& pages,
            const kv_page_layout& layout,
            const tensor& slots
        )
        {
            DLIB_CASSERT(layout.valid());
            const size_t n = slots.size();
            const size_t total = n * 2 * static_cast<size_t>(layout.layers) * static_cast<size_t>(layout.heads)
                * layout.row_bytes();
            DLIB_CASSERT(dest.size() * sizeof(float) >= total);
            DLIB_CASSERT(!is_same_object(dest, pages) && !is_same_object(dest, slots));
            if (total == 0) return;
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((total + 255) / 256, 4096));
            paged_kv_gather_kernel<<<blocks, 256, 0, next_launch()>>>(reinterpret_cast<uint8_t*>(dest.device()),
                reinterpret_cast<const uint8_t*>(pages.device()), layout,
                reinterpret_cast<const int32_t*>(slots.device()), total);
            CHECK_CUDA(cudaGetLastError());
        }

        void paged_attention (
            tensor& out,
            const tensor& queries,
            long q_heads,
            float scale,
            const tensor& pages,
            const kv_page_layout& layout,
            long layer,
            const tensor& tokens,
            const tensor& tables,
            long span
        )
        {
            DLIB_CASSERT(layout.valid() && 0 <= layer && layer < layout.layers);
            const long hd = layout.head_dim;
            DLIB_CASSERT(hd == 32 || hd == 64 || hd == 96 || hd == 128 || hd == 256);
            DLIB_CASSERT(q_heads > 0 && q_heads % layout.heads == 0 && tokens.size() % 2 == 0);
            const size_t n = tokens.size() / 2;
            const size_t width = static_cast<size_t>(q_heads) * static_cast<size_t>(hd);
            DLIB_CASSERT(queries.size() == n * width && out.size() == n * width);
            DLIB_CASSERT(!is_same_object(out, queries) && !is_same_object(out, pages) && !is_same_object(out, tokens)
                && !is_same_object(out, tables));
            DLIB_CASSERT(n <= 65535 && span > 0 && span <= std::numeric_limits<int>::max());
            if (n == 0) return;
            const long rep = q_heads / layout.heads;
            const long groups = (rep + attention_heads - 1) / attention_heads;
            DLIB_CASSERT(layout.heads * groups <= 65535);
            /*
                The blocks of the tokens and heads alone may leave most of the card idle, as in the
                generation of a single answer: the positions are then split into parts of 128
                positions at least, so that the blocks fill the multiprocessors four times.
            */
            const long units = static_cast<long>(n) * layout.heads * groups;
            const long target = 4L * multiprocessors();
            long parts = units >= target ? 1 : (target + units - 1) / units;
            parts = std::max(1L, std::min(parts, (span + 127) / 128));
            std::unique_lock<std::mutex> lock;
            float* partial = nullptr;
            if (parts > 1)
            {
                lock = std::unique_lock<std::mutex>(partial_buffers().m);
                partial = partial_sums(lock, sizeof(float) * n * static_cast<size_t>(q_heads)
                    * static_cast<size_t>(parts) * static_cast<size_t>(hd + 2));
            }
            const dim3 blocks(static_cast<unsigned>(parts), static_cast<unsigned>(layout.heads * groups),
                static_cast<unsigned>(n));
            const uint8_t* p = reinterpret_cast<const uint8_t*>(pages.device());
            const int32_t* tk = reinterpret_cast<const int32_t*>(tokens.device());
            const int32_t* tb = reinterpret_cast<const int32_t*>(tables.device());
            float* o = out.device_write_only();
            const int qh = static_cast<int>(q_heads);
            const int li = static_cast<int>(layer);
            const int np = static_cast<int>(parts);
            switch (hd)
            {
            case 32: launch_attention<1>(layout.q8, blocks, p, layout, li, queries.device(), qh, scale, tk, tb, np, o,
                partial); break;
            case 64: launch_attention<2>(layout.q8, blocks, p, layout, li, queries.device(), qh, scale, tk, tb, np, o,
                partial); break;
            case 96: launch_attention<3>(layout.q8, blocks, p, layout, li, queries.device(), qh, scale, tk, tb, np, o,
                partial); break;
            case 128: launch_attention<4>(layout.q8, blocks, p, layout, li, queries.device(), qh, scale, tk, tb, np, o,
                partial); break;
            default: launch_attention<8>(layout.q8, blocks, p, layout, li, queries.device(), qh, scale, tk, tb, np, o,
                partial); break;
            }
            CHECK_CUDA(cudaGetLastError());
            if (parts > 1)
            {
                paged_attention_merge_kernel<<<static_cast<unsigned>(n * static_cast<size_t>(q_heads)), 128, 0,
                    next_launch()>>>(partial, np, static_cast<int>(hd), o);
                CHECK_CUDA(cudaGetLastError());
            }
        }

    // ----------------------------------------------------------------------------------------

        void expert_routes (
            tensor& picks,
            tensor& weights,
            const tensor& logits,
            const tensor& bias,
            long top_k,
            bool normalize,
            float scale
        )
        {
            const long experts = static_cast<long>(bias.size());
            DLIB_CASSERT(experts > 0 && experts <= max_route_experts);
            DLIB_CASSERT(logits.size() % static_cast<size_t>(experts) == 0);
            DLIB_CASSERT(top_k > 0 && top_k <= experts && top_k <= max_route_picks);
            const size_t n = logits.size() / static_cast<size_t>(experts);
            DLIB_CASSERT(picks.size() == n * static_cast<size_t>(top_k) && weights.size() == picks.size());
            DLIB_CASSERT(!is_same_object(picks, weights) && !is_same_object(picks, logits)
                && !is_same_object(weights, logits) && !is_same_object(picks, bias)
                && !is_same_object(weights, bias));
            if (n == 0) return;
            DLIB_CASSERT(n <= static_cast<size_t>(std::numeric_limits<int>::max()));
            // A block per token, of 256 threads: the first top_k of them write its experts.
            expert_routes_kernel<<<static_cast<unsigned>(n), 256, 0, next_launch()>>>(logits.device(), bias.device(),
                static_cast<int>(experts), static_cast<int>(top_k), normalize, scale,
                reinterpret_cast<int32_t*>(picks.device_write_only()), weights.device_write_only());
            CHECK_CUDA(cudaGetLastError());
        }

        void gguf_matvec_picked (
            tensor& dest,
            const tensor& src,
            const tensor& weights,
            int type,
            long rows,
            long cols,
            size_t row_bytes,
            const tensor& picks,
            long per_row
        )
        {
            DLIB_CASSERT(gguf_blocks::known_format(type) && rows > 0 && cols > 0 && per_row > 0);
            DLIB_CASSERT(static_cast<long long>(rows) <= std::numeric_limits<int>::max()
                && static_cast<long long>(cols) <= std::numeric_limits<int>::max()
                && static_cast<long long>(per_row) <= std::numeric_limits<int>::max());
            DLIB_CASSERT(row_bytes != 0 && row_bytes == gguf_blocks::row_bytes(type, cols));
            DLIB_CASSERT(!is_same_object(dest, src) && !is_same_object(dest, weights) && !is_same_object(dest, picks));
            const size_t count = picks.size();
            DLIB_CASSERT(count % static_cast<size_t>(per_row) == 0);
            DLIB_CASSERT(count <= static_cast<size_t>(std::numeric_limits<int>::max()));
            DLIB_CASSERT(src.size() == count / static_cast<size_t>(per_row) * static_cast<size_t>(cols));
            DLIB_CASSERT(dest.size() == count * static_cast<size_t>(rows));
            DLIB_CASSERT(weights.size() * sizeof(float) >= static_cast<size_t>(rows) * row_bytes);
            // Words of four bytes hold the nibbles of Q4_K (gguf_blocks::lane_products()).
            DLIB_CASSERT(type != gguf_blocks::q4_K || (static_cast<size_t>(rows) * row_bytes) % 4 == 0);
            if (count == 0) return;
            const uint8_t* w = reinterpret_cast<const uint8_t*>(weights.device());
            const float* x = src.device();
            const int32_t* pk = reinterpret_cast<const int32_t*>(picks.device());
            float* y = dest.device_write_only();
            const long blocks_per_pick = (rows + warps_per_block - 1) / warps_per_block;
            const long step = std::max(1L, max_picked_blocks / blocks_per_pick);
            const long total = static_cast<long>(count);
            for (long first = 0; first < total; first += step)
            {
                const long k = std::min(step, total - first);
                launch_matvec_picked(type, w, row_bytes, static_cast<int>(rows), static_cast<int>(cols), x,
                    pk + first, static_cast<int>(first), static_cast<int>(k), static_cast<int>(per_row),
                    y + static_cast<size_t>(first) * static_cast<size_t>(rows));
                CHECK_CUDA(cudaGetLastError());
            }
        }

        void squared_relu (
            tensor& x
        )
        {
            if (x.size() == 0) return;
            // Every layer of a step calls it: no occupancy query of launch_kernel().
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((x.size() + 255) / 256, 4096));
            squared_relu_kernel<<<blocks, 256, 0, next_launch()>>>(x.device(), x.size());
            CHECK_CUDA(cudaGetLastError());
        }

        void mix_rows (
            tensor& dest,
            const tensor& src,
            const tensor& weights,
            long per_row
        )
        {
            DLIB_CASSERT(per_row > 0 && static_cast<long long>(per_row) <= std::numeric_limits<int>::max());
            DLIB_CASSERT(weights.size() % static_cast<size_t>(per_row) == 0);
            const size_t n = weights.size() / static_cast<size_t>(per_row);
            DLIB_CASSERT(!is_same_object(dest, src) && !is_same_object(dest, weights));
            if (n == 0)
            {
                DLIB_CASSERT(dest.size() == 0 && src.size() == 0);
                return;
            }
            DLIB_CASSERT(dest.size() % n == 0);
            const size_t width = dest.size() / n;
            DLIB_CASSERT(src.size() == weights.size() * width);
            if (width == 0) return;
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((dest.size() + 255) / 256, 4096));
            mix_rows_kernel<<<blocks, 256, 0, next_launch()>>>(src.device(), weights.device(),
                static_cast<int>(per_row), width, dest.device_write_only(), dest.size());
            CHECK_CUDA(cudaGetLastError());
        }

        void expert_select (
            tensor& picks,
            tensor& weights,
            const tensor& scores,
            const tensor& bias,
            long top_k,
            bool normalize,
            float scale
        )
        {
            const long experts = static_cast<long>(bias.size());
            DLIB_CASSERT(experts > 0 && experts <= max_route_experts);
            DLIB_CASSERT(scores.size() % static_cast<size_t>(experts) == 0);
            DLIB_CASSERT(top_k > 0 && top_k <= experts && top_k <= max_route_picks);
            const size_t n = scores.size() / static_cast<size_t>(experts);
            DLIB_CASSERT(picks.size() == n * static_cast<size_t>(top_k) && weights.size() == picks.size());
            DLIB_CASSERT(!is_same_object(picks, weights) && !is_same_object(picks, scores)
                && !is_same_object(weights, scores) && !is_same_object(picks, bias)
                && !is_same_object(weights, bias));
            if (n == 0) return;
            DLIB_CASSERT(n <= static_cast<size_t>(std::numeric_limits<int>::max()));
            expert_select_kernel<<<static_cast<unsigned>(n), 256, 0, next_launch()>>>(scores.device(), bias.device(),
                static_cast<int>(experts), static_cast<int>(top_k), normalize, scale,
                reinterpret_cast<int32_t*>(picks.device_write_only()), weights.device_write_only());
            CHECK_CUDA(cudaGetLastError());
        }

        void expert_select_gradient (
            tensor& scores_grad,
            const tensor& weights_grad,
            const tensor& scores,
            const tensor& picks,
            const tensor& balance,
            bool normalize,
            float scale
        )
        {
            DLIB_CASSERT(have_same_dimensions(scores_grad, scores) && picks.size() == weights_grad.size());
            DLIB_CASSERT(!is_same_object(scores_grad, weights_grad) && !is_same_object(scores_grad, scores)
                && !is_same_object(scores_grad, picks) && !is_same_object(scores_grad, balance));
            const size_t total = scores.size();
            if (total == 0)
            {
                DLIB_CASSERT(picks.size() == 0);
                return;
            }
            const size_t n = static_cast<size_t>(scores.num_samples());
            DLIB_CASSERT(n > 0 && total % n == 0 && picks.size() % n == 0);
            const size_t experts = total / n;
            const size_t top_k = picks.size() / n;
            DLIB_CASSERT(balance.size() == 0 || balance.size() == experts);
            DLIB_CASSERT(top_k > 0 && top_k <= static_cast<size_t>(max_route_picks) && top_k <= experts);
            DLIB_CASSERT(n <= static_cast<size_t>(std::numeric_limits<int>::max())
                && experts <= static_cast<size_t>(std::numeric_limits<int>::max()));
            expert_select_gradient_kernel<<<static_cast<unsigned>(n), 256, 0, next_launch()>>>(
                scores_grad.device_write_only(), weights_grad.device(), scores.device(),
                reinterpret_cast<const int32_t*>(picks.device()), balance.size() ? balance.device() : nullptr,
                static_cast<int>(experts), static_cast<int>(top_k), normalize, scale);
            CHECK_CUDA(cudaGetLastError());
        }

        void gather_rows (
            tensor& dest,
            const tensor& src,
            const tensor& index
        )
        {
            DLIB_CASSERT(!is_same_object(dest, src) && !is_same_object(dest, index));
            const size_t m = index.size();
            if (m == 0)
            {
                DLIB_CASSERT(dest.size() == 0);
                return;
            }
            DLIB_CASSERT(dest.size() % m == 0);
            const size_t w = dest.size() / m;
            DLIB_CASSERT(w > 0 && src.size() % w == 0);
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((dest.size() + 255) / 256, 4096));
            gather_rows_kernel<<<blocks, 256, 0, next_launch()>>>(dest.device_write_only(), src.device(),
                reinterpret_cast<const int32_t*>(index.device()), w, dest.size());
            CHECK_CUDA(cudaGetLastError());
        }

        void scatter_add_rows (
            tensor& dest,
            const tensor& src,
            const tensor& index
        )
        {
            DLIB_CASSERT(!is_same_object(dest, src) && !is_same_object(dest, index));
            const size_t m = index.size();
            if (m == 0)
            {
                DLIB_CASSERT(src.size() == 0);
                return;
            }
            DLIB_CASSERT(src.size() % m == 0);
            const size_t w = src.size() / m;
            DLIB_CASSERT(w > 0 && dest.size() % w == 0);
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((src.size() + 255) / 256, 4096));
            scatter_add_rows_kernel<<<blocks, 256, 0, next_launch()>>>(dest.device(), src.device(),
                reinterpret_cast<const int32_t*>(index.device()), w, src.size());
            CHECK_CUDA(cudaGetLastError());
        }

        void mix_rows_gradient (
            tensor& src_grad,
            tensor& weights_grad,
            const tensor& gradient_input,
            const tensor& src,
            const tensor& weights,
            long per_row
        )
        {
            DLIB_CASSERT(per_row > 0 && static_cast<long long>(per_row) <= std::numeric_limits<int>::max());
            DLIB_CASSERT(weights.size() % static_cast<size_t>(per_row) == 0);
            DLIB_CASSERT(have_same_dimensions(src_grad, src) && have_same_dimensions(weights_grad, weights));
            DLIB_CASSERT(!is_same_object(src_grad, weights_grad));
            const size_t n = weights.size() / static_cast<size_t>(per_row);
            if (n == 0) return;
            DLIB_CASSERT(gradient_input.size() % n == 0);
            const size_t width = gradient_input.size() / n;
            DLIB_CASSERT(src.size() == weights.size() * width);
            if (width == 0) return;
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((src.size() + 255) / 256, 4096));
            mix_rows_grad_src_kernel<<<blocks, 256, 0, next_launch()>>>(src_grad.device_write_only(),
                gradient_input.device(), weights.device(), static_cast<int>(per_row), width, src.size());
            CHECK_CUDA(cudaGetLastError());
            const unsigned wblocks = static_cast<unsigned>(std::min<size_t>((weights.size() + 255) / 256, 4096));
            mix_rows_grad_weights_kernel<<<wblocks, 256, 0, next_launch()>>>(weights_grad.device_write_only(),
                gradient_input.device(), src.device(), static_cast<int>(per_row), width, weights.size());
            CHECK_CUDA(cudaGetLastError());
        }

        void squared_relu_gradient (
            tensor& grad,
            const tensor& dest,
            const tensor& gradient_input
        )
        {
            DLIB_CASSERT(have_same_dimensions(dest, gradient_input) && have_same_dimensions(dest, grad));
            if (dest.size() == 0) return;
            const bool assign = is_same_object(grad, gradient_input);
            const unsigned blocks = static_cast<unsigned>(std::min<size_t>((dest.size() + 255) / 256, 4096));
            squared_relu_grad_kernel<<<blocks, 256, 0, next_launch()>>>(grad.device(), dest.device(),
                gradient_input.device(), assign, dest.size());
            CHECK_CUDA(cudaGetLastError());
        }

    // ----------------------------------------------------------------------------------------

    }
}
