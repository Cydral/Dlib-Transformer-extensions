// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef DLIB_GGUF_BLOCKS_H_
#define DLIB_GGUF_BLOCKS_H_

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#define DLIB_GGUF_HD __host__ __device__ __forceinline__
#else
#define DLIB_GGUF_HD inline
#endif

// The loops of the decoders are unrolled in the kernels, so that their values stay in registers.
#if defined(__CUDA_ARCH__)
#define DLIB_GGUF_UNROLL _Pragma("unroll")
#else
#define DLIB_GGUF_UNROLL
#endif

namespace dlib
{
    /*!
        The arithmetic of the products of tt::gguf_gemm() on a device, which the function
        documents (tensor_tools.h).
    !*/
    enum class gguf_precision : int
    {
        single = 0,     // weights and activations as floats, sums in single precision
        tf32 = 1,       // the floats rounded to 10 bits of mantissa by the tensor cores, sums in single precision
        half = 2        // weights and activations rounded to half precision, sums in single precision
    };

    namespace gguf_blocks
    {
        /*!
            The weight formats of GGUF files that tt::gguf_matvec() and tt::gguf_dequantize()
            read in place, numbered as ggml_type (data_io/gguf_reader.h) numbers them.

            Every function below decodes a row of a weight matrix by groups of 32 consecutive
            values: a legacy format holds one group per block, a k-quant eight groups per
            super-block of 256 values, and a floating format any number of them.  The same
            code runs on the processor and, compiled by nvcc, in the kernels of the device, so
            that both decode the bytes of a file the same way.  Every read is a read of bytes:
            the blocks of most formats do not start on a multiple of four bytes.
        !*/
        enum : int
        {
            f32 = 0, f16 = 1,
            q4_0 = 2, q4_1 = 3, q5_0 = 6, q5_1 = 7, q8_0 = 8,
            q4_K = 12, q5_K = 13, q6_K = 14,
            iq4_nl = 20, bf16 = 30
        };

        // The values of one group.
        enum : long { group_size = 32 };

        DLIB_GGUF_HD bool known_format(int type)
        {
            switch (type)
            {
            case f32: case f16: case bf16:
            case q4_0: case q4_1: case q5_0: case q5_1: case q8_0: case iq4_nl:
            case q4_K: case q5_K: case q6_K:
                return true;
            default:
                return false;
            }
        }

        /*!
            ensures
                - Returns the bytes of a row of cols values in the format type, or 0 when the
                  format is not one of the above or cols does not fill its blocks.  The floating
                  formats need whole groups too.
        !*/
        DLIB_GGUF_HD size_t row_bytes(int type, long cols)
        {
            if (cols <= 0 || cols % 32 != 0) return 0;
            const size_t c = static_cast<size_t>(cols);
            switch (type)
            {
            case f32: return 4 * c;
            case f16: case bf16: return 2 * c;
            case q4_0: case iq4_nl: return c / 32 * 18;
            case q4_1: return c / 32 * 20;
            case q5_0: return c / 32 * 22;
            case q5_1: return c / 32 * 24;
            case q8_0: return c / 32 * 34;
            case q4_K: return cols % 256 == 0 ? c / 256 * 144 : 0;
            case q5_K: return cols % 256 == 0 ? c / 256 * 176 : 0;
            case q6_K: return cols % 256 == 0 ? c / 256 * 210 : 0;
            default: return 0;
            }
        }

        DLIB_GGUF_HD uint32_t read_u16(const uint8_t* p)
        {
            return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
        }

        DLIB_GGUF_HD uint32_t read_u32(const uint8_t* p)
        {
            return read_u16(p) | (read_u16(p + 2) << 16);
        }

        DLIB_GGUF_HD float bits_to_float(uint32_t bits)
        {
#if defined(__CUDA_ARCH__)
            return __uint_as_float(bits);
#else
            float f;
            std::memcpy(&f, &bits, sizeof(f));
            return f;
#endif
        }

        // The IEEE half precision value whose bits are h, subnormals included.
        DLIB_GGUF_HD float half_to_float(uint32_t h)
        {
#if defined(__CUDA_ARCH__)
            return __half2float(__ushort_as_half(static_cast<unsigned short>(h)));
#else
            const uint32_t sign = (h & 0x8000u) << 16;
            const uint32_t exp = (h >> 10) & 0x1Fu;
            uint32_t mant = h & 0x3FFu;
            uint32_t bits;
            if (exp == 0)
            {
                if (mant == 0)
                {
                    bits = sign;
                }
                else
                {
                    // A subnormal: (1 + m / 1024) * 2^(-14 - e) once normalized.
                    uint32_t e = 0;
                    while ((mant & 0x400u) == 0)
                    {
                        mant <<= 1;
                        ++e;
                    }
                    bits = sign | ((127 - 14 - e) << 23) | ((mant & 0x3FFu) << 13);
                }
            }
            else if (exp == 0x1Fu)
            {
                bits = sign | 0x7F800000u | (mant << 13);
            }
            else
            {
                bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
            }
            return bits_to_float(bits);
#endif
        }

        DLIB_GGUF_HD float read_half(const uint8_t* p)
        {
            return half_to_float(read_u16(p));
        }

        // The 6-bit scale and minimum of sub-block j of a Q4_K or Q5_K super-block.
        DLIB_GGUF_HD void scale_min_k4(int j, const uint8_t* q, int& sc, int& mn)
        {
            if (j < 4)
            {
                sc = q[j] & 63;
                mn = q[j + 4] & 63;
            }
            else
            {
                sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
                mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
            }
        }

        /*!
            requires
                - row points to the bytes of a row in the format TYPE
                - g < the number of values of the row / 32
            ensures
                - v[i] == the value i of group g of the row, for i < 32.
        !*/
        template <int TYPE>
        DLIB_GGUF_HD void decode_group(const uint8_t* row, long g, float* v);

        template <>
        DLIB_GGUF_HD void decode_group<f32>(const uint8_t* row, long g, float* v)
        {
            const uint8_t* p = row + g * 128;
            DLIB_GGUF_UNROLL
            for (int i = 0; i < 32; ++i) v[i] = bits_to_float(read_u32(p + 4 * i));
        }

        template <>
        DLIB_GGUF_HD void decode_group<f16>(const uint8_t* row, long g, float* v)
        {
            const uint8_t* p = row + g * 64;
            DLIB_GGUF_UNROLL
            for (int i = 0; i < 32; ++i) v[i] = read_half(p + 2 * i);
        }

        template <>
        DLIB_GGUF_HD void decode_group<bf16>(const uint8_t* row, long g, float* v)
        {
            const uint8_t* p = row + g * 64;
            DLIB_GGUF_UNROLL
            for (int i = 0; i < 32; ++i) v[i] = bits_to_float(read_u16(p + 2 * i) << 16);
        }

        template <>
        DLIB_GGUF_HD void decode_group<q4_0>(const uint8_t* row, long g, float* v)
        {
            const uint8_t* p = row + g * 18;
            const float d = read_half(p);
            const uint8_t* qs = p + 2;
            DLIB_GGUF_UNROLL
            for (int j = 0; j < 16; ++j)
            {
                v[j] = static_cast<float>((qs[j] & 0x0F) - 8) * d;
                v[j + 16] = static_cast<float>((qs[j] >> 4) - 8) * d;
            }
        }

        template <>
        DLIB_GGUF_HD void decode_group<q4_1>(const uint8_t* row, long g, float* v)
        {
            const uint8_t* p = row + g * 20;
            const float d = read_half(p);
            const float m = read_half(p + 2);
            const uint8_t* qs = p + 4;
            DLIB_GGUF_UNROLL
            for (int j = 0; j < 16; ++j)
            {
                v[j] = static_cast<float>(qs[j] & 0x0F) * d + m;
                v[j + 16] = static_cast<float>(qs[j] >> 4) * d + m;
            }
        }

        template <>
        DLIB_GGUF_HD void decode_group<q5_0>(const uint8_t* row, long g, float* v)
        {
            const uint8_t* p = row + g * 22;
            const float d = read_half(p);
            const uint32_t qh = read_u32(p + 2);
            const uint8_t* qs = p + 6;
            DLIB_GGUF_UNROLL
            for (int j = 0; j < 16; ++j)
            {
                const int h0 = static_cast<int>(((qh >> j) << 4) & 0x10u);
                const int h1 = static_cast<int>((qh >> (j + 12)) & 0x10u);
                v[j] = static_cast<float>(((qs[j] & 0x0F) | h0) - 16) * d;
                v[j + 16] = static_cast<float>(((qs[j] >> 4) | h1) - 16) * d;
            }
        }

        template <>
        DLIB_GGUF_HD void decode_group<q5_1>(const uint8_t* row, long g, float* v)
        {
            const uint8_t* p = row + g * 24;
            const float d = read_half(p);
            const float m = read_half(p + 2);
            const uint32_t qh = read_u32(p + 4);
            const uint8_t* qs = p + 8;
            DLIB_GGUF_UNROLL
            for (int j = 0; j < 16; ++j)
            {
                const int h0 = static_cast<int>(((qh >> j) << 4) & 0x10u);
                const int h1 = static_cast<int>((qh >> (j + 12)) & 0x10u);
                v[j] = static_cast<float>((qs[j] & 0x0F) | h0) * d + m;
                v[j + 16] = static_cast<float>((qs[j] >> 4) | h1) * d + m;
            }
        }

        template <>
        DLIB_GGUF_HD void decode_group<q8_0>(const uint8_t* row, long g, float* v)
        {
            const uint8_t* p = row + g * 34;
            const float d = read_half(p);
            DLIB_GGUF_UNROLL
            for (int j = 0; j < 32; ++j) v[j] = static_cast<float>(static_cast<int8_t>(p[2 + j])) * d;
        }

        /*
            The non-linear value of IQ4_NL that nibble q selects, among -127, -104, -83, -65,
            -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89 and 113.  The values are packed four
            per word, so that a kernel keeps them in registers instead of a table in memory.
        */
        DLIB_GGUF_HD int iq4_nl_value(uint32_t q)
        {
            const uint32_t word = q < 8 ? (q < 4 ? 0xBFAD9881u : 0xF6EADDCFu) : (q < 12 ? 0x26190D01u : 0x71594535u);
            return static_cast<int>(static_cast<int8_t>(static_cast<uint8_t>(word >> (8 * (q & 3)))));
        }

        template <>
        DLIB_GGUF_HD void decode_group<iq4_nl>(const uint8_t* row, long g, float* v)
        {
            const uint8_t* p = row + g * 18;
            const float d = read_half(p);
            const uint8_t* qs = p + 2;
            DLIB_GGUF_UNROLL
            for (int j = 0; j < 16; ++j)
            {
                v[j] = d * static_cast<float>(iq4_nl_value(qs[j] & 0x0Fu));
                v[j + 16] = d * static_cast<float>(iq4_nl_value(static_cast<uint32_t>(qs[j]) >> 4));
            }
        }

        /*
            A Q4_K super-block: d and dmin in half precision, the twelve bytes of the eight
            6-bit scales and minimums, then 128 bytes of nibbles.  Groups 2c and 2c + 1 share
            the 32 bytes c, the low nibbles for the first and the high ones for the second.
        */
        template <>
        DLIB_GGUF_HD void decode_group<q4_K>(const uint8_t* row, long g, float* v)
        {
            const uint8_t* p = row + (g >> 3) * 144;
            const int j = static_cast<int>(g & 7);
            const float d = read_half(p);
            const float dmin = read_half(p + 2);
            int sc, mn;
            scale_min_k4(j, p + 4, sc, mn);
            const float scale = d * static_cast<float>(sc);
            const float minimum = dmin * static_cast<float>(mn);
            const uint8_t* qs = p + 16 + (j >> 1) * 32;
            const int shift = (j & 1) * 4;
            DLIB_GGUF_UNROLL
            for (int l = 0; l < 32; ++l) v[l] = scale * static_cast<float>((qs[l] >> shift) & 0x0F) - minimum;
        }

        // A Q5_K super-block: as Q4_K, with the fifth bit of the 256 values in 32 bytes before the nibbles.
        template <>
        DLIB_GGUF_HD void decode_group<q5_K>(const uint8_t* row, long g, float* v)
        {
            const uint8_t* p = row + (g >> 3) * 176;
            const int j = static_cast<int>(g & 7);
            const float d = read_half(p);
            const float dmin = read_half(p + 2);
            int sc, mn;
            scale_min_k4(j, p + 4, sc, mn);
            const float scale = d * static_cast<float>(sc);
            const float minimum = dmin * static_cast<float>(mn);
            const uint8_t* qh = p + 16;
            const uint8_t* qs = p + 48 + (j >> 1) * 32;
            const int shift = (j & 1) * 4;
            const uint32_t bit = 1u << j;
            DLIB_GGUF_UNROLL
            for (int l = 0; l < 32; ++l)
            {
                const int q = ((qs[l] >> shift) & 0x0F) + ((qh[l] & bit) ? 16 : 0);
                v[l] = scale * static_cast<float>(q) - minimum;
            }
        }

        /*
            A Q6_K super-block: 128 bytes of low nibbles, 64 bytes of high bit pairs, sixteen
            8-bit scales of 16 values each, then d in half precision.  Each half of 128 values
            takes 64 bytes of nibbles, 32 bytes of bit pairs and 8 scales; its four groups of 32
            values take the low nibbles of the first and second 32 bytes, then their high
            nibbles, with the bit pairs 0, 2, 4 and 6 of the same 32 bytes.
        */
        template <>
        DLIB_GGUF_HD void decode_group<q6_K>(const uint8_t* row, long g, float* v)
        {
            const uint8_t* p = row + (g >> 3) * 210;
            const int j = static_cast<int>(g & 7);
            const int half = j >> 2;
            const int k = j & 3;
            const uint8_t* ql = p + half * 64 + (k & 1) * 32;
            const uint8_t* qh = p + 128 + half * 32;
            const uint8_t* sc = p + 192 + half * 8 + 2 * k;
            const float d = read_half(p + 208);
            const int low_shift = (k >> 1) * 4;
            const int high_shift = 2 * k;
            DLIB_GGUF_UNROLL
            for (int l = 0; l < 32; ++l)
            {
                const int q = (((ql[l] >> low_shift) & 0x0F) | (((qh[l] >> high_shift) & 3) << 4)) - 32;
                v[l] = d * static_cast<float>(static_cast<int8_t>(sc[l >> 4])) * static_cast<float>(q);
            }
        }

        /*!
            requires
                - known_format(type) == true
            ensures
                - Decodes group g of the row in v, as decode_group<type>() does: the dispatch of
                  the processor code, whose kernels instantiate the templates themselves.
        !*/
        inline void decode_group(int type, const uint8_t* row, long g, float* v)
        {
            switch (type)
            {
            case f32: decode_group<f32>(row, g, v); break;
            case f16: decode_group<f16>(row, g, v); break;
            case bf16: decode_group<bf16>(row, g, v); break;
            case q4_0: decode_group<q4_0>(row, g, v); break;
            case q4_1: decode_group<q4_1>(row, g, v); break;
            case q5_0: decode_group<q5_0>(row, g, v); break;
            case q5_1: decode_group<q5_1>(row, g, v); break;
            case q8_0: decode_group<q8_0>(row, g, v); break;
            case iq4_nl: decode_group<iq4_nl>(row, g, v); break;
            case q4_K: decode_group<q4_K>(row, g, v); break;
            case q5_K: decode_group<q5_K>(row, g, v); break;
            case q6_K: decode_group<q6_K>(row, g, v); break;
            default: break;
            }
        }

        /*!
            requires
                - TYPE == q4_K or TYPE == q6_K
                - p points to a super-block of 256 values in the format TYPE, on 4 bytes for q4_K on
                  the device, which reads its nibbles by words
                - x points to the 256 floats of the columns of the super-block for the first of n
                  rows of activations, the rows following each other stride floats apart
                - 0 <= lane < 32 and n <= N
            ensures
                - Adds to acc[t], for t < n, the products of the 8 values of lane lane of the
                  super-block with row t of x.  The values of a lane are, in Q4_K, the nibbles of
                  the bytes 4 lane to 4 lane + 3 of the nibbles, the low ones in group 2 (lane / 8)
                  and the high ones in the next group; in Q6_K, the values of index lane of the
                  four quarters of each half, which the byte lane of the low nibbles of each half
                  of a quarter and the byte lane of its high bit pairs give.  The 32 lanes cover the
                  super-block once: their sums give its products with each row, and a warp of the
                  device reads the bytes of a super-block in a few contiguous accesses.
                - The products of a row of x are added in the same order whatever n.
        !*/
        template <int TYPE, int N>
        DLIB_GGUF_HD void lane_products(const uint8_t* p, const float* x, int stride, int n, int lane, float* acc);

        namespace impl
        {
            template <int N>
            DLIB_GGUF_HD void q4_k_lane(const uint8_t* p, const float* x, int stride, int n, int lane, float* acc)
            {
                const int c = lane >> 3;
                // The bytes of a super-block start on 4 bytes in a matrix whose rows do (gguf_matvec).
#if defined(__CUDA_ARCH__)
                const uint32_t q = *reinterpret_cast<const uint32_t*>(p + 16 + 4 * lane);
#else
                const uint32_t q = read_u32(p + 16 + 4 * lane);
#endif
                const float d = read_half(p);
                const float dmin = read_half(p + 2);
                int sc_low, mn_low, sc_high, mn_high;
                scale_min_k4(2 * c, p + 4, sc_low, mn_low);
                scale_min_k4(2 * c + 1, p + 4, sc_high, mn_high);
                const float scale_low = d * static_cast<float>(sc_low);
                const float min_low = dmin * static_cast<float>(mn_low);
                const float scale_high = d * static_cast<float>(sc_high);
                const float min_high = dmin * static_cast<float>(mn_high);
                const int at = 64 * c + (lane & 7) * 4;
                DLIB_GGUF_UNROLL
                for (int t = 0; t < N; ++t)
                {
                    if (t >= n) break;
                    const float* a = x + static_cast<size_t>(t) * static_cast<size_t>(stride) + at;
                    const float* b = a + 32;
                    const float low = static_cast<float>(q & 15) * a[0] + static_cast<float>((q >> 8) & 15) * a[1]
                        + static_cast<float>((q >> 16) & 15) * a[2] + static_cast<float>((q >> 24) & 15) * a[3];
                    const float high = static_cast<float>((q >> 4) & 15) * b[0]
                        + static_cast<float>((q >> 12) & 15) * b[1] + static_cast<float>((q >> 20) & 15) * b[2]
                        + static_cast<float>(q >> 28) * b[3];
                    acc[t] += scale_low * low - min_low * (a[0] + a[1] + a[2] + a[3])
                        + scale_high * high - min_high * (b[0] + b[1] + b[2] + b[3]);
                }
            }

            template <int N>
            DLIB_GGUF_HD void q6_k_lane(const uint8_t* p, const float* x, int stride, int n, int lane, float* acc)
            {
                const float d = read_half(p + 208);
                const int is = lane >> 4;
                DLIB_GGUF_UNROLL
                for (int h = 0; h < 2; ++h)
                {
                    const uint8_t* ql = p + 64 * h;
                    const uint8_t* sc = p + 192 + 8 * h;
                    const int l0 = ql[lane];
                    const int l1 = ql[lane + 32];
                    const int hb = p[128 + 32 * h + lane];
                    const float q1 = static_cast<float>(((l0 & 15) | ((hb & 3) << 4)) - 32);
                    const float q2 = static_cast<float>(((l1 & 15) | (((hb >> 2) & 3) << 4)) - 32);
                    const float q3 = static_cast<float>(((l0 >> 4) | (((hb >> 4) & 3) << 4)) - 32);
                    const float q4 = static_cast<float>(((l1 >> 4) | (((hb >> 6) & 3) << 4)) - 32);
                    const float s1 = d * static_cast<float>(static_cast<int8_t>(sc[is]));
                    const float s2 = d * static_cast<float>(static_cast<int8_t>(sc[is + 2]));
                    const float s3 = d * static_cast<float>(static_cast<int8_t>(sc[is + 4]));
                    const float s4 = d * static_cast<float>(static_cast<int8_t>(sc[is + 6]));
                    DLIB_GGUF_UNROLL
                    for (int t = 0; t < N; ++t)
                    {
                        if (t >= n) break;
                        const float* a = x + static_cast<size_t>(t) * static_cast<size_t>(stride) + 128 * h + lane;
                        acc[t] += s1 * q1 * a[0] + s2 * q2 * a[32] + s3 * q3 * a[64] + s4 * q4 * a[96];
                    }
                }
            }
        }

        template <int TYPE, int N>
        DLIB_GGUF_HD void lane_products(const uint8_t* p, const float* x, int stride, int n, int lane, float* acc)
        {
            if (TYPE == q4_K) impl::q4_k_lane<N>(p, x, stride, n, lane, acc);
            else impl::q6_k_lane<N>(p, x, stride, n, lane, acc);
        }

        /*!
            The 8-bit form of a row of cols activations, which the integer products read in
            place of its floats (tt::gguf_quantize_rows(), tt::gguf_matvec_group()).  Each
            group of 32 consecutive values has a scale d, the largest magnitude of the group
            divided by 127, and each value x becomes the whole number round(x / d), between
            -127 and 127.  A group thus keeps its values within half a 127th of its largest
            one.  The form of a row takes quantized_floats(cols) floats, which only store its
            bytes: the cols whole numbers, one byte each, then the scale of each of the cols/32
            groups, then, for each group, the sum of the whole numbers of its first 16 values
            and the sum of those of its last 16, each multiplied by the scale of the group.
            A group with a value that is not a finite number takes a scale that is not a
            number, which its products then are.
        !*/
        DLIB_GGUF_HD size_t quantized_floats(long cols)
        {
            return static_cast<size_t>(cols) / 4 + 3 * (static_cast<size_t>(cols) / 32);
        }

        /*!
            ensures
                - Returns true when the products of a matrix in the format type have an integer
                  version, which reads the 8-bit form of a row of activations: every quantized
                  format but IQ4_NL.  The floating formats and IQ4_NL keep their products in
                  floats.
        !*/
        DLIB_GGUF_HD bool integer_format(int type)
        {
            switch (type)
            {
            case q4_0: case q4_1: case q5_0: case q5_1: case q8_0:
            case q4_K: case q5_K: case q6_K:
                return true;
            default:
                return false;
            }
        }

        /*!
            requires
                - x points to the 32 values of a group
                - q points to room for 32 bytes
            ensures
                - Writes to q the whole numbers of the group and returns its scale; s0 and s1
                  receive the sums of the whole numbers of its first and last 16 values.
        !*/
        inline float quantize_group(const float* x, int8_t* q, int& s0, int& s1)
        {
            float amax = 0;
            bool finite = true;
            for (int i = 0; i < 32; ++i)
            {
                const float a = x[i] < 0 ? -x[i] : x[i];
                // Written so that a value that is not a number fails the test.
                if (!(a <= 3.4028234e38f)) finite = false;
                if (a > amax) amax = a;
            }
            s0 = s1 = 0;
            if (!finite)
            {
                for (int i = 0; i < 32; ++i) q[i] = 0;
                return bits_to_float(0x7FC00000u);
            }
            const float inverse = amax > 0 ? 127.0f / amax : 0.0f;
            for (int i = 0; i < 32; ++i)
            {
                const float v = x[i] * inverse;
                // Half a unit away from zero, then the whole part: the rounding of the device kernel.
                const int r = static_cast<int>(v < 0 ? v - 0.5f : v + 0.5f);
                q[i] = static_cast<int8_t>(r > 127 ? 127 : (r < -127 ? -127 : r));
                (i < 16 ? s0 : s1) += q[i];
            }
            return amax / 127.0f;
        }

        // The 32-bit word at p: four bytes on the processor, one load on a device, where p lies on 4 bytes.
        DLIB_GGUF_HD uint32_t word_on_4(const uint8_t* p)
        {
#if defined(__CUDA_ARCH__)
            return *reinterpret_cast<const uint32_t*>(p);
#else
            return read_u32(p);
#endif
        }

        // The 32-bit word at p: four bytes on the processor, two loads on a device, where p lies on 2 bytes.
        DLIB_GGUF_HD uint32_t word_on_2(const uint8_t* p)
        {
#if defined(__CUDA_ARCH__)
            const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
            return static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[1]) << 16);
#else
            return read_u32(p);
#endif
        }

        // The whole numbers word i of the 8-bit form of a row, whose bytes start at a.
        DLIB_GGUF_HD int32_t quantized_word(const float* a, long i)
        {
#if defined(__CUDA_ARCH__)
            return reinterpret_cast<const int32_t*>(a)[i];
#else
            int32_t w;
            std::memcpy(&w, reinterpret_cast<const uint8_t*>(a) + 4 * i, sizeof(w));
            return w;
#endif
        }

        /*
            c plus the sum of the products of the four bytes of w with the four bytes of a, all
            signed: one instruction of the devices that have it (compute capability 6.1).
        */
        DLIB_GGUF_HD int add_byte_products(uint32_t w, int32_t a, int c)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
            return __dp4a(static_cast<int>(w), a, c);
#else
            DLIB_GGUF_UNROLL
            for (int i = 0; i < 4; ++i)
                c += static_cast<int>(static_cast<int8_t>(w >> (8 * i)))
                    * static_cast<int>(static_cast<int8_t>(a >> (8 * i)));
            return c;
#endif
        }

        // Bit i of b, for i < 4, as the lowest bit of byte i.
        DLIB_GGUF_HD uint32_t bits_to_bytes(uint32_t b)
        {
            return ((b & 15u) * 0x00204081u) & 0x01010101u;
        }

        /*!
            requires
                - integer_format(TYPE) == true
                - row points to the bytes of a row in the format TYPE, on 4 bytes on a device
                - g < the number of values of the row / 32
                - form points to the 8-bit form of the activations of the row (quantized_floats()),
                  of cols values
            ensures
                - Returns the product of group g of the row with group g of the activations of
                  form: the sum over i < 32 of the value i of the group times d * q[i], d and q
                  being the scale and the whole numbers of the group in form.  The products of
                  the bytes are taken in whole numbers, four at a time, the scales of the
                  weights and of the activations once per group.
        !*/
        template <int TYPE>
        DLIB_GGUF_HD float group_product(const uint8_t* row, long g, const float* form, long cols);

        namespace impl
        {
            // What group g of form holds: its eight words, its scale and its two sums.
            struct quantized_group
            {
                int32_t a[8];
                float d, s0, s1;
            };

            DLIB_GGUF_HD quantized_group group_of(const float* form, long g, long cols)
            {
                quantized_group x;
                DLIB_GGUF_UNROLL
                for (int k = 0; k < 8; ++k) x.a[k] = quantized_word(form, 8 * g + k);
                const float* scales = form + cols / 4;
                x.d = scales[g];
                x.s0 = scales[cols / 32 + 2 * g];
                x.s1 = scales[cols / 32 + 2 * g + 1];
                return x;
            }

            // The sum of the products of the 16 low nibbles of the words w, then of their 16 high ones.
            DLIB_GGUF_HD int nibble_products(const uint32_t* w, const quantized_group& x)
            {
                int s = 0;
                DLIB_GGUF_UNROLL
                for (int k = 0; k < 4; ++k)
                {
                    s = add_byte_products(w[k] & 0x0F0F0F0Fu, x.a[k], s);
                    s = add_byte_products((w[k] >> 4) & 0x0F0F0F0Fu, x.a[4 + k], s);
                }
                return s;
            }
        }

        template <>
        DLIB_GGUF_HD float group_product<q8_0>(const uint8_t* row, long g, const float* form, long cols)
        {
            const uint8_t* p = row + g * 34;
            const impl::quantized_group x = impl::group_of(form, g, cols);
            int s = 0;
            DLIB_GGUF_UNROLL
            for (int k = 0; k < 8; ++k) s = add_byte_products(word_on_2(p + 2 + 4 * k), x.a[k], s);
            return read_half(p) * x.d * static_cast<float>(s);
        }

        template <>
        DLIB_GGUF_HD float group_product<q4_0>(const uint8_t* row, long g, const float* form, long cols)
        {
            const uint8_t* p = row + g * 18;
            const impl::quantized_group x = impl::group_of(form, g, cols);
            uint32_t w[4];
            DLIB_GGUF_UNROLL
            for (int k = 0; k < 4; ++k) w[k] = word_on_2(p + 2 + 4 * k);
            // A value is d * (q - 8).
            return read_half(p) * (x.d * static_cast<float>(impl::nibble_products(w, x)) - 8.0f * (x.s0 + x.s1));
        }

        template <>
        DLIB_GGUF_HD float group_product<q4_1>(const uint8_t* row, long g, const float* form, long cols)
        {
            const uint8_t* p = row + g * 20;
            const impl::quantized_group x = impl::group_of(form, g, cols);
            uint32_t w[4];
            DLIB_GGUF_UNROLL
            for (int k = 0; k < 4; ++k) w[k] = word_on_4(p + 4 + 4 * k);
            // A value is d * q + m.
            return read_half(p) * x.d * static_cast<float>(impl::nibble_products(w, x))
                + read_half(p + 2) * (x.s0 + x.s1);
        }

        namespace impl
        {
            /*
                The products of a group of 5-bit values: the nibbles of the 16 bytes at qs, the
                low ones first, with their fifth bits in the word high, bit i for value i.
            */
            template <bool ON_4>
            DLIB_GGUF_HD int five_bit_products(const uint8_t* qs, uint32_t high, const quantized_group& x)
            {
                int s = 0;
                DLIB_GGUF_UNROLL
                for (int k = 0; k < 4; ++k)
                {
                    const uint32_t w = ON_4 ? word_on_4(qs + 4 * k) : word_on_2(qs + 4 * k);
                    s = add_byte_products((w & 0x0F0F0F0Fu) | (bits_to_bytes(high >> (4 * k)) << 4), x.a[k], s);
                    s = add_byte_products(((w >> 4) & 0x0F0F0F0Fu) | (bits_to_bytes(high >> (16 + 4 * k)) << 4),
                        x.a[4 + k], s);
                }
                return s;
            }
        }

        template <>
        DLIB_GGUF_HD float group_product<q5_0>(const uint8_t* row, long g, const float* form, long cols)
        {
            const uint8_t* p = row + g * 22;
            const impl::quantized_group x = impl::group_of(form, g, cols);
            const int s = impl::five_bit_products<false>(p + 6, word_on_2(p + 2), x);
            // A value is d * (q - 16).
            return read_half(p) * (x.d * static_cast<float>(s) - 16.0f * (x.s0 + x.s1));
        }

        template <>
        DLIB_GGUF_HD float group_product<q5_1>(const uint8_t* row, long g, const float* form, long cols)
        {
            const uint8_t* p = row + g * 24;
            const impl::quantized_group x = impl::group_of(form, g, cols);
            const int s = impl::five_bit_products<true>(p + 8, word_on_4(p + 4), x);
            return read_half(p) * x.d * static_cast<float>(s) + read_half(p + 2) * (x.s0 + x.s1);
        }

        template <>
        DLIB_GGUF_HD float group_product<q4_K>(const uint8_t* row, long g, const float* form, long cols)
        {
            const uint8_t* p = row + (g >> 3) * 144;
            const int j = static_cast<int>(g & 7);
            const impl::quantized_group x = impl::group_of(form, g, cols);
            int sc, mn;
            scale_min_k4(j, p + 4, sc, mn);
            const uint8_t* qs = p + 16 + (j >> 1) * 32;
            const int shift = (j & 1) * 4;
            int s = 0;
            DLIB_GGUF_UNROLL
            for (int k = 0; k < 8; ++k)
                s = add_byte_products((word_on_4(qs + 4 * k) >> shift) & 0x0F0F0F0Fu, x.a[k], s);
            // A value is d * sc * q - dmin * mn.
            return read_half(p) * static_cast<float>(sc) * x.d * static_cast<float>(s)
                - read_half(p + 2) * static_cast<float>(mn) * (x.s0 + x.s1);
        }

        template <>
        DLIB_GGUF_HD float group_product<q5_K>(const uint8_t* row, long g, const float* form, long cols)
        {
            const uint8_t* p = row + (g >> 3) * 176;
            const int j = static_cast<int>(g & 7);
            const impl::quantized_group x = impl::group_of(form, g, cols);
            int sc, mn;
            scale_min_k4(j, p + 4, sc, mn);
            const uint8_t* qh = p + 16;
            const uint8_t* qs = p + 48 + (j >> 1) * 32;
            const int shift = (j & 1) * 4;
            int s = 0;
            DLIB_GGUF_UNROLL
            for (int k = 0; k < 8; ++k)
            {
                const uint32_t fifth = ((word_on_4(qh + 4 * k) >> j) & 0x01010101u) << 4;
                s = add_byte_products(((word_on_4(qs + 4 * k) >> shift) & 0x0F0F0F0Fu) | fifth, x.a[k], s);
            }
            return read_half(p) * static_cast<float>(sc) * x.d * static_cast<float>(s)
                - read_half(p + 2) * static_cast<float>(mn) * (x.s0 + x.s1);
        }

        template <>
        DLIB_GGUF_HD float group_product<q6_K>(const uint8_t* row, long g, const float* form, long cols)
        {
            const uint8_t* p = row + (g >> 3) * 210;
            const int j = static_cast<int>(g & 7);
            const int half = j >> 2;
            const int k4 = j & 3;
            const impl::quantized_group x = impl::group_of(form, g, cols);
            const uint8_t* ql = p + half * 64 + (k4 & 1) * 32;
            const uint8_t* qh = p + 128 + half * 32;
            const uint8_t* sc = p + 192 + half * 8 + 2 * k4;
            const int low_shift = (k4 >> 1) * 4;
            const int high_shift = 2 * k4;
            int s[2] = { 0, 0 };
            DLIB_GGUF_UNROLL
            for (int k = 0; k < 8; ++k)
            {
                const uint32_t w = ((word_on_2(ql + 4 * k) >> low_shift) & 0x0F0F0F0Fu)
                    | (((word_on_2(qh + 4 * k) >> high_shift) & 0x03030303u) << 4);
                s[k >> 2] = add_byte_products(w, x.a[k], s[k >> 2]);
            }
            // A value is d * sc * (q - 32), with one scale for each half of the group.
            return read_half(p + 208) * (static_cast<float>(static_cast<int8_t>(sc[0]))
                    * (x.d * static_cast<float>(s[0]) - 32.0f * x.s0)
                + static_cast<float>(static_cast<int8_t>(sc[1])) * (x.d * static_cast<float>(s[1]) - 32.0f * x.s1));
        }

        /*!
            requires
                - TYPE == q4_K or TYPE == q6_K
                - p points to super-block sb of a row in the format TYPE, on 4 bytes for q4_K and
                  on 2 bytes for q6_K
                - form points to the 8-bit form of a row of cols activations (quantized_floats())
                - 0 <= lane < 32
            ensures
                - Returns the share of lane in the product of the super-block with the activations
                  of form: the shares of the 32 lanes add up to the products of group_product()
                  over the 8 groups of the super-block.  The lanes read the bytes of the super-block
                  in a few contiguous accesses, as lane_products() does for floats: in Q4_K, lane
                  l takes 4 values in each of the two sub-blocks of its 4 bytes of nibbles, in
                  Q6_K 4 values in each half of the super-block, and multiplies them with their
                  whole numbers four at a time.  The first lane of a sub-block of Q4_K adds its
                  minimum, the first lane of each 16 values of Q6_K the offset of 32 of its values.
        !*/
        template <int TYPE>
        DLIB_GGUF_HD float lane_integer_products(const uint8_t* p, long sb, const float* form, long cols, int lane);

        template <>
        DLIB_GGUF_HD float lane_integer_products<q4_K>(const uint8_t* p, long sb, const float* form, long cols,
            int lane)
        {
            const int c = lane >> 3, k = lane & 7;
            const uint32_t q = word_on_4(p + 16 + 4 * lane);
            // The sub-block of the low nibbles of the lane, a group of the form; the high ones follow it.
            const long g = 8 * sb + 2 * c;
            const float* scales = form + cols / 4;
            const float* sums = scales + cols / 32;
            int sc_low, mn_low, sc_high, mn_high;
            scale_min_k4(2 * c, p + 4, sc_low, mn_low);
            scale_min_k4(2 * c + 1, p + 4, sc_high, mn_high);
            const int low = add_byte_products(q & 0x0F0F0F0Fu, quantized_word(form, 8 * g + k), 0);
            const int high = add_byte_products((q >> 4) & 0x0F0F0F0Fu, quantized_word(form, 8 * g + 8 + k), 0);
            float s = read_half(p) * (static_cast<float>(sc_low) * scales[g] * static_cast<float>(low)
                + static_cast<float>(sc_high) * scales[g + 1] * static_cast<float>(high));
            // A value is d * sc * q - dmin * mn: the minimum once per sub-block.
            if (k == 0)
                s -= read_half(p + 2) * (static_cast<float>(mn_low) * (sums[2 * g] + sums[2 * g + 1])
                    + static_cast<float>(mn_high) * (sums[2 * g + 2] + sums[2 * g + 3]));
            return s;
        }

        template <>
        DLIB_GGUF_HD float lane_integer_products<q6_K>(const uint8_t* p, long sb, const float* form, long cols,
            int lane)
        {
            const int k4 = lane >> 3, k = lane & 7;
            // The 16 values of the group, the first or the last, that hold the 4 values of the lane.
            const int part = k >> 2;
            const float* scales = form + cols / 4;
            const float* sums = scales + cols / 32;
            float s = 0;
            DLIB_GGUF_UNROLL
            for (int h = 0; h < 2; ++h)
            {
                const long g = 8 * sb + 4 * h + k4;
                const uint32_t low = word_on_2(p + 64 * h + (k4 & 1) * 32 + 4 * k);
                const uint32_t high = word_on_2(p + 128 + 32 * h + 4 * k);
                const uint32_t w = ((low >> (4 * (k4 >> 1))) & 0x0F0F0F0Fu) | (((high >> (2 * k4)) & 0x03030303u) << 4);
                float t = static_cast<float>(add_byte_products(w, quantized_word(form, 8 * g + k), 0)) * scales[g];
                // A value is d * sc * (q - 32): the offset once per 16 values.
                if ((k & 3) == 0) t -= 32.0f * sums[2 * g + part];
                s += static_cast<float>(static_cast<int8_t>(p[192 + 8 * h + 2 * k4 + part])) * t;
            }
            return read_half(p + 208) * s;
        }

        /*!
            requires
                - integer_format(type) == true
            ensures
                - Returns group_product<type>(row, g, form, cols): the dispatch of the processor
                  code.
        !*/
        inline float group_product(int type, const uint8_t* row, long g, const float* form, long cols)
        {
            switch (type)
            {
            case q4_0: return group_product<q4_0>(row, g, form, cols);
            case q4_1: return group_product<q4_1>(row, g, form, cols);
            case q5_0: return group_product<q5_0>(row, g, form, cols);
            case q5_1: return group_product<q5_1>(row, g, form, cols);
            case q8_0: return group_product<q8_0>(row, g, form, cols);
            case q4_K: return group_product<q4_K>(row, g, form, cols);
            case q5_K: return group_product<q5_K>(row, g, form, cols);
            case q6_K: return group_product<q6_K>(row, g, form, cols);
            default: return 0;
            }
        }
    }
}

#endif // DLIB_GGUF_BLOCKS_H_
