// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef DLIB_AVX2_KERNELS_CPP_
#define DLIB_AVX2_KERNELS_CPP_

#include "avx2_kernels.h"

/*
    This file is compiled for AVX2, FMA and F16C (dlib/CMakeLists.txt gives it these options
    alone).  A build that compiles the whole library in one translation unit (all/source.cpp)
    compiles its functions only when that unit has the instructions.  MSVC defines no macro for
    FMA, which /arch:AVX2 brings.
*/
#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)) \
    && defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#define DLIB_AVX2_KERNELS_BUILT 1
#else
#define DLIB_AVX2_KERNELS_BUILT 0
#endif

#if DLIB_AVX2_KERNELS_BUILT

#include <immintrin.h>
#include <cmath>

/*
    The decoders of the GGUF formats are the inline functions of gguf_blocks.h.  They are read
    here under another namespace, so that the copies compiled for AVX2 never replace those of
    the files compiled for every processor.  In a single translation unit the header is already
    read, with the instructions of that unit, and its own namespace serves.
*/
#ifdef DLIB_GGUF_BLOCKS_H_
namespace dlib { namespace avx2 { namespace kernels { namespace blocks = ::dlib::gguf_blocks; } } }
#else
#define gguf_blocks gguf_blocks_avx2
#include "gguf_blocks.h"
#undef gguf_blocks
namespace dlib { namespace avx2 { namespace kernels { namespace blocks = ::dlib::gguf_blocks_avx2; } } }
#endif

namespace dlib
{
    namespace avx2
    {
        namespace kernels
        {
            namespace
            {
                inline __m256 exp256 (__m256 x)
                {
                    /*
                        exp(x) = 2^k exp(r), k the nearest integer to x/ln 2 and r the rest, in
                        [-ln 2/2, ln 2/2], where a polynomial of degree 6 gives exp(r) (the
                        coefficients of the Cephes library).  2^k is applied in two factors,
                        each a normal number: the result then overflows to infinity above
                        88.72 and goes down to zero through the subnormal numbers under -87.3,
                        as the exponential of the math library does.
                    */
                    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-104.0f)), _mm256_set1_ps(88.73f));
                    const __m256 k = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                    x = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693359375f), x);
                    x = _mm256_fnmadd_ps(k, _mm256_set1_ps(-2.12194440e-4f), x);
                    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
                    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507e-3f));
                    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073e-3f));
                    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894e-2f));
                    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459e-1f));
                    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201e-1f));
                    y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), _mm256_add_ps(x, _mm256_set1_ps(1.0f)));
                    const __m256i whole = _mm256_cvtps_epi32(k);
                    const __m256i half = _mm256_srai_epi32(whole, 1);
                    const __m256i bias = _mm256_set1_epi32(127);
                    const __m256 first = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(half, bias), 23));
                    const __m256 second = _mm256_castsi256_ps(
                        _mm256_slli_epi32(_mm256_add_epi32(_mm256_sub_epi32(whole, half), bias), 23));
                    return _mm256_mul_ps(_mm256_mul_ps(y, first), second);
                }

                // The values of x that are not numbers, in the place of those of y.
                inline __m256 keep_nan (__m256 y, __m256 x)
                {
                    return _mm256_blendv_ps(y, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
                }

                /*
                    The exponentials of v - by, a value that is not a number (a logit, or the shift of
                    a row that holds one) kept as such, as std::exp keeps it.
                */
                inline __m256 shifted_exp (__m256 v, __m256 by)
                {
                    const __m256 a = _mm256_sub_ps(v, by);
                    return keep_nan(exp256(a), a);
                }

                inline __m256 tanh256 (__m256 x)
                {
                    /*
                        Under 0.625, x + x^3 P(x^2), the polynomial of the Cephes library; above,
                        1 - 2/(exp(2|x|) + 1) with the sign of x.
                    */
                    const __m256 sign = _mm256_and_ps(x, _mm256_set1_ps(-0.0f));
                    const __m256 a = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x);
                    const __m256 z = _mm256_mul_ps(x, x);
                    __m256 p = _mm256_set1_ps(-5.70498872745e-3f);
                    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(2.06390887954e-2f));
                    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-5.37397155531e-2f));
                    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(1.33314422036e-1f));
                    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-3.33332819422e-1f));
                    const __m256 below = _mm256_fmadd_ps(_mm256_mul_ps(p, z), x, x);
                    const __m256 one = _mm256_set1_ps(1.0f);
                    const __m256 e = exp256(_mm256_add_ps(a, a));
                    const __m256 above = _mm256_or_ps(
                        _mm256_sub_ps(one, _mm256_div_ps(_mm256_set1_ps(2.0f), _mm256_add_ps(e, one))), sign);
                    const __m256 small = _mm256_cmp_ps(a, _mm256_set1_ps(0.625f), _CMP_LT_OQ);
                    return keep_nan(_mm256_blendv_ps(above, below, small), x);
                }

                inline __m256 sigmoid256 (__m256 x)
                {
                    const __m256 one = _mm256_set1_ps(1.0f);
                    const __m256 e = exp256(_mm256_xor_ps(x, _mm256_set1_ps(-0.0f)));
                    return keep_nan(_mm256_div_ps(one, _mm256_add_ps(one, e)), x);
                }

                inline __m256 silu256 (__m256 x)
                {
                    return _mm256_mul_ps(x, sigmoid256(x));
                }

                inline __m256 mish256 (__m256 x)
                {
                    // x - 2x/(e^2 + 2e + 2) with e = exp(x), which is x tanh(log(1 + e)): the form of cpu::mish().
                    const __m256 two = _mm256_set1_ps(2.0f);
                    const __m256 e = exp256(x);
                    const __m256 delta = _mm256_add_ps(_mm256_fmadd_ps(e, e, _mm256_add_ps(e, e)), two);
                    return _mm256_sub_ps(x, _mm256_div_ps(_mm256_add_ps(x, x), delta));
                }

                inline __m256 elu256 (__m256 x, __m256 alpha)
                {
                    // x above zero, alpha (exp(x) - 1) otherwise, a value that is not a number included.
                    const __m256 below = _mm256_mul_ps(alpha, _mm256_sub_ps(exp256(x), _mm256_set1_ps(1.0f)));
                    const __m256 positive = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_GT_OQ);
                    return keep_nan(_mm256_blendv_ps(below, x, positive), x);
                }

                inline __m256 gelu256 (__m256 x)
                {
                    /*
                        x (1 + erf(x/sqrt 2))/2.  With z = |x|/sqrt 2 and t = 1/(1 + p z), the
                        complement of the error function at z is t (a1 + t (a2 + t (a3 + t (a4
                        + t a5)))) exp(-z^2) within 1.5e-7 (Abramowitz and Stegun, 7.1.26), and
                        1 + erf(x/sqrt 2) is that complement under zero, two minus it above.
                    */
                    const __m256 a = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x);
                    const __m256 z = _mm256_mul_ps(a, _mm256_set1_ps(0.70710678118654752f));
                    const __m256 one = _mm256_set1_ps(1.0f);
                    const __m256 t = _mm256_div_ps(one, _mm256_fmadd_ps(_mm256_set1_ps(0.3275911f), z, one));
                    __m256 p = _mm256_set1_ps(1.061405429f);
                    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-1.453152027f));
                    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(1.421413741f));
                    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-0.284496736f));
                    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(0.254829592f));
                    const __m256 minus_zz = _mm256_xor_ps(_mm256_mul_ps(z, z), _mm256_set1_ps(-0.0f));
                    const __m256 c = _mm256_mul_ps(_mm256_mul_ps(p, t), exp256(minus_zz));
                    const __m256 above = _mm256_sub_ps(_mm256_set1_ps(2.0f), c);
                    const __m256 both = _mm256_blendv_ps(above, c, _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_LT_OQ));
                    return keep_nan(_mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), x), both), x);
                }

                // f over the n values of s, the last ones through a vector filled with zeros.
                template <typename F>
                inline void map (float* d, const float* s, size_t n, F f)
                {
                    size_t i = 0;
                    for (; i + 8 <= n; i += 8)
                        _mm256_storeu_ps(d + i, f(_mm256_loadu_ps(s + i)));
                    if (i < n)
                    {
                        float tail[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
                        for (size_t j = i; j < n; ++j) tail[j - i] = s[j];
                        _mm256_storeu_ps(tail, f(_mm256_loadu_ps(tail)));
                        for (size_t j = i; j < n; ++j) d[j] = tail[j - i];
                    }
                }

                // The half precision number of two bytes, by the conversion of the processor.
                inline float half_value (const uint8_t* p)
                {
                    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(p[0] | (p[1] << 8))));
                }

                // The 32 unsigned bytes of b as four vectors of eight floats.
                inline void bytes_to_floats (__m256i b, __m256 v[4])
                {
                    const __m128i low = _mm256_castsi256_si128(b);
                    const __m128i high = _mm256_extracti128_si256(b, 1);
                    v[0] = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(low));
                    v[1] = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(low, 8)));
                    v[2] = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(high));
                    v[3] = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(high, 8)));
                }

                /*
                    The 32 values of group g of a row, as gguf_blocks::decode_group() gives
                    them.  The formats met most often are decoded eight values at a time; the
                    others go through the decoders of gguf_blocks.h.
                */
                inline void decode (int type, const uint8_t* row, long g, __m256 v[4])
                {
                    switch (type)
                    {
                    case blocks::f32:
                    {
                        const float* p = reinterpret_cast<const float*>(row) + g * 32;
                        for (int i = 0; i < 4; ++i) v[i] = _mm256_loadu_ps(p + 8 * i);
                        break;
                    }
                    case blocks::f16:
                    {
                        const uint8_t* p = row + g * 64;
                        for (int i = 0; i < 4; ++i)
                            v[i] = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16 * i)));
                        break;
                    }
                    case blocks::bf16:
                    {
                        // The upper half of the bits of a float.
                        const uint8_t* p = row + g * 64;
                        for (int i = 0; i < 4; ++i)
                            v[i] = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(
                                _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16 * i))), 16));
                        break;
                    }
                    case blocks::q8_0:
                    {
                        const uint8_t* p = row + g * 34;
                        const __m256 d = _mm256_set1_ps(half_value(p));
                        for (int i = 0; i < 4; ++i)
                            v[i] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 2 + 8 * i)))), d);
                        break;
                    }
                    case blocks::q4_K:
                    {
                        const uint8_t* p = row + (g >> 3) * 144;
                        const int j = static_cast<int>(g & 7);
                        int sc, mn;
                        blocks::scale_min_k4(j, p + 4, sc, mn);
                        const __m256 scale = _mm256_set1_ps(half_value(p) * static_cast<float>(sc));
                        const __m256 minimum = _mm256_set1_ps(half_value(p + 2) * static_cast<float>(mn));
                        // The low or the high four bits of the 32 bytes of the pair of groups.
                        __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16 + (j >> 1) * 32));
                        if (j & 1) q = _mm256_srli_epi16(q, 4);
                        q = _mm256_and_si256(q, _mm256_set1_epi8(0x0F));
                        bytes_to_floats(q, v);
                        for (int i = 0; i < 4; ++i) v[i] = _mm256_fmsub_ps(scale, v[i], minimum);
                        break;
                    }
                    case blocks::q6_K:
                    {
                        const uint8_t* p = row + (g >> 3) * 210;
                        const int j = static_cast<int>(g & 7);
                        const int half = j >> 2;
                        const int k = j & 3;
                        const uint8_t* sc = p + 192 + half * 8 + 2 * k;
                        const float d = half_value(p + 208);
                        // Four low bits and two high bits of each value, less 32.
                        const uint8_t* ql = p + half * 64 + (k & 1) * 32;
                        __m256i low = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql));
                        if (k >> 1) low = _mm256_srli_epi16(low, 4);
                        low = _mm256_and_si256(low, _mm256_set1_epi8(0x0F));
                        __m256i high = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 128 + half * 32));
                        high = _mm256_and_si256(_mm256_srl_epi16(high, _mm_cvtsi32_si128(2 * k)), _mm256_set1_epi8(3));
                        bytes_to_floats(_mm256_or_si256(low, _mm256_slli_epi16(high, 4)), v);
                        const __m256 offset = _mm256_set1_ps(32.0f);
                        const __m256 first = _mm256_set1_ps(d * static_cast<float>(static_cast<int8_t>(sc[0])));
                        const __m256 second = _mm256_set1_ps(d * static_cast<float>(static_cast<int8_t>(sc[1])));
                        v[0] = _mm256_mul_ps(first, _mm256_sub_ps(v[0], offset));
                        v[1] = _mm256_mul_ps(first, _mm256_sub_ps(v[1], offset));
                        v[2] = _mm256_mul_ps(second, _mm256_sub_ps(v[2], offset));
                        v[3] = _mm256_mul_ps(second, _mm256_sub_ps(v[3], offset));
                        break;
                    }
                    default:
                    {
                        float values[32];
                        blocks::decode_group(type, row, g, values);
                        for (int i = 0; i < 4; ++i) v[i] = _mm256_loadu_ps(values + 8 * i);
                        break;
                    }
                    }
                }

                inline float sum8 (__m256 v)
                {
                    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
                    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
                    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
                    return _mm_cvtss_f32(s);
                }

                // The sum of the eight values of v, in double.
                inline double sum8d (__m256 v)
                {
                    alignas(32) float f[8];
                    _mm256_store_ps(f, v);
                    return ((static_cast<double>(f[0]) + f[1]) + (static_cast<double>(f[2]) + f[3])) +
                        ((static_cast<double>(f[4]) + f[5]) + (static_cast<double>(f[6]) + f[7]));
                }

                inline float max8 (__m256 v)
                {
                    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
                    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
                    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
                    return _mm_cvtss_f32(m);
                }
            }

            bool compiled (
            )
            {
                return true;
            }

            void tanh (float* d, const float* s, size_t n)
            {
                map(d, s, n, [](__m256 v) { return tanh256(v); });
            }

            void sigmoid (float* d, const float* s, size_t n)
            {
                map(d, s, n, [](__m256 v) { return sigmoid256(v); });
            }

            void silu (float* d, const float* s, size_t n)
            {
                map(d, s, n, [](__m256 v) { return silu256(v); });
            }

            void gelu (float* d, const float* s, size_t n)
            {
                map(d, s, n, [](__m256 v) { return gelu256(v); });
            }

            void mish (float* d, const float* s, size_t n)
            {
                map(d, s, n, [](__m256 v) { return mish256(v); });
            }

            void elu (float* d, const float* s, size_t n, float alpha)
            {
                const __m256 a = _mm256_set1_ps(alpha);
                map(d, s, n, [a](__m256 v) { return elu256(v, a); });
            }

            void softmax_rows (float* d, const float* s, size_t rows, size_t n, bool zero_empty_rows)
            {
                if (n == 0) return;
                const float infinity = _mm_cvtss_f32(_mm_castsi128_ps(_mm_set1_epi32(0x7f800000)));
                const float none = _mm_cvtss_f32(_mm_castsi128_ps(_mm_set1_epi32(0x7fc00000)));
                for (size_t r = 0; r < rows; ++r, d += n, s += n)
                {
                    /*
                        The largest value of the row, the values that are not numbers left
                        aside as cpu::softmax() leaves them, and whether the row holds one.
                    */
                    __m256 largest = _mm256_set1_ps(-infinity);
                    __m256 unordered = _mm256_setzero_ps();
                    size_t i = 0;
                    for (; i + 8 <= n; i += 8)
                    {
                        const __m256 v = _mm256_loadu_ps(s + i);
                        largest = _mm256_max_ps(v, largest);
                        unordered = _mm256_or_ps(unordered, _mm256_cmp_ps(v, v, _CMP_UNORD_Q));
                    }
                    float top = max8(largest);
                    bool lost = _mm256_movemask_ps(unordered) != 0;
                    for (; i < n; ++i)
                    {
                        if (s[i] != s[i]) lost = true;
                        else if (s[i] > top) top = s[i];
                    }
                    if (top == -infinity && zero_empty_rows)
                    {
                        for (i = 0; i < n; ++i) d[i] = 0.0f;
                        continue;
                    }
                    // The differences with an infinite largest value are not numbers, and neither is their sum.
                    if (lost || top == -infinity || top == infinity)
                    {
                        for (i = 0; i < n; ++i) d[i] = none;
                        continue;
                    }
                    const __m256 shift = _mm256_set1_ps(top);
                    __m256 total = _mm256_setzero_ps();
                    for (i = 0; i + 8 <= n; i += 8)
                    {
                        const __m256 e = exp256(_mm256_sub_ps(_mm256_loadu_ps(s + i), shift));
                        _mm256_storeu_ps(d + i, e);
                        total = _mm256_add_ps(total, e);
                    }
                    float sum = sum8(total);
                    if (i < n)
                    {
                        // The last values, the vector filled with the shift itself: its extra values are not added.
                        float tail[8];
                        for (size_t j = 0; j < 8; ++j) tail[j] = i + j < n ? s[i + j] : top;
                        _mm256_storeu_ps(tail, exp256(_mm256_sub_ps(_mm256_loadu_ps(tail), shift)));
                        for (size_t j = i; j < n; ++j)
                        {
                            d[j] = tail[j - i];
                            sum += tail[j - i];
                        }
                    }
                    const __m256 scale = _mm256_set1_ps(1.0f / sum);
                    for (i = 0; i + 8 <= n; i += 8)
                        _mm256_storeu_ps(d + i, _mm256_mul_ps(_mm256_loadu_ps(d + i), scale));
                    for (; i < n; ++i) d[i] *= 1.0f / sum;
                }
            }

            float log_sum_exp (const float* s, size_t n)
            {
                const float infinity = _mm_cvtss_f32(_mm_castsi128_ps(_mm_set1_epi32(0x7f800000)));
                const float none = _mm_cvtss_f32(_mm_castsi128_ps(_mm_set1_epi32(0x7fc00000)));
                __m256 largest = _mm256_set1_ps(-infinity);
                __m256 unordered = _mm256_setzero_ps();
                size_t i = 0;
                for (; i + 8 <= n; i += 8)
                {
                    const __m256 v = _mm256_loadu_ps(s + i);
                    largest = _mm256_max_ps(v, largest);
                    unordered = _mm256_or_ps(unordered, _mm256_cmp_ps(v, v, _CMP_UNORD_Q));
                }
                float top = max8(largest);
                bool lost = _mm256_movemask_ps(unordered) != 0;
                for (; i < n; ++i)
                {
                    if (s[i] != s[i]) lost = true;
                    else if (s[i] > top) top = s[i];
                }
                if (lost || top == infinity || top == -infinity)
                    return none;
                const __m256 shift = _mm256_set1_ps(top);
                double sum = 0;
                __m256 total = _mm256_setzero_ps();
                size_t gathered = 0;
                for (i = 0; i + 8 <= n; i += 8)
                {
                    total = _mm256_add_ps(total, exp256(_mm256_sub_ps(_mm256_loadu_ps(s + i), shift)));
                    if (++gathered == 128)
                    {
                        sum += sum8d(total);
                        total = _mm256_setzero_ps();
                        gathered = 0;
                    }
                }
                sum += sum8d(total);
                if (i < n)
                {
                    // The last values, the vector filled with the shift itself: its extra values are not added.
                    float tail[8];
                    for (size_t j = 0; j < 8; ++j) tail[j] = i + j < n ? s[i + j] : top;
                    _mm256_storeu_ps(tail, exp256(_mm256_sub_ps(_mm256_loadu_ps(tail), shift)));
                    for (size_t j = i; j < n; ++j)
                        sum += tail[j - i];
                }
                return static_cast<float>(static_cast<double>(top) + std::log(sum));
            }

            void add_scaled_exp (float* d, const float* s, size_t n, float shift, float f)
            {
                const __m256 by = _mm256_set1_ps(shift);
                const __m256 factor = _mm256_set1_ps(f);
                size_t i = 0;
                for (; i + 8 <= n; i += 8)
                    _mm256_storeu_ps(d + i, _mm256_fmadd_ps(factor, shifted_exp(_mm256_loadu_ps(s + i), by),
                        _mm256_loadu_ps(d + i)));
                if (i < n)
                {
                    float tail[8];
                    for (size_t j = 0; j < 8; ++j) tail[j] = i + j < n ? s[i + j] : shift;
                    _mm256_storeu_ps(tail, shifted_exp(_mm256_loadu_ps(tail), by));
                    for (size_t j = i; j < n; ++j)
                        d[j] += f * tail[j - i];
                }
            }

            void set_scaled_exp (float* d, const float* s, size_t n, float shift, float f, float c)
            {
                const __m256 by = _mm256_set1_ps(shift);
                const __m256 factor = _mm256_set1_ps(f);
                const __m256 offset = _mm256_set1_ps(c);
                size_t i = 0;
                for (; i + 8 <= n; i += 8)
                    _mm256_storeu_ps(d + i, _mm256_fmadd_ps(factor, shifted_exp(_mm256_loadu_ps(s + i), by), offset));
                if (i < n)
                {
                    float tail[8];
                    for (size_t j = 0; j < 8; ++j) tail[j] = i + j < n ? s[i + j] : shift;
                    _mm256_storeu_ps(tail, shifted_exp(_mm256_loadu_ps(tail), by));
                    for (size_t j = i; j < n; ++j)
                        d[j] = f * tail[j - i] + c;
                }
            }

            double floored_sum (const float* s, size_t n, float shift, float floor)
            {
                const __m256 by = _mm256_set1_ps(shift);
                const __m256 least = _mm256_set1_ps(floor);
                double sum = 0;
                __m256 total = _mm256_setzero_ps();
                size_t i = 0, gathered = 0;
                for (; i + 8 <= n; i += 8)
                {
                    total = _mm256_add_ps(total, _mm256_max_ps(_mm256_sub_ps(_mm256_loadu_ps(s + i), by), least));
                    if (++gathered == 128)
                    {
                        sum += sum8d(total);
                        total = _mm256_setzero_ps();
                        gathered = 0;
                    }
                }
                sum += sum8d(total);
                for (; i < n; ++i)
                {
                    const float v = s[i] - shift;
                    sum += v > floor ? v : floor;
                }
                return sum;
            }

            void gguf_matvec_rows (
                float* y,
                const float* x,
                const uint8_t* w,
                int type,
                long rows,
                long cols,
                size_t row_bytes,
                long n,
                long first,
                long last
            )
            {
                // The vectors of a pass: a row is decoded once for all of them.
                const long pass = 64;
                const long groups = cols / blocks::group_size;
                __m256 v[4];
                __m256 acc[pass];
                for (long r = first; r < last; ++r)
                {
                    const uint8_t* wr = w + static_cast<size_t>(r) * row_bytes;
                    for (long t0 = 0; t0 < n; t0 += pass)
                    {
                        const long count = n - t0 < pass ? n - t0 : pass;
                        for (long t = 0; t < count; ++t) acc[t] = _mm256_setzero_ps();
                        for (long g = 0; g < groups; ++g)
                        {
                            decode(type, wr, g, v);
                            const __m256 v0 = v[0], v1 = v[1], v2 = v[2], v3 = v[3];
                            const float* xg = x + static_cast<size_t>(t0) * static_cast<size_t>(cols) + g * 32;
                            for (long t = 0; t < count; ++t, xg += cols)
                            {
                                __m256 a = _mm256_fmadd_ps(v0, _mm256_loadu_ps(xg), acc[t]);
                                __m256 b = _mm256_mul_ps(v1, _mm256_loadu_ps(xg + 8));
                                a = _mm256_fmadd_ps(v2, _mm256_loadu_ps(xg + 16), a);
                                b = _mm256_fmadd_ps(v3, _mm256_loadu_ps(xg + 24), b);
                                acc[t] = _mm256_add_ps(a, b);
                            }
                        }
                        for (long t = 0; t < count; ++t)
                            y[static_cast<size_t>(t0 + t) * static_cast<size_t>(rows) + r] = sum8(acc[t]);
                    }
                }
            }

            namespace
            {
                /*
                    The blocks of the product: a block of gemm_mc rows and gemm_kc columns of A stays in
                    the second level of cache, a panel of gemm_kc rows and gemm_nr columns of B in the
                    first, while the kernel computes a block of gemm_mr rows and gemm_nr columns of C in
                    twelve registers.
                */
                const long gemm_mr = 6;
                const long gemm_nr = 16;
                const long gemm_kc = 256;
                const long gemm_mc = 72;
                const long gemm_nc = 1024;

                inline long smaller (long x, long y) { return x < y ? x : y; }

                // The offset of the element (i, j) of a matrix with these steps.
                inline long long at (long i, long i_step, long j, long j_step)
                {
                    return static_cast<long long>(i) * i_step + static_cast<long long>(j) * j_step;
                }

                /*
                    The rows ic to ic+mc and the columns pc to pc+kc of A, by panels of gemm_mr rows:
                    in a panel, the gemm_mr values of a column follow one another, and the rows past
                    the block read as zeros.
                */
                void pack_a (float* to, const float* a, long a_row, long a_col, long ic, long mc, long pc, long kc)
                {
                    for (long i0 = 0; i0 < mc; i0 += gemm_mr)
                    {
                        const long mr = smaller(gemm_mr, mc - i0);
                        const float* base = a + at(ic + i0, a_row, pc, a_col);
                        if (mr == gemm_mr && a_row == 1)
                        {
                            // The rows of the panel side by side in memory: the transpose of a matrix stored by rows.
                            for (long p = 0; p < kc; ++p, to += gemm_mr)
                            {
                                const float* s = base + static_cast<long long>(p) * a_col;
                                for (long r = 0; r < gemm_mr; ++r) to[r] = s[r];
                            }
                        }
                        else
                        {
                            for (long p = 0; p < kc; ++p, to += gemm_mr)
                            {
                                const float* s = base + static_cast<long long>(p) * a_col;
                                for (long r = 0; r < gemm_mr; ++r)
                                    to[r] = r < mr ? s[static_cast<long long>(r) * a_row] : 0.0f;
                            }
                        }
                    }
                }

                /*
                    The rows pc to pc+kc and the columns jc to jc+nc of B, by panels of gemm_nr columns:
                    in a panel, the gemm_nr values of a row follow one another, and the columns past
                    the block read as zeros.
                */
                void pack_b (float* to, const float* b, long b_row, long b_col, long pc, long kc, long jc, long nc)
                {
                    for (long j0 = 0; j0 < nc; j0 += gemm_nr)
                    {
                        const long nr = smaller(gemm_nr, nc - j0);
                        const float* base = b + at(pc, b_row, jc + j0, b_col);
                        if (nr == gemm_nr && b_col == 1)
                        {
                            for (long p = 0; p < kc; ++p, to += gemm_nr)
                            {
                                const float* s = base + static_cast<long long>(p) * b_row;
                                _mm256_store_ps(to, _mm256_loadu_ps(s));
                                _mm256_store_ps(to + 8, _mm256_loadu_ps(s + 8));
                            }
                        }
                        else
                        {
                            for (long p = 0; p < kc; ++p, to += gemm_nr)
                            {
                                const float* s = base + static_cast<long long>(p) * b_row;
                                for (long j = 0; j < gemm_nr; ++j)
                                    to[j] = j < nr ? s[static_cast<long long>(j) * b_col] : 0.0f;
                            }
                        }
                    }
                }

                // A row of 16 values of C: alpha*x + beta*C, C left unread when beta == 0.
                inline void update_row (float* c, __m256 x0, __m256 x1, __m256 alpha, float beta)
                {
                    if (beta == 0)
                    {
                        _mm256_storeu_ps(c, _mm256_mul_ps(alpha, x0));
                        _mm256_storeu_ps(c + 8, _mm256_mul_ps(alpha, x1));
                    }
                    else if (beta == 1)
                    {
                        _mm256_storeu_ps(c, _mm256_fmadd_ps(alpha, x0, _mm256_loadu_ps(c)));
                        _mm256_storeu_ps(c + 8, _mm256_fmadd_ps(alpha, x1, _mm256_loadu_ps(c + 8)));
                    }
                    else
                    {
                        const __m256 b = _mm256_set1_ps(beta);
                        _mm256_storeu_ps(c, _mm256_fmadd_ps(alpha, x0, _mm256_mul_ps(b, _mm256_loadu_ps(c))));
                        _mm256_storeu_ps(c + 8, _mm256_fmadd_ps(alpha, x1, _mm256_mul_ps(b, _mm256_loadu_ps(c + 8))));
                    }
                }

                /*
                    The block of mr rows and nr columns of C at c, from a panel of A and a panel of B
                    over kc values of p.  A block at the edge of C goes through a block of its own, read
                    from C where beta needs it, so that its values take the same arithmetic as those of
                    a whole block.
                */
                void kernel (long kc, const float* ap, const float* bp, float alpha, float beta, float* c,
                    long ldc, long mr, long nr)
                {
                    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
                    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
                    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
                    __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
                    __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();
                    for (long p = 0; p < kc; ++p, ap += gemm_mr, bp += gemm_nr)
                    {
                        const __m256 b0 = _mm256_load_ps(bp);
                        const __m256 b1 = _mm256_load_ps(bp + 8);
                        __m256 x = _mm256_broadcast_ss(ap);
                        c00 = _mm256_fmadd_ps(x, b0, c00);
                        c01 = _mm256_fmadd_ps(x, b1, c01);
                        x = _mm256_broadcast_ss(ap + 1);
                        c10 = _mm256_fmadd_ps(x, b0, c10);
                        c11 = _mm256_fmadd_ps(x, b1, c11);
                        x = _mm256_broadcast_ss(ap + 2);
                        c20 = _mm256_fmadd_ps(x, b0, c20);
                        c21 = _mm256_fmadd_ps(x, b1, c21);
                        x = _mm256_broadcast_ss(ap + 3);
                        c30 = _mm256_fmadd_ps(x, b0, c30);
                        c31 = _mm256_fmadd_ps(x, b1, c31);
                        x = _mm256_broadcast_ss(ap + 4);
                        c40 = _mm256_fmadd_ps(x, b0, c40);
                        c41 = _mm256_fmadd_ps(x, b1, c41);
                        x = _mm256_broadcast_ss(ap + 5);
                        c50 = _mm256_fmadd_ps(x, b0, c50);
                        c51 = _mm256_fmadd_ps(x, b1, c51);
                    }
                    const __m256 va = _mm256_set1_ps(alpha);
                    alignas(32) float edge[gemm_mr * gemm_nr];
                    const bool whole = mr == gemm_mr && nr == gemm_nr;
                    float* d = c;
                    long step = ldc;
                    if (!whole)
                    {
                        d = edge;
                        step = gemm_nr;
                        for (long i = 0; i < gemm_mr * gemm_nr; ++i) edge[i] = 0.0f;
                        if (beta != 0)
                            for (long r = 0; r < mr; ++r)
                                for (long j = 0; j < nr; ++j)
                                    edge[r * gemm_nr + j] = c[at(r, ldc, j, 1)];
                    }
                    update_row(d, c00, c01, va, beta);
                    update_row(d + at(1, step, 0, 0), c10, c11, va, beta);
                    update_row(d + at(2, step, 0, 0), c20, c21, va, beta);
                    update_row(d + at(3, step, 0, 0), c30, c31, va, beta);
                    update_row(d + at(4, step, 0, 0), c40, c41, va, beta);
                    update_row(d + at(5, step, 0, 0), c50, c51, va, beta);
                    if (!whole)
                        for (long r = 0; r < mr; ++r)
                            for (long j = 0; j < nr; ++j)
                                c[at(r, ldc, j, 1)] = edge[r * gemm_nr + j];
                }
            }

            long gemm_work_floats (
            )
            {
                return gemm_mc * gemm_kc + gemm_kc * gemm_nc;
            }

            void gemm (
                long m,
                long n,
                long k,
                float alpha,
                const float* a,
                long a_row,
                long a_col,
                const float* b,
                long b_row,
                long b_col,
                float beta,
                float* c,
                long ldc,
                float* work
            )
            {
                if (m <= 0 || n <= 0) return;
                if (k <= 0)
                {
                    // An empty sum: beta*C, zeros without reading C when beta == 0.
                    for (long i = 0; i < m; ++i)
                        for (long j = 0; j < n; ++j)
                        {
                            float& d = c[at(i, ldc, j, 1)];
                            d = beta == 0 ? 0.0f : beta * d;
                        }
                    return;
                }
                float* ap = work;
                float* bp = work + gemm_mc * gemm_kc;
                for (long jc = 0; jc < n; jc += gemm_nc)
                {
                    const long nc = smaller(gemm_nc, n - jc);
                    for (long pc = 0; pc < k; pc += gemm_kc)
                    {
                        const long kc = smaller(gemm_kc, k - pc);
                        // The later blocks of p add to what the first one wrote.
                        const float beta_now = pc == 0 ? beta : 1.0f;
                        pack_b(bp, b, b_row, b_col, pc, kc, jc, nc);
                        for (long ic = 0; ic < m; ic += gemm_mc)
                        {
                            const long mc = smaller(gemm_mc, m - ic);
                            pack_a(ap, a, a_row, a_col, ic, mc, pc, kc);
                            for (long jr = 0; jr < nc; jr += gemm_nr)
                                for (long ir = 0; ir < mc; ir += gemm_mr)
                                    kernel(kc, ap + at(ir, kc, 0, 0), bp + at(jr, kc, 0, 0), alpha, beta_now,
                                        c + at(ic + ir, ldc, jc + jr, 1), ldc, smaller(gemm_mr, mc - ir),
                                        smaller(gemm_nr, nc - jr));
                        }
                    }
                }
            }

            void mamba3_channels (
                size_t P,
                size_t N,
                size_t R,
                float* s,
                const float* k,
                const float* k_before,
                const float* q,
                const float* now,
                const float* before,
                float alpha,
                float* y
            )
            {
                const __m256 a = _mm256_set1_ps(alpha);
                const size_t vec = N - N % 8;
                for (size_t p = 0; p < P; ++p)
                {
                    float* sp = s + p * N;
                    const float* np = now + p * R;
                    const float* bp = before + p * R;
                    float* yp = y + p * R;
                    __m256 acc[8];
                    for (size_t r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
                    for (size_t n = 0; n < vec; n += 8)
                    {
                        __m256 v = _mm256_mul_ps(a, _mm256_loadu_ps(sp + n));
                        for (size_t r = 0; r < R; ++r)
                        {
                            v = _mm256_fmadd_ps(_mm256_set1_ps(bp[r]), _mm256_loadu_ps(k_before + r * N + n), v);
                            v = _mm256_fmadd_ps(_mm256_set1_ps(np[r]), _mm256_loadu_ps(k + r * N + n), v);
                        }
                        _mm256_storeu_ps(sp + n, v);
                        for (size_t r = 0; r < R; ++r)
                            acc[r] = _mm256_fmadd_ps(v, _mm256_loadu_ps(q + r * N + n), acc[r]);
                    }
                    for (size_t r = 0; r < R; ++r) yp[r] = sum8(acc[r]);
                    for (size_t n = vec; n < N; ++n)
                    {
                        float v = alpha * sp[n];
                        for (size_t r = 0; r < R; ++r) v += bp[r] * k_before[r * N + n] + np[r] * k[r * N + n];
                        sp[n] = v;
                        for (size_t r = 0; r < R; ++r) yp[r] += v * q[r * N + n];
                    }
                }
            }

            void delta_rule_token (
                size_t dk,
                size_t dv,
                float* S,
                const float* k,
                const float* v,
                const float* q,
                float a,
                float beta,
                float* u,
                float* delta,
                float* o
            )
            {
                const size_t full = dv & ~size_t(7);
                // u = a*trans(S)*k, then delta = beta*(v - u).
                for (size_t j = 0; j < full; j += 8)
                {
                    __m256 acc = _mm256_setzero_ps();
                    for (size_t i = 0; i < dk; ++i)
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(S + i * dv + j), _mm256_set1_ps(k[i]), acc);
                    acc = _mm256_mul_ps(acc, _mm256_set1_ps(a));
                    _mm256_storeu_ps(u + j, acc);
                    _mm256_storeu_ps(delta + j, _mm256_mul_ps(_mm256_set1_ps(beta),
                        _mm256_sub_ps(_mm256_loadu_ps(v + j), acc)));
                }
                for (size_t j = full; j < dv; ++j)
                {
                    float acc = 0;
                    for (size_t i = 0; i < dk; ++i)
                        acc += S[i * dv + j] * k[i];
                    u[j] = acc * a;
                    delta[j] = beta * (v[j] - u[j]);
                }
                // S = a*S + k*trans(delta), and o = trans(S)*q with the new S.
                for (size_t j = 0; j < dv; ++j)
                    if (o) o[j] = 0;
                const __m256 va = _mm256_set1_ps(a);
                for (size_t i = 0; i < dk; ++i)
                {
                    float* Si = S + i * dv;
                    const __m256 ki = _mm256_set1_ps(k[i]);
                    const __m256 qi = _mm256_set1_ps(q ? q[i] : 0.0f);
                    for (size_t j = 0; j < full; j += 8)
                    {
                        const __m256 s = _mm256_fmadd_ps(ki, _mm256_loadu_ps(delta + j), _mm256_mul_ps(va,
                            _mm256_loadu_ps(Si + j)));
                        _mm256_storeu_ps(Si + j, s);
                        if (o)
                            _mm256_storeu_ps(o + j, _mm256_fmadd_ps(s, qi, _mm256_loadu_ps(o + j)));
                    }
                    for (size_t j = full; j < dv; ++j)
                    {
                        Si[j] = a * Si[j] + k[i] * delta[j];
                        if (o) o[j] += Si[j] * q[i];
                    }
                }
            }

            void delta_rule_token_gradient (
                size_t dk,
                size_t dv,
                const float* prev,
                const float* k,
                const float* v,
                const float* q,
                const float* go,
                float a,
                float beta,
                float* dS,
                float* dq,
                float* dkey,
                float* dval,
                float* dg,
                float* dbeta,
                float* work
            )
            {
                float* u = work;
                float* delta = work + dv;
                float* ddelta = work + 2 * dv;
                float* du = work + 3 * dv;
                const size_t full = dv & ~size_t(7);
                const __m256 va = _mm256_set1_ps(a);
                // u = a*trans(prev)*k and delta = beta*(v - u).
                for (size_t j = 0; j < full; j += 8)
                {
                    __m256 acc = _mm256_setzero_ps();
                    for (size_t i = 0; i < dk; ++i)
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(prev + i * dv + j), _mm256_set1_ps(k[i]), acc);
                    acc = _mm256_mul_ps(acc, va);
                    _mm256_storeu_ps(u + j, acc);
                    _mm256_storeu_ps(delta + j, _mm256_mul_ps(_mm256_set1_ps(beta),
                        _mm256_sub_ps(_mm256_loadu_ps(v + j), acc)));
                }
                for (size_t j = full; j < dv; ++j)
                {
                    float acc = 0;
                    for (size_t i = 0; i < dk; ++i)
                        acc += prev[i * dv + j] * k[i];
                    u[j] = acc * a;
                    delta[j] = beta * (v[j] - u[j]);
                }
                for (size_t j = 0; j < dv; ++j)
                    ddelta[j] = 0;
                /*
                    Row by row: the output trans(S)*q with S = a*prev + k*trans(delta) gives dq, dS takes
                    q*trans(go), then delta = beta*(v - u) and S = S' + k*trans(delta) give ddelta and the part of
                    dk through delta.
                */
                for (size_t i = 0; i < dk; ++i)
                {
                    const float* Pi = prev + i * dv;
                    float* Di = dS + i * dv;
                    const __m256 ki = _mm256_set1_ps(k[i]), qi = _mm256_set1_ps(q[i]);
                    __m256 sq = _mm256_setzero_ps(), sk = _mm256_setzero_ps();
                    for (size_t j = 0; j < full; j += 8)
                    {
                        const __m256 d = _mm256_loadu_ps(delta + j), g = _mm256_loadu_ps(go + j);
                        const __m256 st = _mm256_fmadd_ps(ki, d, _mm256_mul_ps(va, _mm256_loadu_ps(Pi + j)));
                        sq = _mm256_fmadd_ps(st, g, sq);
                        const __m256 ds = _mm256_fmadd_ps(qi, g, _mm256_loadu_ps(Di + j));
                        _mm256_storeu_ps(Di + j, ds);
                        sk = _mm256_fmadd_ps(ds, d, sk);
                        _mm256_storeu_ps(ddelta + j, _mm256_fmadd_ps(ds, ki, _mm256_loadu_ps(ddelta + j)));
                    }
                    double tq = sum8d(sq), tk = sum8d(sk);
                    for (size_t j = full; j < dv; ++j)
                    {
                        const float st = a * Pi[j] + k[i] * delta[j];
                        tq += static_cast<double>(st) * go[j];
                        Di[j] += q[i] * go[j];
                        tk += static_cast<double>(Di[j]) * delta[j];
                        ddelta[j] += Di[j] * k[i];
                    }
                    dq[i] += static_cast<float>(tq);
                    dkey[i] += static_cast<float>(tk);
                }
                // delta = beta*(v - u)
                double b = 0;
                for (size_t j = 0; j < dv; ++j)
                {
                    dval[j] = beta * ddelta[j];
                    du[j] = -beta * ddelta[j];
                    b += static_cast<double>(ddelta[j]) * (v[j] - u[j]);
                }
                // u = trans(S')*k with S' = a*prev, then S' = a*prev.
                double gsum = 0;
                for (size_t i = 0; i < dk; ++i)
                {
                    const float* Pi = prev + i * dv;
                    float* Di = dS + i * dv;
                    const __m256 ki = _mm256_set1_ps(k[i]);
                    __m256 sk = _mm256_setzero_ps(), sg = _mm256_setzero_ps();
                    for (size_t j = 0; j < full; j += 8)
                    {
                        const __m256 sp = _mm256_mul_ps(va, _mm256_loadu_ps(Pi + j));
                        const __m256 w = _mm256_loadu_ps(du + j);
                        const __m256 d = _mm256_fmadd_ps(ki, w, _mm256_loadu_ps(Di + j));
                        sk = _mm256_fmadd_ps(sp, w, sk);
                        sg = _mm256_fmadd_ps(d, sp, sg);
                        _mm256_storeu_ps(Di + j, _mm256_mul_ps(va, d));
                    }
                    double tk = sum8d(sk), tg = sum8d(sg);
                    for (size_t j = full; j < dv; ++j)
                    {
                        const float sp = a * Pi[j];
                        const float d = Di[j] + k[i] * du[j];
                        tk += static_cast<double>(sp) * du[j];
                        tg += static_cast<double>(d) * sp;
                        Di[j] = a * d;
                    }
                    dkey[i] += static_cast<float>(tk);
                    gsum += tg;
                }
                *dg = static_cast<float>(gsum);
                *dbeta = static_cast<float>(b);
            }
        }
    }
}

#else // DLIB_AVX2_KERNELS_BUILT

namespace dlib
{
    namespace avx2
    {
        namespace kernels
        {
            bool compiled (
            )
            {
                return false;
            }

            void tanh (float*, const float*, size_t) {}
            void sigmoid (float*, const float*, size_t) {}
            void silu (float*, const float*, size_t) {}
            void gelu (float*, const float*, size_t) {}
            void mish (float*, const float*, size_t) {}
            void elu (float*, const float*, size_t, float) {}
            void softmax_rows (float*, const float*, size_t, size_t, bool) {}
            float log_sum_exp (const float*, size_t) { return 0; }
            void add_scaled_exp (float*, const float*, size_t, float, float) {}
            void set_scaled_exp (float*, const float*, size_t, float, float, float) {}
            double floored_sum (const float*, size_t, float, float) { return 0; }
            void gguf_matvec_rows (float*, const float*, const uint8_t*, int, long, long, size_t, long, long, long) {}
            long gemm_work_floats () { return 0; }
            void gemm (long, long, long, float, const float*, long, long, const float*, long, long, float, float*, long,
                float*) {}
            void mamba3_channels (size_t, size_t, size_t, float*, const float*, const float*, const float*, const float*,
                const float*, float, float*) {}
            void delta_rule_token (size_t, size_t, float*, const float*, const float*, const float*, float, float,
                float*, float*, float*) {}
            void delta_rule_token_gradient (size_t, size_t, const float*, const float*, const float*, const float*,
                const float*, float, float, float*, float*, float*, float*, float*, float*, float*) {}
        }
    }
}

#endif // DLIB_AVX2_KERNELS_BUILT

#endif // DLIB_AVX2_KERNELS_CPP_
