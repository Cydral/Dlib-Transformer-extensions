// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef DLIB_AVX2_KERNELS_H_
#define DLIB_AVX2_KERNELS_H_

#include <cstddef>
#include <cstdint>

namespace dlib
{
    namespace avx2
    {
        namespace kernels
        {
            /*!
                The functions of this namespace are compiled for AVX2, FMA and F16C whatever the
                instructions the rest of the library is compiled for (avx2_kernels.cpp has its
                own compiler options).  A program calls them only on a processor that has these
                instructions, which avx2::is_available() tells; avx2_dlib.h holds the functions
                that take tensors and call them.

                They take pointers and sizes, and avx2_kernels.cpp includes no other header of
                dlib than this one and gguf_blocks.h, read under another namespace: no inline
                function of the library is then compiled a second time with other instructions
                and kept by the linker for the whole program.
            !*/

            bool compiled (
            );
            /*!
                ensures
                    - returns true when the build compiled the functions below: an x86 target
                      whose compiler was given the instructions.  The other functions do
                      nothing when it returns false.
            !*/

            void tanh (float* d, const float* s, size_t n);
            void sigmoid (float* d, const float* s, size_t n);
            void silu (float* d, const float* s, size_t n);
            void gelu (float* d, const float* s, size_t n);
            void mish (float* d, const float* s, size_t n);
            void elu (float* d, const float* s, size_t n, float alpha);
            /*!
                requires
                    - d and s point to n values; they are the same pointer or do not overlap.
                ensures
                    - d[i] receives the function of s[i], as cpu::tanh(), cpu::sigmoid(),
                      cpu::silu(), cpu::gelu(), cpu::mish() and cpu::elu() compute it, eight
                      values at a time.  The exponentials are polynomials whose results lie
                      within a few units of the last place of those of the math library;
                      gelu() uses an approximation of the error function whose absolute error
                      stays under 1.5e-7.  A value that is not a number stays one.
            !*/

            void softmax_rows (float* d, const float* s, size_t rows, size_t n, bool zero_empty_rows);
            /*!
                requires
                    - d and s point to rows*n values; they are the same pointer or do not
                      overlap.
                ensures
                    - Each row of n consecutive values of s becomes, in d,
                      exp(s - max)/sum(exp(s - max)) over the row, as cpu::softmax() computes
                      it: a row that holds a value that is not a number, or whose largest
                      value is infinite, becomes values that are not numbers.
                    - With zero_empty_rows, a row whose values are all minus infinity, or not
                      numbers, becomes zeros, as the rows of cpu::softmax() over the columns
                      do: such a row is a row of an attention that every position masks.
            !*/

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
            );
            /*!
                requires
                    - The arguments of cpu::gguf_matvec(): w holds rows rows of row_bytes
                      bytes in the GGUF format type, x holds n vectors of cols values and y
                      n vectors of rows values.
                    - 0 <= first <= last <= rows
                ensures
                    - y[t*rows + r] receives the product of row r of the matrix with the
                      vector t, for every r in [first, last) and every t in [0, n).  Calls
                      over disjoint ranges of rows write disjoint values and can run on
                      different threads.
            !*/

            long gemm_work_floats (
            );
            /*!
                ensures
                    - returns how many floats the work buffer of gemm() holds: the panels of
                      both matrices that one call packs.  0 when compiled() is false.
            !*/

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
            );
            /*!
                requires
                    - m >= 0, n >= 0, k >= 0, ldc >= n
                    - For 0 <= i < m, 0 <= p < k and 0 <= j < n, the left matrix holds
                      A(i,p) == a[i*a_row + p*a_col] and the right matrix
                      B(p,j) == b[p*b_row + j*b_col]: a step of 1 along the columns reads a
                      matrix stored by rows, a step of 1 along the rows its transpose.
                    - c points to m rows of ldc floats and overlaps neither a nor b.
                    - work points to gemm_work_floats() floats aligned on 32 bytes.
                ensures
                    - For 0 <= i < m and 0 <= j < n, c[i*ldc + j] receives
                      alpha*sum(A(i,p)*B(p,j)) + beta*c[i*ldc + j], the other values of c left
                      alone.  The products are added with fused multiply-adds, by blocks of 256
                      values of p, the first of which applies beta: the sums run in another
                      order than those of cpu_dlib.h, whose results they follow within the
                      rounding of single precision.  With beta == 0, c is written without being
                      read, so that the values it held, numbers or not, take no part.
                    - Calls over disjoint rows or columns of c, each with a work buffer of its
                      own, can run on different threads.
            !*/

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
            );
            /*!
                requires
                    - 0 < R <= 8
                    - s points to P rows of N values, the states of the P channels of a head;
                      k, k_before and q to R rows of N values; now, before and y to P rows of
                      R values.
                    - y overlaps none of the other arrays.
                ensures
                    - One token through the channels of a head of a Mamba-3 layer, as
                      cpu::mamba3_step() computes it: for each channel p and each n,
                        s[p][n] = alpha*s[p][n] + sum over r of (before[p][r]*k_before[r][n]
                                                                + now[p][r]*k[r][n])
                      then y[p][r] receives the dot product of the new row s[p] with q[r].
                      The sums run eight values of n at a time with fused multiply-adds, in
                      another order than the loop of cpu_dlib.cpp, whose results they follow
                      within the rounding of single precision.
            !*/
        }
    }
}

#endif // DLIB_AVX2_KERNELS_H_
