// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef DLIB_DNN_AVX2_DLIB_H_
#define DLIB_DNN_AVX2_DLIB_H_

/*
    This file contains the functions of the tensor tools written for the processors with AVX2,
    FMA and F16C.  tensor_tools.cpp calls them, on such a processor, in place of those of
    cpu_dlib.h: use the tt:: functions, which choose at run time.
*/

#include "tensor.h"
#include "operation_mode.h"
#include <vector>

namespace dlib
{
    namespace avx2
    {

    // -----------------------------------------------------------------------------------

        bool is_available (
        );
        /*!
            ensures
                - returns true when the functions of this file compute: the processor has AVX2,
                  FMA and F16C, with POPCNT, BMI1, BMI2, LZCNT and MOVBE that Visual Studio or
                  clang-cl may emit beside them with /arch:AVX2, the system saves their registers,
                  the build compiled the kernels (avx2_kernels.h), and DLIB_DISABLE_CPU_FEATURES
                  names none of these instructions (simd/cpu_features.h).  The answer never
                  changes during a run.
        !*/

    // -----------------------------------------------------------------------------------

        bool tanh (
            tensor& dest,
            const tensor& src
        );

        bool sigmoid (
            tensor& dest,
            const tensor& src
        );

        bool silu (
            tensor& dest,
            const tensor& src
        );

        bool gelu (
            tensor& dest,
            const tensor& src
        );

        bool mish (
            tensor& dest,
            const tensor& src
        );

        bool elu (
            tensor& dest,
            const tensor& src,
            const float alpha
        );
        /*!
            requires
                - The requirements of the functions of the same names of tensor_tools.h.
            ensures
                - returns false and leaves dest alone when is_available() is false.
                - Otherwise computes what the function of the same name of cpu_dlib.h
                  computes, eight values at a time, and returns true.  The results differ
                  from those of cpu_dlib.h by the rounding of the exponentials, a few units
                  of the last place, and for gelu() by an approximation of the error function
                  within 1.5e-7.
        !*/

    // -----------------------------------------------------------------------------------

        bool softmax (
            tensor& dest,
            const tensor& src,
            operation_mode mode
        );

        bool softmax_all (
            tensor& dest,
            const tensor& src
        );
        /*!
            requires
                - The requirements of the functions of the same names of tensor_tools.h.
            ensures
                - returns false and leaves dest alone when is_available() is false, or when
                  the values of a softmax do not follow one another in memory: the mode
                  CHANNEL_WISE over tensors with several rows or columns.
                - Otherwise computes what the function of the same name of cpu_dlib.h
                  computes and returns true.
        !*/

    // -----------------------------------------------------------------------------------

        bool cross_entropy_rows (
            const tensor& logits,
            tensor& grad,
            const std::vector<long>& rows,
            const std::vector<unsigned long>& targets,
            double label_smoothing,
            double z_loss_weight,
            double& loss
        );
        /*!
            requires
                - The requirements of npu::cross_entropy_rows(): logits.k() == 1, logits holds
                  num_samples()*nr() rows of nc() logits, rows.size() == targets.size(), every
                  row < num_samples()*nr() and listed once, every target < nc(), and grad has
                  the dimensions of logits and holds zeros at the rows not listed.
            ensures
                - returns false and leaves the outputs alone when is_available() is false.
                - Otherwise computes what compute_loss_cross_entropy_per_token of cpu_dlib.h
                  computes for the positions listed, the mean over them of the cross entropy
                  with label smoothing and z-loss into loss and its gradient into grad, and
                  returns true. The kernels read each row three times (its largest value, the
                  sum of its exponentials, then its gradient), four with label smoothing, and
                  one thread writes it.
        !*/

        bool log_softmax_rows (
            std::vector<float>& lse,
            std::vector<float>& target_log_probs,
            const tensor& logits,
            const std::vector<long>& rows,
            const std::vector<unsigned long>& targets
        );

        bool add_softmax_rows_gradient (
            tensor& grad,
            const tensor& logits,
            const std::vector<long>& rows,
            const std::vector<unsigned long>& targets,
            const std::vector<float>& lse,
            const std::vector<float>& coefficients
        );
        /*!
            requires
                - The requirements of the functions of the same names of tensor_tools.h.
            ensures
                - returns false and leaves the outputs alone when is_available() is false.
                - Otherwise computes what the function of the same name of cpu_dlib.h
                  computes, the rows in parallel and eight values of a row at a time, and
                  returns true.  The results differ from those of cpu_dlib.h by the rounding
                  of the exponentials and of the sums, gathered in double precision.
        !*/

    // -----------------------------------------------------------------------------------

        bool gguf_matvec (
            tensor& dest,
            const tensor& src,
            const tensor& weights,
            int type,
            long rows,
            long cols,
            size_t row_bytes
        );
        /*!
            requires
                - The requirements of tt::gguf_matvec().
            ensures
                - returns false and leaves dest alone when is_available() is false.
                - Otherwise computes what cpu::gguf_matvec() computes and returns true.  Each
                  group of 32 weights is decoded once for all the vectors of src and
                  multiplied with fused operations; the rows of a large product are shared
                  among the threads of dlib (parallel_for).  The sums run in another order
                  than those of cpu::gguf_matvec(), whose results they follow within the
                  rounding of single precision.
        !*/

    // -----------------------------------------------------------------------------------

        bool gemm (
            float beta,
            float* dest,
            long dest_rows,
            long dest_cols,
            size_t dest_step,
            float alpha,
            const float* lhs,
            long lhs_rows,
            long lhs_cols,
            size_t lhs_step,
            bool trans_lhs,
            const float* rhs,
            long rhs_rows,
            long rhs_cols,
            size_t rhs_step,
            bool trans_rhs,
            long planes
        );
        /*!
            requires
                - planes >= 1
                - lhs holds planes matrices of lhs_rows rows and lhs_cols columns, each stored
                  by rows, the plane t starting at lhs + t*lhs_step: a step of 0 gives every
                  plane the same matrix.  The same holds for rhs and dest.
            ensures
                - returns false and leaves dest alone when is_available() is false, when the
                  dimensions make no product (with L == trans_lhs ? trans(plane of lhs) : plane
                  of lhs and R the same for rhs: L.nc() == R.nr() and a plane of dest of
                  L.nr() rows and R.nc() columns), or when the values of dest overlap those of
                  lhs or rhs, or one another (a step of dest other than 0 below a plane).
                - Otherwise performs, for t = 0 to planes-1,
                      plane t of dest = alpha*L(t)*R(t) + beta*(plane t of dest)
                  with kernels::gemm(), as tt::gemm() does, and returns true.  The planes, or
                  the rows or the columns of a large product, are shared among the threads of
                  dlib (parallel_for); a dest that every plane shares takes them one after the
                  other, in this order.  The sums run in another order than those of the
                  matrix product of dlib, whose results they follow within the rounding of
                  single precision.
                - tt::gemm() calls this function when the build defines DLIB_AVX2_GEMM: the
                  products of a program then depend on the processor, which a program that
                  compares its results with those of another computer may not want.
        !*/

    // -----------------------------------------------------------------------------------

    }
}

#ifdef NO_MAKEFILE
#include "avx2_dlib.cpp"
#endif

#endif // DLIB_DNN_AVX2_DLIB_H_
