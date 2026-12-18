// Copyright (C) 2015  Davis E. King (davis@dlib.net)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef DLIB_TeNSOR_TOOLS_CPP_
#define DLIB_TeNSOR_TOOLS_CPP_

#include "tensor_tools.h"
#include "avx2_kernels.h"
#include "../string.h"
#include <atomic>
#include <limits>
#include <ostream>

/*
    DLIB_NPU_TRY(f(args)) offers the operation to the NPU module and returns when it computed
    it; otherwise the host path that follows runs, timed when the routing asked for a host
    measurement. Without DLIB_USE_NPU it expands to nothing.
*/
#ifdef DLIB_USE_NPU
#define DLIB_NPU_TRY(call) if (::dlib::npu::call) return; ::dlib::npu::cpu_measure dlib_npu_measure_
#else
#define DLIB_NPU_TRY(call)
#endif

/*
    DLIB_AVX2_TRY(call) runs the function of avx2_dlib.h when the processor runs it and the
    function covers its arguments, and returns; otherwise the function of cpu_dlib.h that
    follows computes.  The processor is asked at run time (avx2::is_available()), so that one
    build serves every x86 processor.
*/
#define DLIB_AVX2_TRY(call) if (::dlib::avx2::call) return

namespace dlib
{
    namespace
    {
        std::atomic<bool>& dnn_prefer_fastest_algo (
        )
        {
            static std::atomic<bool> var(true);
            return var;
        }
    }

    bool dnn_prefer_fastest_algorithms (
    )
    {
        return dnn_prefer_fastest_algo();
    }

    void set_dnn_prefer_fastest_algorithms(
    )
    {
        dnn_prefer_fastest_algo() = true;
    }

    void set_dnn_prefer_smallest_algorithms(
    )
    {
        dnn_prefer_fastest_algo() = false;
    }

#ifndef DLIB_USE_NPU
    // The run-time control of npu_dlib.h in a build without DLIB_USE_NPU: no device, nothing
    // routed, so that programs can call it unconditionally.
    namespace npu
    {
        bool is_compiled_in () { return false; }
        bool is_available () { return false; }
        std::string unavailable_reason () { return "dlib was built without DLIB_USE_NPU"; }
        std::string device_name () { return std::string(); }
        std::vector<std::string> device_names () { return std::vector<std::string>(); }
        bool uses_half_precision () { return false; }
        bool has_single_precision_device () { return false; }
        void restrict_to_device (int) {}
        std::string runtime_version () { return std::string(); }
        void set_routing (routing) {}
        routing get_routing () { return routing::never; }
        void set_synchronous_compilation (bool) {}
        exact_scope::exact_scope () {}
        exact_scope::~exact_scope () {}
        std::vector<op_statistics> get_statistics () { return std::vector<op_statistics>(); }
        void reset_statistics () {}
        void print_status (std::ostream& out)
        {
#ifdef DLIB_USE_CUDA
            out << "dlib NPU routing\n  build    : without DLIB_USE_NPU, primary target CUDA\n";
#else
            out << "dlib NPU routing\n  build    : without DLIB_USE_NPU, primary target host\n";
#endif
        }
    }
#endif
}

namespace dlib { namespace tt
{

// ----------------------------------------------------------------------------------------

    void inverse_norms (
        resizable_tensor& invnorms,
        const tensor& data,
        const double eps
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::inverse_norms(invnorms, data, eps);
#else
        DLIB_NPU_TRY(inverse_norms(invnorms, data, eps));
        invnorms = reciprocal(sqrt(sum_cols(squared(mat(data))) + eps));
#endif
    }

    void inverse_sqrt(
        tensor& dest,
        const tensor& src,
        const double eps
    )
    {
        DLIB_CASSERT(dest.size() == src.size());

#ifdef DLIB_USE_CUDA
        cuda::inverse_sqrt(dest, src, eps);
#else
        DLIB_NPU_TRY(inverse_sqrt(dest, src, eps));
        dest = reciprocal(sqrt(mat(src) + eps));
#endif
    }

    void divide_by_sqrt(
        tensor& dest,
        const tensor& num,
        const tensor& sqnorm,
        const double eps
    )
    {
        DLIB_CASSERT(dest.size() == num.size() && dest.size() == sqnorm.size());

#ifdef DLIB_USE_CUDA
        cuda::divide_by_sqrt(dest, num, sqnorm, eps);
#else
        DLIB_NPU_TRY(divide_by_sqrt(dest, num, sqnorm, eps));
        cpu::divide_by_sqrt(dest, num, sqnorm, eps);
#endif
    }

    void dot_prods (
        resizable_tensor& out,
        const tensor& lhs,
        const tensor& rhs
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::dot_prods(out, lhs, rhs);
#else
        DLIB_NPU_TRY(dot_prods(out, lhs, rhs));
        out = sum_cols(pointwise_multiply(mat(lhs), mat(rhs))); 
#endif
    }

    void dot_prods (
        bool add_to,
        tensor& out,
        const tensor& lhs,
        const tensor& rhs
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::dot_prods(add_to, out, lhs, rhs);
#else
        DLIB_NPU_TRY(dot_prods(add_to, out, lhs, rhs));
        if (add_to)
            out += sum_cols(pointwise_multiply(mat(lhs), mat(rhs))); 
        else
            out = sum_cols(pointwise_multiply(mat(lhs), mat(rhs))); 
#endif
    }

    void scale_columns (
        tensor& out,
        const tensor& m,
        const tensor& v
    )
    {
        DLIB_CASSERT(have_same_dimensions(out,m));
        DLIB_CASSERT(is_vector(v));
        if (m.size() == 0 && v.size() == 0)
            return;
        DLIB_CASSERT(m.size() != 0);
        DLIB_CASSERT(m.size()/m.num_samples() == v.size());

#ifdef DLIB_USE_CUDA
        cuda::scale_columns(out, m, v);
#else
        DLIB_NPU_TRY(scale_columns(out, m, v));
        out = scale_columns(mat(m), mat(v));
#endif
    }

    void scale_rows (
        tensor& out,
        const tensor& m,
        const tensor& v
    )
    {
        DLIB_CASSERT(have_same_dimensions(out,m));
        DLIB_CASSERT(is_vector(v));
        if (m.size() == 0 && v.size() == 0)
            return;
        DLIB_CASSERT(m.size() != 0);
        DLIB_CASSERT(m.num_samples() == static_cast<long long>(v.size()));

#ifdef DLIB_USE_CUDA
        cuda::scale_rows(out, m, v);
#else
        DLIB_NPU_TRY(scale_rows(out, m, v));
        out = scale_rows(mat(m), mat(v));
#endif
    }

    void scale_rows2 (
        float beta, 
        tensor& out,
        const tensor& m1,
        const tensor& m2,
        const tensor& v1,
        const tensor& v2
    )
    {
        DLIB_CASSERT(have_same_dimensions(out,m1));
        DLIB_CASSERT(have_same_dimensions(out,m2));
        DLIB_CASSERT(have_same_dimensions(v1,v2));
        DLIB_CASSERT(is_vector(mat(v1))); 
        DLIB_CASSERT(static_cast<long long>(v1.size()) == m1.num_samples());

#ifdef DLIB_USE_CUDA
        cuda::scale_rows2(beta, out, m1, m2, v1, v2);
#else
        DLIB_NPU_TRY(scale_rows2(beta, out, m1, m2, v1, v2));
        if (beta == 0)
            out = scale_rows(mat(m1) - scale_rows(mat(m2),mat(v1)), mat(v2));
        else
            out = beta*mat(out) + scale_rows(mat(m1) - scale_rows(mat(m2),mat(v1)), mat(v2));
#endif
    }

// ----------------------------------------------------------------------------------------

    void exp (
        tensor& dest,
        const tensor& src
    )
    {
        DLIB_CASSERT(dest.size() == src.size());

#ifdef DLIB_USE_CUDA
        cuda::exp(dest,src);
#else
        DLIB_NPU_TRY(exp(dest, src));
        dest = exp(mat(src));
#endif
    }

// ----------------------------------------------------------------------------------------

    void log (
        tensor& dest,
        const tensor& src
    )
    {
        DLIB_CASSERT(dest.size() == src.size());

#ifdef DLIB_USE_CUDA
        cuda::log(dest,src);
#else
        DLIB_NPU_TRY(log(dest, src));
        dest = log(mat(src));
#endif
    }

// ----------------------------------------------------------------------------------------

    void log10 (
        tensor& dest,
        const tensor& src
    )
    {
        DLIB_CASSERT(dest.size() == src.size());

#ifdef DLIB_USE_CUDA
        cuda::log10(dest,src);
#else
        DLIB_NPU_TRY(log10(dest, src));
        dest = log10(mat(src));
#endif
    }

// ----------------------------------------------------------------------------------------

    void gemm (
        float beta,
        tensor& dest,
        float alpha,
        const tensor& lhs,
        bool trans_lhs,
        const tensor& rhs,
        bool trans_rhs,
        operation_mode mode
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::gemm(beta, dest, alpha, lhs, trans_lhs, rhs, trans_rhs, mode);
#else
        /*
            The inner sizes of a product agree, and dest holds its result: the product of matrices checks
            them in a debug build alone, and a layer read from damaged bytes, whose view of its parameters
            has other dimensions than its input, is refused here with a dlib::error, which a program may
            catch, rather than read past its parameters. The rows of a tensor are its samples and its
            columns the values of each, counted from its dimensions, an empty view included. A product
            with an empty operand writes nothing, as for an empty batch; over no inner value with a dest
            that holds values, which no layer computes, it is refused.
        */
        if (mode == operation_mode::CHANNEL_WISE)
        {
            const auto rows = [](const tensor& t) { return static_cast<unsigned long long>(t.num_samples()); };
            const auto cols = [](const tensor& t)
            {
                return static_cast<unsigned long long>(t.k()) * static_cast<unsigned long long>(t.nr()) *
                    static_cast<unsigned long long>(t.nc());
            };
            if (!((trans_lhs ? rows(lhs) : cols(lhs)) == (trans_rhs ? cols(rhs) : rows(rhs)) &&
                rows(dest) == (trans_lhs ? cols(lhs) : rows(lhs)) && cols(dest) == (trans_rhs ? rows(rhs) : cols(rhs))))
                throw dlib::error("tt::gemm(): the sizes of a product do not agree");
            if (lhs.size() == 0 || rhs.size() == 0)
            {
                if (dest.size() != 0)
                    throw dlib::error("tt::gemm(): a product over no inner value");
                return;
            }
        }
        DLIB_NPU_TRY(gemm(beta, dest, alpha, lhs, trans_lhs, rhs, trans_rhs, mode));
#ifdef DLIB_AVX2_GEMM
        /*
            The values of a tensor that planes of rows*cols values, one every step values (0 for one
            plane that all share), take: a geometry the tensor cannot hold is left to the product of
            dlib, which checks it.
        */
        const auto holds = [](const tensor& t, long planes, long rows, long cols, size_t step)
        {
            return t.size() != 0 && planes >= 1 && rows >= 0 && cols >= 0 &&
                static_cast<size_t>(planes - 1) * step + static_cast<size_t>(rows) * static_cast<size_t>(cols)
                    <= t.size();
        };
#endif
        if (mode == operation_mode::CHANNEL_WISE)
        {
#ifdef DLIB_AVX2_GEMM
            // The product of avx2_dlib.h, on a processor that runs it, over the matrices mat() makes.
            if (lhs.size() != 0 && rhs.size() != 0 && dest.size() != 0)
            {
                // The rows and the columns of mat(t), -1 beyond what a long holds.
                const auto count = [](unsigned long long n)
                {
                    return n <= static_cast<unsigned long long>(std::numeric_limits<long>::max()) ?
                        static_cast<long>(n) : -1L;
                };
                const auto rows = [&](const tensor& t)
                {
                    return count(static_cast<unsigned long long>(t.num_samples()));
                };
                const auto columns = [&](const tensor& t) { return count(t.size() / t.num_samples()); };
                const long lr = rows(lhs), lc = columns(lhs);
                const long rr = rows(rhs), rc = columns(rhs);
                const long dr = rows(dest), dc = columns(dest);
                if (holds(lhs, 1, lr, lc, 0) && holds(rhs, 1, rr, rc, 0) && holds(dest, 1, dr, dc, 0))
                    DLIB_AVX2_TRY(gemm(beta, dest.host(), dr, dc, 0, alpha, lhs.host(), lr, lc, 0, trans_lhs,
                        rhs.host(), rr, rc, 0, trans_rhs, 1));
            }
#endif
            if (beta != 0)
            {
                if (trans_lhs && trans_rhs)
                    dest = alpha * trans(mat(lhs)) * trans(mat(rhs)) + beta * mat(dest);
                else if (!trans_lhs && trans_rhs)
                    dest = alpha * mat(lhs) * trans(mat(rhs)) + beta * mat(dest);
                else if (trans_lhs && !trans_rhs)
                    dest = alpha * trans(mat(lhs)) * mat(rhs) + beta * mat(dest);
                else
                    dest = alpha * mat(lhs) * mat(rhs) + beta * mat(dest);
            }
            else
            {
                if (trans_lhs && trans_rhs)
                    dest = alpha * trans(mat(lhs)) * trans(mat(rhs));
                else if (!trans_lhs && trans_rhs)
                    dest = alpha * mat(lhs) * trans(mat(rhs));
                else if (trans_lhs && !trans_rhs)
                    dest = alpha * trans(mat(lhs)) * mat(rhs);
                else
                    dest = alpha * mat(lhs) * mat(rhs);
            }
        }
        else if (mode == operation_mode::PLANE_WISE)
        {
            /* Disambiguate the two matrix layouts against the batch geometry of the
               operands: when one of them is unambiguously plane-batched and carries
               the same (num_samples, k), the tensor belongs to that batch and its
               1x1 planes are planes, not the cells of a matrix. */
            auto plane_batched = [](const tensor& t) {
                return t.num_samples() * t.k() > 1 && t.nr() * t.nc() > 1;
            };
            auto shares_batch = [&](const tensor& t) {
                auto same = [&](const tensor& o) {
                    return plane_batched(o)
                        && o.num_samples() == t.num_samples() && o.k() == t.k();
                    };
                return same(lhs) || same(rhs) || same(dest);
            };
            auto is_matrix = [&](const tensor& t) {
                if (t.num_samples() * t.k() == 1) return t.nr() * t.nc() > 1;
                return t.nr() * t.nc() == 1 && !shares_batch(t);
            };

            long num_samples = std::min({ lhs.num_samples(), rhs.num_samples(), dest.num_samples() });
            long num_channels = std::min({ lhs.k(), rhs.k(), dest.k() });
            const bool lhs_is_matrix = is_matrix(lhs), rhs_is_matrix = is_matrix(rhs), dest_is_matrix = is_matrix(dest);

            if (lhs_is_matrix && rhs_is_matrix && dest_is_matrix) {
                num_samples = num_channels = 1;
            }

            long lhs_rows = (lhs_is_matrix && lhs.num_samples() > 1) ? lhs.num_samples() : lhs.nr();
            long lhs_cols = (lhs_is_matrix && lhs.k() > 1) ? lhs.k() : lhs.nc();
            long rhs_rows = (rhs_is_matrix && rhs.num_samples() > 1) ? rhs.num_samples() : rhs.nr();
            long rhs_cols = (rhs_is_matrix && rhs.k() > 1) ? rhs.k() : rhs.nc();
            long dest_rows = (dest_is_matrix && dest.num_samples() > 1) ? dest.num_samples() : dest.nr();
            long dest_cols = (dest_is_matrix && dest.k() > 1) ? dest.k() : dest.nc();

            const size_t lhs_plane_size = static_cast<size_t>(lhs_rows) * static_cast<size_t>(lhs_cols);
            const size_t rhs_plane_size = static_cast<size_t>(rhs_rows) * static_cast<size_t>(rhs_cols);
            const size_t dest_plane_size = static_cast<size_t>(dest_rows) * static_cast<size_t>(dest_cols);
            /*
                No plane, or planes of no value in dest, write nothing. Otherwise the inner sizes of the
                products of the planes agree, and dest holds their results; a product of planes over no
                inner value, which no layer computes, is refused as well.
            */
            if (num_samples <= 0 || num_channels <= 0 || dest_plane_size == 0)
                return;
            if (lhs_plane_size == 0 || rhs_plane_size == 0 ||
                !((trans_lhs ? lhs_rows : lhs_cols) == (trans_rhs ? rhs_cols : rhs_rows) &&
                dest_rows == (trans_lhs ? lhs_cols : lhs_rows) && dest_cols == (trans_rhs ? rhs_rows : rhs_cols)))
                throw dlib::error("tt::gemm(): the sizes of a product of planes do not agree");

#ifdef DLIB_AVX2_GEMM
            // The product of avx2_dlib.h, on a processor that runs it, over the same planes.
            if (lhs.size() != 0 && rhs.size() != 0 && dest.size() != 0)
            {
                // The planes, which dest.size() bounds, -1 beyond what a long holds.
                const unsigned long long all = static_cast<unsigned long long>(num_samples) *
                    static_cast<unsigned long long>(num_channels);
                const long planes = all <= static_cast<unsigned long long>(std::numeric_limits<long>::max()) ?
                    static_cast<long>(all) : -1L;
                const size_t lhs_step = lhs_is_matrix ? 0 : lhs_plane_size;
                const size_t rhs_step = rhs_is_matrix ? 0 : rhs_plane_size;
                const size_t dest_step = dest_is_matrix ? 0 : dest_plane_size;
                if (holds(lhs, planes, lhs_rows, lhs_cols, lhs_step) && holds(rhs, planes, rhs_rows, rhs_cols, rhs_step)
                    && holds(dest, planes, dest_rows, dest_cols, dest_step))
                    DLIB_AVX2_TRY(gemm(beta, dest.host(), dest_rows, dest_cols, dest_step, alpha, lhs.host(), lhs_rows,
                        lhs_cols, lhs_step, trans_lhs, rhs.host(), rhs_rows, rhs_cols, rhs_step, trans_rhs, planes));
            }
#endif

            for (long b = 0; b < num_samples; ++b)
            {
                for (long c = 0; c < num_channels; ++c)
                {
                    auto lhs_slice = lhs_is_matrix ? alias_tensor(lhs_rows, lhs_cols)(lhs, 0) :
                        alias_tensor(lhs_rows, lhs_cols)(lhs, (b * num_channels + c) * lhs_plane_size);
                    auto rhs_slice = rhs_is_matrix ? alias_tensor(rhs_rows, rhs_cols)(rhs, 0) :
                        alias_tensor(rhs_rows, rhs_cols)(rhs, (b * num_channels + c) * rhs_plane_size);
                    auto dest_slice = dest_is_matrix ? alias_tensor(dest_rows, dest_cols)(dest, 0) :
                        alias_tensor(dest_rows, dest_cols)(dest, (b * num_channels + c) * dest_plane_size);

                    if (beta != 0)
                    {
                        if (trans_lhs && trans_rhs)
                            dest_slice = alpha * trans(mat(lhs_slice)) * trans(mat(rhs_slice)) + beta * mat(dest_slice);
                        else if (!trans_lhs && trans_rhs)
                            dest_slice = alpha * mat(lhs_slice) * trans(mat(rhs_slice)) + beta * mat(dest_slice);
                        else if (trans_lhs && !trans_rhs)
                            dest_slice = alpha * trans(mat(lhs_slice)) * mat(rhs_slice) + beta * mat(dest_slice);
                        else
                            dest_slice = alpha * mat(lhs_slice) * mat(rhs_slice) + beta * mat(dest_slice);
                    }
                    else
                    {
                        if (trans_lhs && trans_rhs)
                            dest_slice = alpha * trans(mat(lhs_slice)) * trans(mat(rhs_slice));
                        else if (!trans_lhs && trans_rhs)
                            dest_slice = alpha * mat(lhs_slice) * trans(mat(rhs_slice));
                        else if (trans_lhs && !trans_rhs)
                            dest_slice = alpha * trans(mat(lhs_slice)) * mat(rhs_slice);
                        else
                            dest_slice = alpha * mat(lhs_slice) * mat(rhs_slice);
                    }
                }
            }
        }
#endif
    }

// ----------------------------------------------------------------------------------------
// ----------------------------------------------------------------------------------------

    tensor_rand::
    tensor_rand(
        unsigned long long seed
    ) 
#ifdef DLIB_USE_CUDA
    :rnd(seed){}
#else
    {rnd.set_seed(cast_to_string(seed)); }
#endif

    void tensor_rand::
    fill_gaussian (
        tensor& data,
        float mean,
        float stddev
    )
    {
        DLIB_CASSERT(data.size()%2 == 0);
#ifdef DLIB_USE_CUDA
        rnd.fill_gaussian(data, mean, stddev);
#else
        for (auto& x : data) 
            x = rnd.get_random_gaussian()*stddev + mean;
#endif
    }

    void tensor_rand::
    fill_uniform (
        tensor& data
    )
    {
#ifdef DLIB_USE_CUDA
        rnd.fill_uniform(data);
#else
        for (auto& x : data) 
            x = rnd.get_random_float();
#endif
    }

// ----------------------------------------------------------------------------------------
// ----------------------------------------------------------------------------------------

    void multiply (
        bool add_to,
        tensor& dest,
        const tensor& src1,
        const tensor& src2
    )
    {
        DLIB_CASSERT(dest.k() == src1.k() && src1.k() == src2.k() &&
            dest.nr() == src1.nr() && src1.nr() == src2.nr() &&
            dest.nc() == src1.nc() && src1.nc() == src2.nc() );
        const long MD = std::max(std::max(dest.num_samples(),src1.num_samples()),src2.num_samples());
        DLIB_CASSERT((dest.num_samples()==1 || dest.num_samples()==MD) &&
                    (src1.num_samples()==1 || src1.num_samples()==MD) &&
                    (src2.num_samples()==1 || src2.num_samples()==MD) );
#ifdef DLIB_USE_CUDA
        cuda::multiply(add_to, dest, src1, src2);
#else
        DLIB_NPU_TRY(multiply(add_to, dest, src1, src2));
        cpu::multiply(add_to, dest, src1, src2);
#endif

    }

    void scale_channels (
        bool add_to,
        tensor& dest,
        const tensor& src,
        const tensor& scales
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::scale_channels(add_to, dest, src, scales);
#else
        DLIB_NPU_TRY(scale_channels(add_to, dest, src, scales));
        cpu::scale_channels(add_to, dest, src, scales);
#endif
    }

    void multiply_conv (
        bool add_to,
        tensor& dest,
        const tensor& src1,
        const tensor& src2
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::multiply_conv(add_to, dest, src1, src2);
#else
        DLIB_NPU_TRY(multiply_conv(add_to, dest, src1, src2));
        cpu::multiply_conv(add_to, dest, src1, src2);
#endif
    }

    void multiply_zero_padded (
        bool add_to,
        tensor& dest,
        const tensor& src1,
        const tensor& src2
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::multiply_zero_padded(add_to, dest, src1, src2);
#else
        DLIB_NPU_TRY(multiply_zero_padded(add_to, dest, src1, src2));
        cpu::multiply_zero_padded(add_to, dest, src1, src2);
#endif
    }

// ----------------------------------------------------------------------------------------

    void affine_transform(
        tensor& dest,
        const tensor& src,
        const float A,
        const float B
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::affine_transform(dest,src,A,B);
#else
        DLIB_NPU_TRY(affine_transform(dest,src,A,B));
        cpu::affine_transform(dest,src,A,B);
#endif
    }

    void affine_transform(
        tensor& dest,
        const tensor& src,
        const float A
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::affine_transform(dest,src,A);
#else
        DLIB_NPU_TRY(affine_transform(dest,src,A,0));
        cpu::affine_transform(dest,src,A,0);
#endif
    }

    void affine_transform(
        tensor& dest,
        const tensor& src1,
        const tensor& src2,
        const float A,
        const float B,
        const float C
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::affine_transform(dest,src1,src2,A,B,C);
#else
        DLIB_NPU_TRY(affine_transform(dest,src1,src2,A,B,C));
        cpu::affine_transform(dest,src1,src2,A,B,C);
#endif
    }

    void affine_transform(
        tensor& dest,
        const tensor& src1,
        const tensor& src2,
        const float A,
        const float B
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::affine_transform(dest,src1,src2,A,B);
#else
        DLIB_NPU_TRY(affine_transform(dest,src1,src2,A,B,0));
        cpu::affine_transform(dest,src1,src2,A,B,0);
#endif
    }

    void affine_transform(
        tensor& dest,
        const tensor& src1,
        const tensor& src2,
        const tensor& src3,
        const float A,
        const float B,
        const float C,
        const float D
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::affine_transform(dest,src1,src2,src3,A,B,C,D);
#else
        DLIB_NPU_TRY(affine_transform(dest,src1,src2,src3,A,B,C,D));
        cpu::affine_transform(dest,src1,src2,src3,A,B,C,D);
#endif
    }

    void affine_transform_range(
        size_t begin,
        size_t end,
        tensor& dest,
        const tensor& src1,
        const tensor& src2,
        const tensor& src3,
        const float A,
        const float B,
        const float C
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::affine_transform_range(begin, end, dest,src1,src2,src3,A,B,C);
#else
        DLIB_NPU_TRY(affine_transform_range(begin, end, dest,src1,src2,src3,A,B,C));
        cpu::affine_transform_range(begin, end, dest,src1,src2,src3,A,B,C);
#endif
    }

    void affine_transform(
        const rectangle& rect,
        tensor& dest, 
        const tensor& src1, 
        const tensor& src2, 
        const tensor& src3, 
        float A, 
        float B,
        float C
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::affine_transform(rect, dest,src1,src2,src3,A,B,C);
#else
        DLIB_NPU_TRY(affine_transform(rect, dest,src1,src2,src3,A,B,C));
        cpu::affine_transform(rect, dest,src1,src2,src3,A,B,C);
#endif
    }

    void affine_transform(
        tensor& dest,
        const tensor& src1,
        const tensor& src2,
        const tensor& src3,
        const float A,
        const float B,
        const float C
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::affine_transform_range(0,dest.size(),dest,src1,src2,src3,A,B,C);
#else
        DLIB_NPU_TRY(affine_transform_range(0,dest.size(),dest,src1,src2,src3,A,B,C));
        cpu::affine_transform_range(0,dest.size(),dest,src1,src2,src3,A,B,C);
#endif
    }

// ----------------------------------------------------------------------------------------

    void affine_transform(
        tensor& dest,
        const tensor& src,
        const tensor& A,
        const tensor& B
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::affine_transform(dest,src,A,B);
#else
        DLIB_NPU_TRY(affine_transform(dest,src,A,B));
        cpu::affine_transform(dest,src,A,B);
#endif
    }

// ----------------------------------------------------------------------------------------

    void affine_transform_conv(
        tensor& dest,
        const tensor& src,
        const tensor& A,
        const tensor& B
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::affine_transform_conv(dest,src,A,B);
#else
        DLIB_NPU_TRY(affine_transform_conv(dest,src,A,B));
        cpu::affine_transform_conv(dest,src,A,B);
#endif
    }

// ----------------------------------------------------------------------------------------

    void compute_adam_update (
        size_t begin,
        size_t end,
        tensor& s,
        tensor& m,
        tensor& v,
        const float t,
        const float learning_rate,
        const float weight_decay,
        const float momentum1,
        const float momentum2,
        const tensor& params,
        const tensor& params_grad
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::compute_adam_update(begin, end, s, m, v, t, learning_rate, weight_decay, momentum1,
            momentum2, params, params_grad);
#else
        DLIB_NPU_TRY(compute_adam_update(begin, end, s, m, v, t, learning_rate, weight_decay, momentum1,
            momentum2, params, params_grad));
        cpu::compute_adam_update(begin, end, s, m, v, t, learning_rate, weight_decay, momentum1,
            momentum2, params, params_grad);
#endif
    }

// ----------------------------------------------------------------------------------------

    void compute_adam_atan2_update (
        size_t begin,
        size_t end,
        tensor& s,
        tensor& m,
        tensor& v,
        const float t,
        const float learning_rate,
        const float weight_decay,
        const float momentum1,
        const float momentum2,
        const tensor& params,
        const tensor& params_grad
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::compute_adam_atan2_update(begin, end, s, m, v, t, learning_rate, weight_decay,
            momentum1, momentum2, params, params_grad);
#else
        DLIB_NPU_TRY(compute_adam_atan2_update(begin, end, s, m, v, t, learning_rate, weight_decay,
            momentum1, momentum2, params, params_grad));
        cpu::compute_adam_atan2_update(begin, end, s, m, v, t, learning_rate, weight_decay,
            momentum1, momentum2, params, params_grad);
#endif
    }

// ----------------------------------------------------------------------------------------

    void batch_normalize_inference (
        const double eps,
        resizable_tensor& dest,
        const tensor& src,
        const tensor& gamma, 
        const tensor& beta,
        const tensor& running_means,
        const tensor& running_variances
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::batch_normalize_inference(eps,dest,src,gamma,beta,running_means,running_variances);
#else
        DLIB_NPU_TRY(batch_normalize_inference(eps,dest,src,gamma,beta,running_means,running_variances));
        cpu::batch_normalize_inference(eps,dest,src,gamma,beta,running_means,running_variances);
#endif
    }

    void batch_normalize (
        const double eps,
        resizable_tensor& dest,
        resizable_tensor& means,
        resizable_tensor& vars,
        const double averaging_factor,
        resizable_tensor& running_means,
        resizable_tensor& running_variances,
        const tensor& src,
        const tensor& gamma, 
        const tensor& beta 
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::batch_normalize(eps,dest,means,vars,averaging_factor,running_means,running_variances,src,gamma,beta);
#else
        DLIB_NPU_TRY(batch_normalize(eps,dest,means,vars,averaging_factor,running_means,running_variances,
            src,gamma,beta));
        cpu::batch_normalize(eps,dest,means,vars,averaging_factor,running_means,running_variances,src,gamma,beta);
#endif
    }

    void batch_normalize_gradient (
        const double eps,
            const tensor& gradient_input,
            const tensor& means,
            const tensor& invstds,
            const tensor& src,
            const tensor& gamma,
            tensor& src_grad,
            tensor& gamma_grad, 
            tensor& beta_grad 
    )
    {
             
#ifdef DLIB_USE_CUDA
        cuda::batch_normalize_gradient(eps,gradient_input, means, invstds, src, gamma, src_grad, gamma_grad, beta_grad);
#else
        DLIB_NPU_TRY(batch_normalize_gradient(eps,gradient_input, means, invstds, src, gamma, src_grad, gamma_grad,
            beta_grad));
        cpu::batch_normalize_gradient(eps,gradient_input, means, invstds, src, gamma, src_grad, gamma_grad, beta_grad);
#endif
    }

// ----------------------------------------------------------------------------------------

    void batch_normalize_conv_inference (
        const double eps,
        resizable_tensor& dest,
        const tensor& src,
        const tensor& gamma, 
        const tensor& beta,
        const tensor& running_means,
        const tensor& running_variances
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::batch_normalize_conv_inference(eps,dest,src,gamma,beta,running_means,running_variances);
#else
        DLIB_NPU_TRY(batch_normalize_conv_inference(eps,dest,src,gamma,beta,running_means,running_variances));
        cpu::batch_normalize_conv_inference(eps,dest,src,gamma,beta,running_means,running_variances);
#endif
    }

    void batch_normalize_conv (
        const double eps,
        resizable_tensor& dest,
        resizable_tensor& means,
        resizable_tensor& vars,
        const double averaging_factor,
        resizable_tensor& running_means,
        resizable_tensor& running_variances,
        const tensor& src,
        const tensor& gamma, 
        const tensor& beta 
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::batch_normalize_conv(eps,dest,means,vars,averaging_factor,running_means,running_variances,src,gamma,beta);
#else
        DLIB_NPU_TRY(batch_normalize_conv(eps,dest,means,vars,averaging_factor,running_means,running_variances,
            src,gamma,beta));
        cpu::batch_normalize_conv(eps,dest,means,vars,averaging_factor,running_means,running_variances,src,gamma,beta);
#endif
    }

    void batch_normalize_conv_gradient (
        const double eps,
        const tensor& gradient_input,
        const tensor& means,
        const tensor& invstds,
        const tensor& src,
        const tensor& gamma,
        tensor& src_grad,
        tensor& gamma_grad, 
        tensor& beta_grad 
    )
    {
             
#ifdef DLIB_USE_CUDA
        cuda::batch_normalize_conv_gradient(eps,gradient_input, means, invstds, src, gamma, src_grad, gamma_grad, beta_grad);
#else
        DLIB_NPU_TRY(batch_normalize_conv_gradient(eps,gradient_input, means, invstds, src, gamma, src_grad,
            gamma_grad, beta_grad));
        cpu::batch_normalize_conv_gradient(eps,gradient_input, means, invstds, src, gamma, src_grad, gamma_grad, beta_grad);
#endif
    }

// ----------------------------------------------------------------------------------------

    void layer_normalize (
        const double eps,
        resizable_tensor& dest,
        resizable_tensor& means,
        resizable_tensor& vars,
        const tensor& src,
        const tensor& gamma,
        const tensor& beta
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::layer_normalize(eps, dest, means, vars, src, gamma, beta);
#else
        DLIB_NPU_TRY(layer_normalize(eps, dest, means, vars, src, gamma, beta));
        cpu::layer_normalize(eps, dest, means, vars, src, gamma, beta);
#endif
    }

    void layer_normalize_gradient (
        const double eps,
            const tensor& gradient_input,
            const tensor& means,
            const tensor& invstds,
            const tensor& src,
            const tensor& gamma,
            tensor& src_grad,
            tensor& gamma_grad,
            tensor& beta_grad,
            resizable_tensor& dmeans,
            resizable_tensor& dvars
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::layer_normalize_gradient(eps, gradient_input, means, invstds, src, gamma, src_grad, gamma_grad, beta_grad, dmeans, dvars);
#else
        DLIB_NPU_TRY(layer_normalize_gradient(eps, gradient_input, means, invstds, src, gamma, src_grad, gamma_grad,
            beta_grad, dmeans, dvars));
        cpu::layer_normalize_gradient(eps, gradient_input, means, invstds, src, gamma, src_grad, gamma_grad, beta_grad, dmeans, dvars);
#endif
    }

// ----------------------------------------------------------------------------------------

    void rms_normalize(
        const double eps,
        resizable_tensor& dest,
        resizable_tensor& scale,
        const tensor& src,
        const tensor& gamma,
        bool axis_is_nc
    )
    {            
#ifdef DLIB_USE_CUDA
        cuda::rms_normalize(eps, dest, scale, src, gamma, axis_is_nc);
#else
        DLIB_NPU_TRY(rms_normalize(eps, dest, scale, src, gamma, axis_is_nc));
        cpu::rms_normalize(eps, dest, scale, src, gamma, axis_is_nc);
#endif
    }

    void rms_normalize_gradient(
        const tensor& gradient_input,
        const tensor& scale,
        const tensor& src,
        const tensor& gamma,
        tensor& src_grad,
        tensor& gamma_grad,
        resizable_tensor& dscale,
        bool axis_is_nc
    )
    {            
#ifdef DLIB_USE_CUDA
        cuda::rms_normalize_gradient(gradient_input, scale, src, gamma, src_grad, gamma_grad, dscale, axis_is_nc);
#else
        DLIB_NPU_TRY(rms_normalize_gradient(gradient_input, scale, src, gamma, src_grad, gamma_grad, dscale,
            axis_is_nc));
        cpu::rms_normalize_gradient(gradient_input, scale, src, gamma, src_grad, gamma_grad, dscale, axis_is_nc);
#endif
    }

// ----------------------------------------------------------------------------------------

    void threshold (
        tensor& data,
        float thresh
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::threshold(data,thresh);
#else
        DLIB_NPU_TRY(threshold(data,thresh));
        cpu::threshold(data,thresh);
#endif
    }

    void dot (
        const tensor& a,
        const tensor& b,
        tensor& result,
        size_t idx
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::dot(a,b,result,idx);
#else
        DLIB_NPU_TRY(dot(a,b,result,idx));
        cpu::dot(a,b,result,idx);
#endif
    }

// ----------------------------------------------------------------------------------------

    void add(
        float beta,
        tensor& dest,
        float alpha,
        const tensor& src
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::add(beta,dest,alpha,src);
#else
        DLIB_NPU_TRY(add(beta,dest,alpha,src));
        cpu::add(beta,dest,alpha,src);
#endif
    }

// ----------------------------------------------------------------------------------------

    void add (
        tensor& dest,
        const tensor& src1,
        const tensor& src2
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::add(dest, src1, src2);
#else
        DLIB_NPU_TRY(add(dest, src1, src2));
        cpu::add(dest, src1, src2);
#endif
    }

// ----------------------------------------------------------------------------------------

    void assign_conv_bias_gradient (
        tensor& grad,
        const tensor& gradient_input
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::assign_conv_bias_gradient(grad,gradient_input);
#else
        DLIB_NPU_TRY(assign_conv_bias_gradient(grad,gradient_input));
        cpu::assign_conv_bias_gradient(grad,gradient_input);
#endif
    }

// ----------------------------------------------------------------------------------------

    void assign_bias_gradient (
        tensor& grad,
        const tensor& gradient_input
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::assign_bias_gradient(grad,gradient_input);
#else
        DLIB_NPU_TRY(assign_bias_gradient(grad,gradient_input));
        cpu::assign_bias_gradient(grad,gradient_input);
#endif
    }

// ----------------------------------------------------------------------------------------

    void softmax(
        tensor& dest,
        const tensor& src,
        operation_mode mode
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::softmax(dest, src, mode);
#else
        DLIB_NPU_TRY(softmax(dest, src, mode));
        DLIB_AVX2_TRY(softmax(dest, src, mode));
        cpu::softmax(dest, src, mode);
#endif
    }

    void softmax_gradient(
        tensor& grad,
        const tensor& dest,
        const tensor& gradient_input,
        operation_mode mode
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::softmax_gradient(grad, dest, gradient_input, mode);
#else
        DLIB_NPU_TRY(softmax_gradient(grad, dest, gradient_input, mode));
        cpu::softmax_gradient(grad, dest, gradient_input, mode);
#endif
    }

// ----------------------------------------------------------------------------------------

    void softmax_all (
        tensor& dest,
        const tensor& src
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::softmax_all(dest,src);
#else
        DLIB_NPU_TRY(softmax_all(dest,src));
        DLIB_AVX2_TRY(softmax_all(dest,src));
        cpu::softmax_all(dest,src);
#endif
    }

    void softmax_all_gradient (
        tensor& grad,
        const tensor& dest,
        const tensor& gradient_input
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::softmax_all_gradient(grad, dest, gradient_input);
#else
        DLIB_NPU_TRY(softmax_all_gradient(grad, dest, gradient_input));
        cpu::softmax_all_gradient(grad, dest, gradient_input);
#endif
    }

// ----------------------------------------------------------------------------------------

    void log_softmax_rows (
        std::vector<float>& lse,
        std::vector<float>& target_log_probs,
        const tensor& logits,
        const std::vector<long>& rows,
        const std::vector<unsigned long>& targets
    )
    {
        DLIB_CASSERT(logits.size() > 0 && rows.size() == targets.size(),
            "rows " << rows.size() << ", targets " << targets.size());
#ifdef DLIB_USE_CUDA
        cuda::log_softmax_rows(lse, target_log_probs, logits, rows, targets);
#else
        DLIB_NPU_TRY(log_softmax_rows(lse, target_log_probs, logits, rows, targets));
        DLIB_AVX2_TRY(log_softmax_rows(lse, target_log_probs, logits, rows, targets));
        cpu::log_softmax_rows(lse, target_log_probs, logits, rows, targets);
#endif
    }

    void add_softmax_rows_gradient (
        tensor& grad,
        const tensor& logits,
        const std::vector<long>& rows,
        const std::vector<unsigned long>& targets,
        const std::vector<float>& lse,
        const std::vector<float>& coefficients
    )
    {
        DLIB_CASSERT(logits.size() > 0 && have_same_dimensions(grad, logits) && !is_same_object(grad, logits));
        DLIB_CASSERT(rows.size() == targets.size() && rows.size() == lse.size() && rows.size() == coefficients.size(),
            "rows " << rows.size() << ", targets " << targets.size() << ", lse " << lse.size() << ", coefficients "
            << coefficients.size());
        // Each row once: two threads of a backend would write the same row otherwise.
        {
            const size_t count = logits.size() / static_cast<size_t>(logits.nc());
            std::vector<bool> listed(count, false);
            for (long r : rows)
            {
                DLIB_CASSERT(0 <= r && static_cast<size_t>(r) < count && !listed[static_cast<size_t>(r)],
                    "row " << r << " of " << count << " listed twice or beyond the logits");
                listed[static_cast<size_t>(r)] = true;
            }
        }
#ifdef DLIB_USE_CUDA
        cuda::add_softmax_rows_gradient(grad, logits, rows, targets, lse, coefficients);
#else
        DLIB_NPU_TRY(add_softmax_rows_gradient(grad, logits, rows, targets, lse, coefficients));
        DLIB_AVX2_TRY(add_softmax_rows_gradient(grad, logits, rows, targets, lse, coefficients));
        cpu::add_softmax_rows_gradient(grad, logits, rows, targets, lse, coefficients);
#endif
    }

// ----------------------------------------------------------------------------------------

    void sigmoid (
        tensor& dest,
        const tensor& src
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::sigmoid(dest,src);
#else
        DLIB_NPU_TRY(sigmoid(dest,src));
        DLIB_AVX2_TRY(sigmoid(dest,src));
        cpu::sigmoid(dest,src);
#endif
    }

    void sigmoid_gradient (
        tensor& grad,
        const tensor& dest,
        const tensor& gradient_input
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::sigmoid_gradient(grad, dest, gradient_input);
#else
        DLIB_NPU_TRY(sigmoid_gradient(grad, dest, gradient_input));
        cpu::sigmoid_gradient(grad, dest, gradient_input);
#endif
    }

// ----------------------------------------------------------------------------------------

    void mish (
        tensor& dest,
        const tensor& src
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::mish(dest,src);
#else
        DLIB_NPU_TRY(mish(dest,src));
        DLIB_AVX2_TRY(mish(dest,src));
        cpu::mish(dest,src);
#endif
    }

    void mish_gradient (
        tensor& grad,
        const tensor& src,
        const tensor& gradient_input
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::mish_gradient(grad, src, gradient_input);
#else
        DLIB_NPU_TRY(mish_gradient(grad, src, gradient_input));
        cpu::mish_gradient(grad, src, gradient_input);
#endif
    }

// ----------------------------------------------------------------------------------------

    void relu (
        tensor& dest,
        const tensor& src
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::relu(dest,src);
#else
        DLIB_NPU_TRY(relu(dest,src));
        cpu::relu(dest,src);
#endif
    }

    void relu_gradient (
        tensor& grad,
        const tensor& dest,
        const tensor& gradient_input
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::relu_gradient(grad, dest, gradient_input);
#else
        DLIB_NPU_TRY(relu_gradient(grad, dest, gradient_input));
        cpu::relu_gradient(grad, dest, gradient_input);
#endif
    }

// ----------------------------------------------------------------------------------------

    void prelu (
        tensor& dest,
        const tensor& src,
        const tensor& param
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::prelu(dest, src, param);
#else
        DLIB_NPU_TRY(prelu(dest, src, param));
        cpu::prelu(dest, src, param);
#endif
    }

    void prelu_gradient (
        tensor& grad,
        const tensor& src,
        const tensor& gradient_input,
        const tensor& param,
        tensor& params_grad 
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::prelu_gradient(grad, src, gradient_input, param, params_grad);
#else
        DLIB_NPU_TRY(prelu_gradient(grad, src, gradient_input, param, params_grad));
        cpu::prelu_gradient(grad, src, gradient_input, param, params_grad);
#endif
    }

// ----------------------------------------------------------------------------------------

    void leaky_relu (
        tensor& dest,
        const tensor& src,
        const float alpha
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::leaky_relu(dest, src, alpha);
#else
        DLIB_NPU_TRY(leaky_relu(dest, src, alpha));
        cpu::leaky_relu(dest, src, alpha);
#endif
    }

    void leaky_relu_gradient (
        tensor& grad,
        const tensor& dest,
        const tensor& gradient_input,
        const float alpha
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::leaky_relu_gradient(grad, dest, gradient_input, alpha);
#else
        DLIB_NPU_TRY(leaky_relu_gradient(grad, dest, gradient_input, alpha));
        cpu::leaky_relu_gradient(grad, dest, gradient_input, alpha);
#endif
    }

// ----------------------------------------------------------------------------------------

    void tanh (
        tensor& dest,
        const tensor& src
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::tanh(dest,src);
#else
        DLIB_NPU_TRY(tanh(dest,src));
        DLIB_AVX2_TRY(tanh(dest,src));
        cpu::tanh(dest,src);
#endif
    }

    void tanh_gradient (
        tensor& grad,
        const tensor& dest,
        const tensor& gradient_input
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::tanh_gradient(grad, dest, gradient_input);
#else
        DLIB_NPU_TRY(tanh_gradient(grad, dest, gradient_input));
        cpu::tanh_gradient(grad, dest, gradient_input);
#endif
    }

// ----------------------------------------------------------------------------------------

    void clipped_relu (
        tensor& dest,
        const tensor& src,
        const float ceiling
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::clipped_relu(dest, src, ceiling);
#else
        DLIB_NPU_TRY(clipped_relu(dest, src, ceiling));
        cpu::clipped_relu(dest, src, ceiling);
#endif
    }

    void clipped_relu_gradient (
        tensor& grad,
        const tensor& dest,
        const tensor& gradient_input,
        const float ceiling
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::clipped_relu_gradient(grad, dest, gradient_input, ceiling);
#else
        DLIB_NPU_TRY(clipped_relu_gradient(grad, dest, gradient_input, ceiling));
        cpu::clipped_relu_gradient(grad, dest, gradient_input, ceiling);
#endif
    }

// ----------------------------------------------------------------------------------------

    void elu (
        tensor& dest,
        const tensor& src,
        const float alpha
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::elu(dest, src, alpha);
#else
        DLIB_NPU_TRY(elu(dest, src, alpha));
        DLIB_AVX2_TRY(elu(dest, src, alpha));
        cpu::elu(dest, src, alpha);
#endif
    }

    void elu_gradient (
        tensor& grad,
        const tensor& dest,
        const tensor& gradient_input,
        const float alpha
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::elu_gradient(grad, dest, gradient_input, alpha);
#else
        DLIB_NPU_TRY(elu_gradient(grad, dest, gradient_input, alpha));
        cpu::elu_gradient(grad, dest, gradient_input, alpha);
#endif
    }

// ----------------------------------------------------------------------------------------

    void gelu (
        tensor& dest,
        const tensor& src
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::gelu(dest,src);
#else
        DLIB_NPU_TRY(gelu(dest,src));
        DLIB_AVX2_TRY(gelu(dest,src));
        cpu::gelu(dest,src);
#endif
    }

    void gelu_gradient (
        tensor& grad,
        const tensor& src,
        const tensor& gradient_input
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::gelu_gradient(grad, src, gradient_input);
#else
        DLIB_NPU_TRY(gelu_gradient(grad, src, gradient_input));
        cpu::gelu_gradient(grad, src, gradient_input);
#endif
    }

// ----------------------------------------------------------------------------------------

    void smelu (
        tensor& dest,
        const tensor& src,
        const float beta
    )
    {
        DLIB_CASSERT(beta > 0);
#ifdef DLIB_USE_CUDA
        cuda::smelu(dest, src, beta);
#else
        DLIB_NPU_TRY(smelu(dest, src, beta));
        cpu::smelu(dest, src, beta);
#endif
    }

    void smelu_gradient (
        tensor& grad,
        const tensor& dest,
        const tensor& gradient_input,
        const float beta
    )
    {
        DLIB_CASSERT(beta > 0);
#ifdef DLIB_USE_CUDA
        cuda::smelu_gradient(grad, dest, gradient_input, beta);
#else
        DLIB_NPU_TRY(smelu_gradient(grad, dest, gradient_input, beta));
        cpu::smelu_gradient(grad, dest, gradient_input, beta);
#endif
    }

// ----------------------------------------------------------------------------------------

    void silu (
        tensor& dest,
        const tensor& src
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::silu(dest,src);
#else
        DLIB_NPU_TRY(silu(dest,src));
        DLIB_AVX2_TRY(silu(dest,src));
        cpu::silu(dest,src);
#endif
    }

    void silu_gradient (
        tensor& grad,
        const tensor& src,
        const tensor& gradient_input
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::silu_gradient(grad, src, gradient_input);
#else
        DLIB_NPU_TRY(silu_gradient(grad, src, gradient_input));
        cpu::silu_gradient(grad, src, gradient_input);
#endif
    }

// ----------------------------------------------------------------------------------------

    void resize_bilinear (
        tensor& dest,
        long dest_row_stride,
        long dest_channel_stride,
        const tensor& src,
        long src_row_stride,
        long src_channel_stride
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::resize_bilinear(dest,dest_row_stride,dest_channel_stride, src,src_row_stride,src_channel_stride);
#else
        DLIB_NPU_TRY(resize_bilinear(dest,dest_row_stride,dest_channel_stride, src,src_row_stride,src_channel_stride));
        cpu::resize_bilinear(dest,dest_row_stride,dest_channel_stride, src,src_row_stride,src_channel_stride);
#endif
    }

    void resize_bilinear_gradient (
        tensor& grad,
        long grad_row_stride,
        long grad_channel_stride,
        const tensor& gradient_input,
        long gradient_input_row_stride,
        long gradient_input_channel_stride
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::resize_bilinear_gradient(grad,grad_row_stride,grad_channel_stride,  gradient_input,gradient_input_row_stride,gradient_input_channel_stride);
#else
        DLIB_NPU_TRY(resize_bilinear_gradient(grad,grad_row_stride,grad_channel_stride,  gradient_input,
            gradient_input_row_stride,gradient_input_channel_stride));
        cpu::resize_bilinear_gradient(grad,grad_row_stride,grad_channel_stride,  gradient_input,gradient_input_row_stride,gradient_input_channel_stride);
#endif
    }

// ------------------------------------------------------------------------------------

    void reorg (
        bool add_to,
        tensor& dest,
        const int row_stride,
        const int col_stride,
        const tensor& src
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::reorg(add_to, dest, row_stride, col_stride, src);
#else
        DLIB_NPU_TRY(reorg(add_to, dest, row_stride, col_stride, src));
        cpu::reorg(add_to, dest, row_stride, col_stride, src);
#endif
    }

    void reorg_gradient (
        bool add_to,
        tensor& grad,
        const int row_stride,
        const int col_stride,
        const tensor& gradient_input
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::reorg_gradient(add_to, grad, row_stride, col_stride, gradient_input);
#else
        DLIB_NPU_TRY(reorg_gradient(add_to, grad, row_stride, col_stride, gradient_input));
        cpu::reorg_gradient(add_to, grad, row_stride, col_stride, gradient_input);
#endif
    }

// ------------------------------------------------------------------------------------

    void copy_tensor(
            bool add_to,
            tensor& dest,
            size_t dest_k_offset,
            const tensor& src,
            size_t src_k_offset,
            size_t count_k
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::copy_tensor(add_to, dest, dest_k_offset, src, src_k_offset, count_k);
#else
        DLIB_NPU_TRY(copy_tensor(add_to, dest, dest_k_offset, src, src_k_offset, count_k));
        cpu::copy_tensor(add_to, dest, dest_k_offset, src, src_k_offset, count_k);
#endif
    }

// ----------------------------------------------------------------------------------------

    void copy_tensor(
        bool add_to,
        tensor& dest,
        size_t dk, size_t dnr, size_t dnc,
        const tensor& src,
        size_t sk, size_t snr, size_t snc,
        size_t k, size_t nr, size_t nc
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::copy_tensor(add_to, dest, dk, dnr, dnc , src, sk, snr, snc, k, nr, nc);
#else
        DLIB_NPU_TRY(copy_tensor(add_to, dest, dk, dnr, dnc, src, sk, snr, snc, k, nr, nc));
        cpu::copy_tensor(add_to, dest, dk, dnr, dnc, src, sk, snr, snc, k, nr, nc);
#endif
    }

// ----------------------------------------------------------------------------------------

    void inv::
    operator() (
        const tensor& m,
        resizable_tensor& out
    )
    {
#ifdef DLIB_USE_CUDA
        finv(m,out);
#else
        DLIB_NPU_TRY(inv(m, out));
        out = dlib::inv(mat(m));
#endif
    }

// ----------------------------------------------------------------------------------------

    void transpose(
        bool add_to,
        tensor& dest,
        const tensor& src
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::transpose(add_to, dest, src);
#else
        DLIB_NPU_TRY(transpose(add_to, dest, src));
        cpu::transpose(add_to, dest, src);
#endif
    }

// ----------------------------------------------------------------------------------------

    void embeddings(
        resizable_tensor& dest,
        const tensor& src,
        const tensor& embs
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::embeddings(dest, src, embs);
#else
        DLIB_NPU_TRY(embeddings(dest, src, embs));
        cpu::embeddings(dest, src, embs);
#endif
    }

    void embeddings_gradient(
        const tensor& prev,
        const tensor& gradient_input,
        tensor& grads,
        const tensor& freqs,
        float learning_rate,
        bool scale
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::embeddings_gradient(prev, gradient_input, grads, freqs, learning_rate, scale);
#else
        DLIB_NPU_TRY(embeddings_gradient(prev, gradient_input, grads, freqs, learning_rate, scale));
        cpu::embeddings_gradient(prev, gradient_input, grads, freqs, learning_rate, scale);
#endif
    }

// ----------------------------------------------------------------------------------------

    void puzzle_embeddings(
        resizable_tensor& dest,
        const tensor& tokens,
        const tensor& token_table,
        const tensor& puzzle_table,
        float scale
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::puzzle_embeddings(dest, tokens, token_table, puzzle_table, scale);
#else
        DLIB_NPU_TRY(puzzle_embeddings(dest, tokens, token_table, puzzle_table, scale));
        cpu::puzzle_embeddings(dest, tokens, token_table, puzzle_table, scale);
#endif
    }

    void puzzle_embeddings_gradient(
        const tensor& tokens,
        const tensor& gradient_input,
        tensor& token_grad,
        tensor& puzzle_table,
        float scale,
        float puzzle_rate,
        float puzzle_decay
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::puzzle_embeddings_gradient(tokens, gradient_input, token_grad, puzzle_table,
                                         scale, puzzle_rate, puzzle_decay);
#else
        DLIB_NPU_TRY(puzzle_embeddings_gradient(tokens, gradient_input, token_grad, puzzle_table,
                                        scale, puzzle_rate, puzzle_decay));
        cpu::puzzle_embeddings_gradient(tokens, gradient_input, token_grad, puzzle_table,
                                        scale, puzzle_rate, puzzle_decay);
#endif
    }

// ----------------------------------------------------------------------------------------

    void repeat_channels(
        tensor& dest,
        const tensor& src,
        long repeat_factor
    )
    {
        DLIB_CASSERT(repeat_factor >= 1);
        DLIB_CASSERT(dest.num_samples() == src.num_samples());
        DLIB_CASSERT(dest.k() == src.k() * repeat_factor);
        DLIB_CASSERT(dest.nr() == src.nr() && dest.nc() == src.nc());

        if (repeat_factor == 1) {
            tt::copy_tensor(false, dest, 0, src, 0, src.k());
            return;
        }

#ifdef DLIB_USE_CUDA
        cuda::repeat_channels(dest, src, repeat_factor);
#else
        DLIB_NPU_TRY(repeat_channels(dest, src, repeat_factor));
        cpu::repeat_channels(dest, src, repeat_factor);
#endif
    }

    void accumulate_repeated_channels(
        tensor& dest,
        const tensor& src,
        long repeat_factor
    )
    {
        DLIB_CASSERT(repeat_factor >= 1);
        DLIB_CASSERT(dest.num_samples() == src.num_samples());
        DLIB_CASSERT(src.k() == dest.k() * repeat_factor);
        DLIB_CASSERT(dest.nr() == src.nr() && dest.nc() == src.nc());

        if (repeat_factor == 1) {
            tt::copy_tensor(true, dest, 0, src, 0, src.k());
            return;
        }

#ifdef DLIB_USE_CUDA
        cuda::accumulate_repeated_channels(dest, src, repeat_factor);
#else
        DLIB_NPU_TRY(accumulate_repeated_channels(dest, src, repeat_factor));
        cpu::accumulate_repeated_channels(dest, src, repeat_factor);
#endif
    }

// ----------------------------------------------------------------------------------------

    void compute_halt_logits(
        tensor& logits,
        tensor& halt_probs,
        const tensor& state,
        const tensor& halt_params,
        const tensor& active_mask,
        long batch_size,
        long seq_len,
        long num_channels,
        long feature_dim
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::compute_halt_logits(logits, halt_probs, state, halt_params, active_mask,
            batch_size, seq_len, num_channels, feature_dim);
#else
        DLIB_NPU_TRY(compute_halt_logits(logits, halt_probs, state, halt_params, active_mask,
            batch_size, seq_len, num_channels, feature_dim));
        cpu::compute_halt_logits(logits, halt_probs, state, halt_params, active_mask,
            batch_size, seq_len, num_channels, feature_dim);
#endif
    }

    void compute_halt_gradient(
        tensor& grad_params,
        tensor& grad_state,
        const tensor& gradient_input,
        const tensor& state,
        const tensor& halt_probs,
        const tensor& halt_params,
        const tensor& active_mask,
        const tensor& n_steps,
        const tensor& final_state,
        long current_step,
        long batch_size,
        long seq_len,
        long num_channels,
        long feature_dim,
        float ponder_penalty,
        bool gradient_check_mode
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::compute_halt_gradient(grad_params, grad_state, gradient_input, state,
            halt_probs, halt_params, active_mask, n_steps, final_state,
            current_step, batch_size, seq_len, num_channels, feature_dim,
            ponder_penalty, gradient_check_mode);
#else
        DLIB_NPU_TRY(compute_halt_gradient(grad_params, grad_state, gradient_input, state,
            halt_probs, halt_params, active_mask, n_steps, final_state,
            current_step, batch_size, seq_len, num_channels, feature_dim,
            ponder_penalty, gradient_check_mode));
        cpu::compute_halt_gradient(grad_params, grad_state, gradient_input, state,
            halt_probs, halt_params, active_mask, n_steps, final_state,
            current_step, batch_size, seq_len, num_channels, feature_dim,
            ponder_penalty, gradient_check_mode);
#endif
    }

    void accumulate_weighted_state(
        tensor& output,
        const tensor& state,
        const tensor& weights,
        const tensor& active_mask,
        long batch_size,
        long seq_len,
        long num_channels,
        long feature_dim
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::accumulate_weighted_state(output, state, weights, active_mask,
            batch_size, seq_len, num_channels, feature_dim);
#else
        DLIB_NPU_TRY(accumulate_weighted_state(output, state, weights, active_mask,
            batch_size, seq_len, num_channels, feature_dim));
        cpu::accumulate_weighted_state(output, state, weights, active_mask,
            batch_size, seq_len, num_channels, feature_dim);
#endif
    }
    
// ----------------------------------------------------------------------------------------

    void apply_act_depth_scaling(
        tensor& gradients,
        const tensor& n_steps,
        long batch_size,
        long seq_len,
        long num_channels,
        long feature_dim,
        long max_steps
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::apply_act_depth_scaling(gradients, n_steps, batch_size, seq_len,
            num_channels, feature_dim, max_steps);
#else
        DLIB_NPU_TRY(apply_act_depth_scaling(gradients, n_steps, batch_size, seq_len,
            num_channels, feature_dim, max_steps));
        cpu::apply_act_depth_scaling(gradients, n_steps, batch_size, seq_len,
            num_channels, feature_dim, max_steps);
#endif
    }
    
// ----------------------------------------------------------------------------------------

// ----------------------------------------------------------------------------------------

    void broadcast_row (
        tensor& dest,
        const tensor& row
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::broadcast_row(dest, row);
#else
        DLIB_NPU_TRY(broadcast_row(dest, row));
        cpu::broadcast_row(dest, row);
#endif
    }

// ----------------------------------------------------------------------------------------

    void act_mark_active(
        tensor& active_mask,
        tensor& active_count,
        const tensor& cumulative_halting,
        float halt_threshold
    )
    {
        DLIB_CASSERT(active_mask.size() == cumulative_halting.size());
        DLIB_CASSERT(active_count.size() == 1);
#ifdef DLIB_USE_CUDA
        cuda::act_mark_active(active_mask, active_count, cumulative_halting, halt_threshold);
#else
        DLIB_NPU_TRY(act_mark_active(active_mask, active_count, cumulative_halting, halt_threshold));
        cpu::act_mark_active(active_mask, active_count, cumulative_halting, halt_threshold);
#endif
    }

// ----------------------------------------------------------------------------------------

    void act_update_halting(
        tensor& cumulative_halting,
        tensor& remainders,
        tensor& n_steps,
        tensor& step_weights,
        const tensor& halt_probs,
        const tensor& active_mask,
        long step,
        long max_steps,
        float halt_threshold
    )
    {
        DLIB_CASSERT(cumulative_halting.size() == remainders.size());
        DLIB_CASSERT(cumulative_halting.size() == n_steps.size());
        DLIB_CASSERT(cumulative_halting.size() == step_weights.size());
        DLIB_CASSERT(cumulative_halting.size() == halt_probs.size());
        DLIB_CASSERT(cumulative_halting.size() == active_mask.size());
        DLIB_CASSERT(step >= 0 && step < max_steps);
#ifdef DLIB_USE_CUDA
        cuda::act_update_halting(cumulative_halting, remainders, n_steps, step_weights,
            halt_probs, active_mask, step, max_steps, halt_threshold);
#else
        DLIB_NPU_TRY(act_update_halting(cumulative_halting, remainders, n_steps, step_weights,
            halt_probs, active_mask, step, max_steps, halt_threshold));
        cpu::act_update_halting(cumulative_halting, remainders, n_steps, step_weights,
            halt_probs, active_mask, step, max_steps, halt_threshold);
#endif
    }

// ----------------------------------------------------------------------------------------

    void act_gather_final_state(
        tensor& final_state,
        const tensor& step_state,
        const tensor& n_steps,
        long step,
        long batch_size,
        long seq_len,
        long num_channels,
        long feature_dim
    )
    {
        DLIB_CASSERT(have_same_dimensions(final_state, step_state));
        DLIB_CASSERT(n_steps.size() == (size_t)(batch_size * seq_len));
#ifdef DLIB_USE_CUDA
        cuda::act_gather_final_state(final_state, step_state, n_steps, step,
            batch_size, seq_len, num_channels, feature_dim);
#else
        DLIB_NPU_TRY(act_gather_final_state(final_state, step_state, n_steps, step,
            batch_size, seq_len, num_channels, feature_dim));
        cpu::act_gather_final_state(final_state, step_state, n_steps, step,
            batch_size, seq_len, num_channels, feature_dim);
#endif
    }

// ----------------------------------------------------------------------------------------

    void act_accumulate_output_grad(
        tensor& grad_state,
        const tensor& gradient_input,
        const tensor& step_weights,
        const tensor& active_mask,
        const tensor& n_steps,
        long step,
        long batch_size,
        long seq_len,
        long num_channels,
        long feature_dim
    )
    {
        DLIB_CASSERT(have_same_dimensions(grad_state, gradient_input));
        DLIB_CASSERT(step_weights.size() == (size_t)(batch_size * seq_len));
        DLIB_CASSERT(active_mask.size() == step_weights.size());
        DLIB_CASSERT(n_steps.size() == step_weights.size());
#ifdef DLIB_USE_CUDA
        cuda::act_accumulate_output_grad(grad_state, gradient_input, step_weights,
            active_mask, n_steps, step, batch_size, seq_len, num_channels, feature_dim);
#else
        DLIB_NPU_TRY(act_accumulate_output_grad(grad_state, gradient_input, step_weights,
            active_mask, n_steps, step, batch_size, seq_len, num_channels, feature_dim));
        cpu::act_accumulate_output_grad(grad_state, gradient_input, step_weights,
            active_mask, n_steps, step, batch_size, seq_len, num_channels, feature_dim);
#endif
    }

    void apply_rotary_positional_embedding(
        bool is_backward,
        resizable_tensor& data,
        const resizable_tensor& cos_cache,
        const resizable_tensor& sin_cache
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::apply_rotary_positional_embedding(is_backward, data, cos_cache, sin_cache);
#else
        DLIB_NPU_TRY(apply_rotary_positional_embedding(is_backward, data, cos_cache, sin_cache));
        cpu::apply_rotary_positional_embedding(is_backward, data, cos_cache, sin_cache);
#endif
    }

// ----------------------------------------------------------------------------------------

    void split_heads(
        bool add_to,
        tensor& dst,
        const tensor& src)
    {
#ifdef DLIB_USE_CUDA
        cuda::split_heads(add_to, dst, src);
#else
        DLIB_NPU_TRY(split_heads(add_to, dst, src));
        cpu::split_heads(add_to, dst, src);
#endif
    }

    void merge_heads(
        bool add_to,
        tensor& dst,
        const tensor& src)
    {
#ifdef DLIB_USE_CUDA
        cuda::merge_heads(add_to, dst, src);
#else
        DLIB_NPU_TRY(merge_heads(add_to, dst, src));
        cpu::merge_heads(add_to, dst, src);
#endif
    }

// ----------------------------------------------------------------------------------------

    void geodesic_update(
        tensor& x,
        const tensor& g,
        float scale,
        float bias,
        long depth)
    {
#ifdef DLIB_USE_CUDA
        cuda::geodesic_update(x, g, scale, bias, depth);
#else
        cpu::geodesic_update(x, g, scale, bias, depth);
#endif
    }

    void mamba3_step(
        tensor& out,
        tensor& state,
        const tensor& in,
        const tensor& dyn,
        const tensor& norms,
        const tensor& bias,
        const tensor& misc,
        const tensor& mxz,
        const tensor& mo,
        float eps)
    {
        resizable_tensor unused;
        mamba3_step(out, state, unused, 0, in, dyn, norms, bias, misc, mxz, mo, eps);
    }

    void mamba3_step(
        tensor& out,
        tensor& state,
        resizable_tensor& checkpoints,
        long chunk,
        const tensor& in,
        const tensor& dyn,
        const tensor& norms,
        const tensor& bias,
        const tensor& misc,
        const tensor& mxz,
        const tensor& mo,
        float eps)
    {
#ifdef DLIB_USE_CUDA
        cuda::mamba3_step(out, state, checkpoints, chunk, in, dyn, norms, bias, misc, mxz, mo, eps);
#else
        cpu::mamba3_step(out, state, checkpoints, chunk, in, dyn, norms, bias, misc, mxz, mo, eps,
            avx2::is_available() ? &avx2::kernels::mamba3_channels : nullptr);
#endif
    }

    void mamba3_step_gradient(
        tensor& in_grad,
        tensor& dyn_grad,
        tensor& norms_grad,
        tensor& bias_grad,
        tensor& misc_grad,
        tensor& mxz_grad,
        tensor& mo_grad,
        const tensor& gradient_input,
        const tensor& checkpoints,
        long chunk,
        const tensor& in,
        const tensor& dyn,
        const tensor& norms,
        const tensor& bias,
        const tensor& misc,
        const tensor& mxz,
        const tensor& mo,
        float eps)
    {
#ifdef DLIB_USE_CUDA
        cuda::mamba3_step_gradient(in_grad, dyn_grad, norms_grad, bias_grad, misc_grad, mxz_grad, mo_grad,
            gradient_input, checkpoints, chunk, in, dyn, norms, bias, misc, mxz, mo, eps);
#else
        cpu::mamba3_step_gradient(in_grad, dyn_grad, norms_grad, bias_grad, misc_grad, mxz_grad, mo_grad,
            gradient_input, checkpoints, chunk, in, dyn, norms, bias, misc, mxz, mo, eps,
            avx2::is_available() ? &avx2::kernels::mamba3_channels : nullptr);
#endif
    }

// ----------------------------------------------------------------------------------------

    void geodesic_update(
        tensor& x,
        const tensor& g,
        const tensor& params,
        long depth
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::geodesic_update(x, g, params, depth);
#else
        cpu::geodesic_update(x, g, params, depth);
#endif
    }

    void geodesic_update_gradient(
        tensor& x_grad,
        tensor& g_grad,
        tensor& params_grad,
        const tensor& gradient_input,
        const tensor& x,
        const tensor& g,
        const tensor& params,
        long depth
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::geodesic_update_gradient(x_grad, g_grad, params_grad, gradient_input, x, g, params, depth);
#else
        cpu::geodesic_update_gradient(x_grad, g_grad, params_grad, gradient_input, x, g, params, depth);
#endif
    }

    void tensor_products(
        tensor& out,
        const tensor& a,
        const tensor& b,
        long heads,
        long rank,
        float scale
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::tensor_products(out, a, b, heads, rank, scale);
#else
        cpu::tensor_products(out, a, b, heads, rank, scale);
#endif
    }

    void tensor_products_gradient(
        tensor& a_grad,
        tensor& b_grad,
        const tensor& gradient_input,
        const tensor& a,
        const tensor& b,
        long heads,
        long rank,
        float scale
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::tensor_products_gradient(a_grad, b_grad, gradient_input, a, b, heads, rank, scale);
#else
        cpu::tensor_products_gradient(a_grad, b_grad, gradient_input, a, b, heads, rank, scale);
#endif
    }

    void token_shift(
        tensor& out,
        const tensor& raw,
        const tensor& alpha,
        const tensor& starts
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::token_shift(out, raw, alpha, starts);
#else
        cpu::token_shift(out, raw, alpha, starts);
#endif
    }

    void token_shift_gradient(
        tensor& raw_grad,
        tensor& alpha_grad,
        const tensor& gradient_input,
        const tensor& raw,
        const tensor& alpha,
        const tensor& starts
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::token_shift_gradient(raw_grad, alpha_grad, gradient_input, raw, alpha, starts);
#else
        cpu::token_shift_gradient(raw_grad, alpha_grad, gradient_input, raw, alpha, starts);
#endif
    }

    void scale_head_rows(
        tensor& dest,
        const tensor& src,
        const tensor& head_scale,
        const tensor& row_scale
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::scale_head_rows(dest, src, head_scale, row_scale);
#else
        cpu::scale_head_rows(dest, src, head_scale, row_scale);
#endif
    }

    void scale_head_rows_gradient(
        tensor& src_grad,
        tensor& head_scale_grad,
        const tensor& gradient_input,
        const tensor& src,
        const tensor& head_scale,
        const tensor& row_scale
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::scale_head_rows_gradient(src_grad, head_scale_grad, gradient_input, src, head_scale, row_scale);
#else
        cpu::scale_head_rows_gradient(src_grad, head_scale_grad, gradient_input, src, head_scale, row_scale);
#endif
    }

    void differential_heads(
        tensor& dest,
        const tensor& heads,
        const tensor& lambda,
        long group
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::differential_heads(dest, heads, lambda, group);
#else
        cpu::differential_heads(dest, heads, lambda, group);
#endif
    }

    void differential_heads_gradient(
        tensor& heads_grad,
        tensor& lambda_grad,
        const tensor& gradient_input,
        const tensor& heads,
        const tensor& lambda,
        long group
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::differential_heads_gradient(heads_grad, lambda_grad, gradient_input, heads, lambda, group);
#else
        cpu::differential_heads_gradient(heads_grad, lambda_grad, gradient_input, heads, lambda, group);
#endif
    }

// ----------------------------------------------------------------------------------------

    void causal_conv1d(
        resizable_tensor& out,
        const tensor& x,
        const tensor& w,
        long dilation,
        bool apply_silu,
        const tensor& history)
    {
#ifdef DLIB_USE_CUDA
        cuda::causal_conv1d(out, x, w, dilation, apply_silu, history);
#else
        cpu::causal_conv1d(out, x, w, dilation, apply_silu, history);
#endif
    }

    void causal_conv1d_gradient(
        tensor& x_grad,
        tensor& w_grad,
        const tensor& gradient_input,
        const tensor& x,
        const tensor& w,
        long dilation,
        bool apply_silu,
        const tensor& history)
    {
#ifdef DLIB_USE_CUDA
        cuda::causal_conv1d_gradient(x_grad, w_grad, gradient_input, x, w, dilation, apply_silu, history);
#else
        cpu::causal_conv1d_gradient(x_grad, w_grad, gradient_input, x, w, dilation, apply_silu, history);
#endif
    }

    void gated_delta_rule(
        resizable_tensor& out,
        tensor& state,
        resizable_tensor& checkpoints,
        const tensor& qkv,
        const tensor& gates,
        long key_heads,
        long key_dim,
        long value_heads,
        float query_scale,
        bool normalize_qk,
        long chunk)
    {
#ifdef DLIB_USE_CUDA
        cuda::gated_delta_rule(out, state, checkpoints, qkv, gates, key_heads, key_dim, value_heads, query_scale,
            normalize_qk, chunk);
#else
        cpu::gated_delta_rule(out, state, checkpoints, qkv, gates, key_heads, key_dim, value_heads, query_scale,
            normalize_qk, chunk, avx2::is_available() ? &avx2::kernels::delta_rule_token : nullptr);
#endif
    }

    void gated_delta_rule_gradient(
        tensor& qkv_grad,
        tensor& gates_grad,
        const tensor& gradient_input,
        const tensor& qkv,
        const tensor& gates,
        const tensor& checkpoints,
        long key_heads,
        long key_dim,
        long value_heads,
        float query_scale,
        bool normalize_qk,
        long chunk)
    {
#ifdef DLIB_USE_CUDA
        cuda::gated_delta_rule_gradient(qkv_grad, gates_grad, gradient_input, qkv, gates, checkpoints, key_heads,
            key_dim, value_heads, query_scale, normalize_qk, chunk);
#else
        const bool fast = avx2::is_available();
        cpu::gated_delta_rule_gradient(qkv_grad, gates_grad, gradient_input, qkv, gates, checkpoints, key_heads,
            key_dim, value_heads, query_scale, normalize_qk, chunk, fast ? &avx2::kernels::delta_rule_token : nullptr,
            fast ? &avx2::kernels::delta_rule_token_gradient : nullptr);
#endif
    }

    void delta_rule_gates(
        tensor& gates,
        const tensor& raw,
        const tensor& decay,
        const tensor& bias)
    {
#ifdef DLIB_USE_CUDA
        cuda::delta_rule_gates(gates, raw, decay, bias);
#else
        cpu::delta_rule_gates(gates, raw, decay, bias);
#endif
    }

    void delta_rule_gates_gradient(
        tensor& raw_grad,
        tensor& decay_grad,
        tensor& bias_grad,
        const tensor& gradient_input,
        const tensor& raw,
        const tensor& decay,
        const tensor& bias)
    {
#ifdef DLIB_USE_CUDA
        cuda::delta_rule_gates_gradient(raw_grad, decay_grad, bias_grad, gradient_input, raw, decay, bias);
#else
        cpu::delta_rule_gates_gradient(raw_grad, decay_grad, bias_grad, gradient_input, raw, decay, bias);
#endif
    }

    void hyper_mix(
        tensor& out,
        const tensor& x,
        const tensor& weights,
        long streams)
    {
#ifdef DLIB_USE_CUDA
        cuda::hyper_mix(out, x, weights, streams);
#else
        cpu::hyper_mix(out, x, weights, streams);
#endif
    }

    void hyper_mix_gradient(
        tensor& x_grad,
        tensor& weights_grad,
        const tensor& gradient_input,
        const tensor& x,
        const tensor& weights,
        long streams)
    {
#ifdef DLIB_USE_CUDA
        cuda::hyper_mix_gradient(x_grad, weights_grad, gradient_input, x, weights, streams);
#else
        cpu::hyper_mix_gradient(x_grad, weights_grad, gradient_input, x, weights, streams);
#endif
    }

    void hyper_inject(
        tensor& out,
        const tensor& x,
        const tensor& y,
        const tensor& inject)
    {
#ifdef DLIB_USE_CUDA
        cuda::hyper_inject(out, x, y, inject);
#else
        cpu::hyper_inject(out, x, y, inject);
#endif
    }

    void hyper_inject_gradient(
        tensor& y_grad,
        tensor& inject_grad,
        const tensor& gradient_input,
        const tensor& y,
        const tensor& inject)
    {
#ifdef DLIB_USE_CUDA
        cuda::hyper_inject_gradient(y_grad, inject_grad, gradient_input, y, inject);
#else
        cpu::hyper_inject_gradient(y_grad, inject_grad, gradient_input, y, inject);
#endif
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
#ifdef DLIB_USE_CUDA
        cuda::gguf_matvec(dest, src, weights, type, rows, cols, row_bytes, quantized);
#else
        if (quantized && src.size() == static_cast<size_t>(cols) && gguf_blocks::integer_format(type))
        {
            cpu::gguf_matvec_quantized(dest, *quantized, weights, type, rows, cols, row_bytes);
            return;
        }
        DLIB_AVX2_TRY(gguf_matvec(dest, src, weights, type, rows, cols, row_bytes));
        cpu::gguf_matvec(dest, src, weights, type, rows, cols, row_bytes);
#endif
    }

    void gguf_quantize_rows (
        tensor& dest,
        const tensor& src,
        long cols
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::gguf_quantize_rows(dest, src, cols);
#else
        cpu::gguf_quantize_rows(dest, src, cols);
#endif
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
        DLIB_CASSERT(count >= 1 && count <= 3 && dests && weights && rows);
#ifdef DLIB_USE_CUDA
        cuda::gguf_matvec_group(dests, src, weights, count, type, rows, cols, row_bytes, biases, quantized);
#else
        for (int p = 0; p < count; ++p)
        {
            gguf_matvec(*dests[p], src, *weights[p], type, rows[p], cols, row_bytes, quantized);
            if (biases && biases[p]) add(1, *dests[p], 1, *biases[p]);
        }
#endif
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
        DLIB_CASSERT(work.size() == dest.size() && !is_same_object(dest, work));
#ifdef DLIB_USE_CUDA
        cuda::gguf_matvec_swiglu(dest, work, src, gate_weights, up_weights, type, rows, cols, row_bytes, quantized);
#else
        gguf_matvec(dest, src, gate_weights, type, rows, cols, row_bytes, quantized);
        gguf_matvec(work, src, up_weights, type, rows, cols, row_bytes, quantized);
        silu_multiply(dest, work);
#endif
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
#ifdef DLIB_USE_CUDA
        cuda::gguf_dequantize(dest, weights, type, first, count, cols, row_bytes);
#else
        cpu::gguf_dequantize(dest, weights, type, first, count, cols, row_bytes);
#endif
    }

    bool gguf_gemm_computes (
        gguf_precision precision
    )
    {
#ifdef DLIB_USE_CUDA
        return cuda::gguf_gemm_computes(precision);
#else
        return precision == gguf_precision::single;
#endif
    }

    void gguf_gemm (
        tensor& dest,
        const tensor& src,
        const tensor& weights,
        int type,
        long rows,
        long cols,
        size_t row_bytes,
        tensor& scratch,
        gguf_precision precision,
        tensor& saturated
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::gguf_gemm(dest, src, weights, type, rows, cols, row_bytes, scratch, precision, saturated);
#else
        DLIB_CASSERT(precision == gguf_precision::single);
        (void)scratch;
        (void)saturated;
        (void)precision;
        gguf_matvec(dest, src, weights, type, rows, cols, row_bytes);
#endif
    }

    void rms_norm_rows (
        tensor& dest,
        const tensor& src,
        const tensor& gamma,
        float eps
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::rms_norm_rows(dest, src, gamma, eps);
#else
        cpu::rms_norm_rows(dest, src, gamma, eps);
#endif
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
#ifdef DLIB_USE_CUDA
        cuda::add_rms_norm_rows(dest, x, addend, factor, gamma, eps);
#else
        cpu::add_rms_norm_rows(dest, x, addend, factor, gamma, eps);
#endif
    }

    void silu_multiply (
        tensor& gate,
        const tensor& up
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::silu_multiply(gate, up);
#else
        cpu::silu_multiply(gate, up);
#endif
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
#ifdef DLIB_USE_CUDA
        cuda::rope_rows(rows, angles, heads, head_dim, rope_dims, neox);
#else
        cpu::rope_rows(rows, angles, heads, head_dim, rope_dims, neox);
#endif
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
#ifdef DLIB_USE_CUDA
        cuda::rope_rows(first_rows, first_heads, second_rows, second_heads, angles, head_dim, rope_dims, neox);
#else
        cpu::rope_rows(first_rows, first_heads, second_rows, second_heads, angles, head_dim, rope_dims, neox);
#endif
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
#ifdef DLIB_USE_CUDA
        cuda::paged_kv_store(pages, layout, layer, keys, values, slots);
#else
        cpu::paged_kv_store(pages, layout, layer, keys, values, slots);
#endif
    }

    void paged_kv_gather (
        tensor& dest,
        const tensor& pages,
        const kv_page_layout& layout,
        const tensor& slots
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::paged_kv_gather(dest, pages, layout, slots);
#else
        cpu::paged_kv_gather(dest, pages, layout, slots);
#endif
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
#ifdef DLIB_USE_CUDA
        cuda::paged_attention(out, queries, q_heads, scale, pages, layout, layer, tokens, tables, span);
#else
        cpu::paged_attention(out, queries, q_heads, scale, pages, layout, layer, tokens, tables, span);
#endif
    }

    size_t paged_attention_rows_scratch (
        long n,
        long q_heads,
        const kv_page_layout& layout,
        long first_position,
        long run
    )
    {
        DLIB_CASSERT(n > 0 && q_heads > 0 && layout.valid() && first_position >= 0 && run > 0 && run <= n);
        const size_t span = static_cast<size_t>(first_position) + static_cast<size_t>(n);
        const size_t hd = static_cast<size_t>(layout.head_dim);
        return 2 * static_cast<size_t>(layout.heads) * span * hd
            + static_cast<size_t>(run) * (2 * static_cast<size_t>(q_heads) * hd + static_cast<size_t>(q_heads) * span);
    }

    void paged_attention_rows (
        tensor& out,
        const tensor& queries,
        long q_heads,
        float scale,
        const tensor& pages,
        const kv_page_layout& layout,
        long layer,
        const tensor& tables,
        long first_entry,
        long first_position,
        tensor& scratch
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::paged_attention_rows(out, queries, q_heads, scale, pages, layout, layer, tables, first_entry,
            first_position, scratch);
#else
        (void)scratch;
        cpu::paged_attention_rows(out, queries, q_heads, scale, pages, layout, layer, tables, first_entry,
            first_position);
#endif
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
#ifdef DLIB_USE_CUDA
        cuda::expert_routes(picks, weights, logits, bias, top_k, normalize, scale);
#else
        cpu::expert_routes(picks, weights, logits, bias, top_k, normalize, scale);
#endif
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
#ifdef DLIB_USE_CUDA
        cuda::gguf_matvec_picked(dest, src, weights, type, rows, cols, row_bytes, picks, per_row);
#else
        cpu::gguf_matvec_picked(dest, src, weights, type, rows, cols, row_bytes, picks, per_row);
#endif
    }

    void squared_relu (
        tensor& x
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::squared_relu(x);
#else
        cpu::squared_relu(x);
#endif
    }

    void mix_rows (
        tensor& dest,
        const tensor& src,
        const tensor& weights,
        long per_row
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::mix_rows(dest, src, weights, per_row);
#else
        cpu::mix_rows(dest, src, weights, per_row);
#endif
    }

    void expert_select(
        tensor& picks,
        tensor& weights,
        const tensor& scores,
        const tensor& bias,
        long top_k,
        bool normalize,
        float scale
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::expert_select(picks, weights, scores, bias, top_k, normalize, scale);
#else
        cpu::expert_select(picks, weights, scores, bias, top_k, normalize, scale);
#endif
    }

    void expert_select_gradient(
        tensor& scores_grad,
        const tensor& weights_grad,
        const tensor& scores,
        const tensor& picks,
        const tensor& balance,
        bool normalize,
        float scale
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::expert_select_gradient(scores_grad, weights_grad, scores, picks, balance, normalize, scale);
#else
        cpu::expert_select_gradient(scores_grad, weights_grad, scores, picks, balance, normalize, scale);
#endif
    }

    void gather_rows(
        tensor& dest,
        const tensor& src,
        const tensor& index
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::gather_rows(dest, src, index);
#else
        cpu::gather_rows(dest, src, index);
#endif
    }

    void scatter_add_rows(
        tensor& dest,
        const tensor& src,
        const tensor& index
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::scatter_add_rows(dest, src, index);
#else
        cpu::scatter_add_rows(dest, src, index);
#endif
    }

    void mix_rows_gradient(
        tensor& src_grad,
        tensor& weights_grad,
        const tensor& gradient_input,
        const tensor& src,
        const tensor& weights,
        long per_row
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::mix_rows_gradient(src_grad, weights_grad, gradient_input, src, weights, per_row);
#else
        cpu::mix_rows_gradient(src_grad, weights_grad, gradient_input, src, weights, per_row);
#endif
    }

    void squared_relu_gradient(
        tensor& grad,
        const tensor& dest,
        const tensor& gradient_input
    )
    {
#ifdef DLIB_USE_CUDA
        cuda::squared_relu_gradient(grad, dest, gradient_input);
#else
        cpu::squared_relu_gradient(grad, dest, gradient_input);
#endif
    }

// ----------------------------------------------------------------------------------------

}}

#endif // DLIB_TeNSOR_TOOLS_CPP_
