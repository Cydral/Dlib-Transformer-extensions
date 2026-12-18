// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef DLIB_DNN_AVX2_DLIB_CPP_
#define DLIB_DNN_AVX2_DLIB_CPP_

/*
    This file contains the functions of avx2_dlib.h.  It is compiled with the options of the
    rest of the library, checks the processor and the arguments, and hands the pointers of the
    tensors to the kernels of avx2_kernels.h, the only code compiled for AVX2.
*/

#include "avx2_dlib.h"
#include "avx2_kernels.h"
#include "gguf_blocks.h"
#include "../simd/cpu_features.h"
#include "../threads.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace dlib
{
    namespace avx2
    {

    // -----------------------------------------------------------------------------------

        bool is_available (
        )
        {
            /*
                The processor is asked first: no function of the kernels runs on another one.  POPCNT,
                BMI1, BMI2, LZCNT and MOVBE go with AVX2, as Visual Studio or clang-cl may emit them with
                /arch:AVX2.
            */
            const cpu_features& f = get_cpu_features();
            static const bool available = f.avx2 && f.fma && f.f16c && f.popcnt && f.bmi1 && f.bmi2 && f.lzcnt
                && f.movbe && kernels::compiled();
            return available;
        }

    // -----------------------------------------------------------------------------------

        bool tanh (
            tensor& dest,
            const tensor& src
        )
        {
            if (!is_available()) return false;
            const auto d = dest.host();
            const auto s = src.host();
            kernels::tanh(d, s, src.size());
            return true;
        }

        bool sigmoid (
            tensor& dest,
            const tensor& src
        )
        {
            if (!is_available()) return false;
            const auto d = dest.host();
            const auto s = src.host();
            kernels::sigmoid(d, s, src.size());
            return true;
        }

        bool silu (
            tensor& dest,
            const tensor& src
        )
        {
            if (!is_available()) return false;
            const auto d = dest.host();
            const auto s = src.host();
            kernels::silu(d, s, src.size());
            return true;
        }

        bool gelu (
            tensor& dest,
            const tensor& src
        )
        {
            if (!is_available()) return false;
            const auto d = dest.host();
            const auto s = src.host();
            kernels::gelu(d, s, src.size());
            return true;
        }

        bool mish (
            tensor& dest,
            const tensor& src
        )
        {
            if (!is_available()) return false;
            const auto d = dest.host();
            const auto s = src.host();
            kernels::mish(d, s, src.size());
            return true;
        }

        bool elu (
            tensor& dest,
            const tensor& src,
            const float alpha
        )
        {
            if (!is_available()) return false;
            const auto d = dest.host();
            const auto s = src.host();
            kernels::elu(d, s, src.size(), alpha);
            return true;
        }

    // -----------------------------------------------------------------------------------

        bool softmax (
            tensor& dest,
            const tensor& src,
            operation_mode mode
        )
        {
            if (!is_available()) return false;
            DLIB_CASSERT(have_same_dimensions(dest, src));
            DLIB_CASSERT(mode == operation_mode::CHANNEL_WISE || mode == operation_mode::PLANE_WISE,
                "Invalid softmax mode");
            if (src.size() == 0) return true;
            size_t rows, n;
            const bool planes = mode == operation_mode::PLANE_WISE;
            if (planes)
            {
                // One softmax per row of each plane.
                rows = static_cast<size_t>(src.num_samples()) * src.k() * src.nr();
                n = static_cast<size_t>(src.nc());
            }
            else if (src.nr() * src.nc() == 1)
            {
                rows = static_cast<size_t>(src.num_samples());
                n = static_cast<size_t>(src.k());
            }
            else
                return false;
            const auto d = dest.host();
            const auto s = src.host();
            kernels::softmax_rows(d, s, rows, n, planes);
            return true;
        }

        bool softmax_all (
            tensor& dest,
            const tensor& src
        )
        {
            if (!is_available()) return false;
            DLIB_CASSERT(have_same_dimensions(dest, src));
            if (src.size() == 0) return true;
            const auto d = dest.host();
            const auto s = src.host();
            kernels::softmax_rows(d, s, static_cast<size_t>(src.num_samples()), src.size() / src.num_samples(), false);
            return true;
        }

    // -----------------------------------------------------------------------------------

        bool cross_entropy_rows (
            const tensor& logits,
            tensor& grad,
            const std::vector<long>& rows,
            const std::vector<unsigned long>& targets,
            double label_smoothing,
            double z_loss_weight,
            double& loss
        )
        {
            if (!is_available()) return false;
            DLIB_CASSERT(logits.size() > 0);
            const long width = logits.nc();
            const long count = static_cast<long>(logits.size() / static_cast<size_t>(width));
            DLIB_CASSERT(logits.k() == 1 && have_same_dimensions(grad, logits));
            DLIB_CASSERT(rows.size() == targets.size());
            for (size_t i = 0; i < rows.size(); ++i)
                DLIB_CASSERT(0 <= rows[i] && rows[i] < count && targets[i] < static_cast<unsigned long>(width),
                    "row " << rows[i] << " of " << count << ", target " << targets[i] << " of " << width);
            loss = 0;
            if (rows.empty())
                return true;
            // The weights of compute_loss_cross_entropy_per_token, the mean over the positions folded into each row.
            // A vocabulary of one class has no other class to smooth towards: its target keeps the whole mass.
            const float smooth_target =
                label_smoothing > 0 && width > 1 ? 1.0f - static_cast<float>(label_smoothing) : 1.0f;
            const float smooth_other = label_smoothing > 0 && width > 1 ?
                static_cast<float>(label_smoothing / (width - 1)) : 0.0f;
            const float zw = static_cast<float>(z_loss_weight);
            const float inv_valid = 1.0f / static_cast<float>(rows.size());
            const float floor = std::log(1e-10f);
            const float* z = logits.host();
            float* g = grad.host();
            std::vector<double> parts(rows.size());
            parallel_for(0, static_cast<long>(rows.size()), [&](long i)
            {
                const size_t base = static_cast<size_t>(rows[i]) * static_cast<size_t>(width);
                const float* x = z + base;
                const unsigned long target = targets[i];
                const float lse = kernels::log_sum_exp(x, static_cast<size_t>(width));
                const float z_grad_scale = zw > 0 ? 2.0f * zw * lse : 0.0f;
                kernels::set_scaled_exp(g + base, x, static_cast<size_t>(width), lse, inv_valid * (1 + z_grad_scale),
                    -inv_valid * smooth_other);
                g[base + target] += inv_valid * (smooth_other - smooth_target);
                // The log of each probability, x - lse, floored at log(1e-10) as the host floors the probability.
                const double at_target = std::max(x[target] - lse, floor);
                double part = -smooth_target * at_target;
                if (smooth_other > 0)
                    part -= smooth_other *
                        (kernels::floored_sum(x, static_cast<size_t>(width), lse, floor) - at_target);
                if (zw > 0)
                    part += static_cast<double>(zw) * lse * lse;
                parts[i] = part;
            });
            for (double part : parts)
                loss += part;
            loss *= inv_valid;
            return true;
        }

        bool log_softmax_rows (
            std::vector<float>& lse,
            std::vector<float>& target_log_probs,
            const tensor& logits,
            const std::vector<long>& rows,
            const std::vector<unsigned long>& targets
        )
        {
            if (!is_available()) return false;
            DLIB_CASSERT(logits.size() > 0);
            const long width = logits.nc();
            const long count = static_cast<long>(logits.size() / static_cast<size_t>(width));
            DLIB_CASSERT(rows.size() == targets.size());
            for (size_t i = 0; i < rows.size(); ++i)
                DLIB_CASSERT(0 <= rows[i] && rows[i] < count && targets[i] < static_cast<unsigned long>(width),
                    "row " << rows[i] << " of " << count << ", target " << targets[i] << " of " << width);
            lse.assign(rows.size(), 0.0f);
            target_log_probs.assign(rows.size(), 0.0f);
            const float* z = logits.host();
            parallel_for(0, static_cast<long>(rows.size()), [&](long i)
            {
                const float* x = z + static_cast<size_t>(rows[i]) * static_cast<size_t>(width);
                const float l = kernels::log_sum_exp(x, static_cast<size_t>(width));
                lse[i] = l;
                target_log_probs[i] = static_cast<float>(static_cast<double>(x[targets[i]]) - l);
            });
            return true;
        }

        bool add_softmax_rows_gradient (
            tensor& grad,
            const tensor& logits,
            const std::vector<long>& rows,
            const std::vector<unsigned long>& targets,
            const std::vector<float>& lse,
            const std::vector<float>& coefficients
        )
        {
            if (!is_available()) return false;
            DLIB_CASSERT(logits.size() > 0);
            const long width = logits.nc();
            const long count = static_cast<long>(logits.size() / static_cast<size_t>(width));
            DLIB_CASSERT(have_same_dimensions(grad, logits));
            DLIB_CASSERT(rows.size() == targets.size() && rows.size() == lse.size() &&
                rows.size() == coefficients.size());
            for (size_t i = 0; i < rows.size(); ++i)
                DLIB_CASSERT(0 <= rows[i] && rows[i] < count && targets[i] < static_cast<unsigned long>(width),
                    "row " << rows[i] << " of " << count << ", target " << targets[i] << " of " << width);
            if (rows.empty())
                return true;
            const float* z = logits.host();
            float* g = grad.host();
            parallel_for(0, static_cast<long>(rows.size()), [&](long i)
            {
                const float f = coefficients[i];
                if (f == 0)
                    return;
                const size_t base = static_cast<size_t>(rows[i]) * static_cast<size_t>(width);
                kernels::add_scaled_exp(g + base, z + base, static_cast<size_t>(width), lse[i], f);
                g[base + targets[i]] -= f;
            });
            return true;
        }

    // -----------------------------------------------------------------------------------

        bool gguf_matvec (
            tensor& dest,
            const tensor& src,
            const tensor& weights,
            int type,
            long rows,
            long cols,
            size_t row_bytes
        )
        {
            if (!is_available()) return false;
            DLIB_CASSERT(gguf_blocks::known_format(type) && rows > 0 && cols > 0);
            DLIB_CASSERT(static_cast<long long>(rows) <= std::numeric_limits<int>::max()
                && static_cast<long long>(cols) <= std::numeric_limits<int>::max());
            DLIB_CASSERT(row_bytes != 0 && row_bytes == gguf_blocks::row_bytes(type, cols));
            DLIB_CASSERT(!is_same_object(dest, src) && !is_same_object(dest, weights));
            DLIB_CASSERT(src.size() % static_cast<size_t>(cols) == 0);
            const long n = static_cast<long>(src.size() / static_cast<size_t>(cols));
            DLIB_CASSERT(dest.size() == static_cast<size_t>(n) * static_cast<size_t>(rows));
            DLIB_CASSERT(weights.size() * sizeof(float) >= static_cast<size_t>(rows) * row_bytes);
            if (n == 0) return true;
            const uint8_t* w = reinterpret_cast<const uint8_t*>(weights.host());
            const float* x = src.host();
            float* y = dest.host_write_only();
            /*
                The rows are independent of one another.  A product of about a million
                multiplications takes a thread less time than the others take to start: it
                runs on the calling thread.
            */
            const long long multiplications = static_cast<long long>(rows) * cols * n;
            if (multiplications < 1048576 || rows < 2)
                kernels::gguf_matvec_rows(y, x, w, type, rows, cols, row_bytes, n, 0, rows);
            else
                parallel_for_blocked(0, rows, [&](long first, long last)
                {
                    kernels::gguf_matvec_rows(y, x, w, type, rows, cols, row_bytes, n, first, last);
                });
            return true;
        }

    // -----------------------------------------------------------------------------------

        namespace
        {
            // The work buffer of the kernels for the calling thread, aligned on 64 bytes, kept for its next products.
            float* gemm_work (
            )
            {
                thread_local std::vector<float> buffer;
                const size_t needed = static_cast<size_t>(kernels::gemm_work_floats()) + 16;
                if (buffer.size() < needed) buffer.resize(needed);
                const uintptr_t at = reinterpret_cast<uintptr_t>(buffer.data());
                return reinterpret_cast<float*>((at + 63) & ~static_cast<uintptr_t>(63));
            }

            // The shape of the products of the planes: A(i,p) == a[i*a_row + p*a_col], B(p,j) == b[p*b_row + j*b_col].
            struct gemm_shape
            {
                long m = 0, n = 0, k = 0;
                long a_row = 0, a_col = 0, b_row = 0, b_col = 0;
            };

            /*
                How a plane of a product splits among the threads of dlib.  A plane of about two million
                multiplications takes a thread less time than the others take to start: it stays whole.
                A larger one gives each of its threads, its share of the pool when several planes run
                together, one range of its rows, a multiple of the 6 rows of the kernel and 48 rows at
                least, or of its columns, a multiple of 16 and 64 at least, when it has more columns than
                rows: each range packs the whole of the other operand once, so that planes that fill the
                pool stay whole.
            */
            struct gemm_split
            {
                bool rows = true;
                long size = 0;     // rows or columns of a range
                long count = 1;    // ranges of a plane
            };

            gemm_split split_of (
                const gemm_shape& g,
                long together
            )
            {
                gemm_split sp;
                sp.size = g.m;
                const double size = static_cast<double>(g.m) * static_cast<double>(g.n) * static_cast<double>(g.k);
                if (size < 2097152.0)
                    return sp;
                const long pool = std::max(1L, static_cast<long>(default_thread_pool().num_threads_in_pool()));
                // The threads of the plane: the planes that run together share the pool, a plane taking no
                // more than its whole share, so that the ranges of all fill the threads in one round.
                const long threads = std::max(1L, pool / together);
                if (threads == 1)
                    return sp;
                /*
                    The size of the range of a thread, rounded up to a multiple of unit and at least least,
                    the whole plane at most: the sums are taken in long long, which holds them whatever a
                    long holds.
                */
                const auto range = [threads](long total, long unit, long least)
                {
                    const long long share = (static_cast<long long>(total) + threads - 1) / threads;
                    const long long rounded = std::max<long long>(least, (share + unit - 1) / unit * unit);
                    return static_cast<long>(std::min<long long>(rounded, total));
                };
                sp.rows = g.m >= g.n;
                sp.size = sp.rows ? range(g.m, 6, 48) : range(g.n, 16, 64);
                const long total = sp.rows ? g.m : g.n;
                sp.count = static_cast<long>((static_cast<long long>(total) + sp.size - 1) / sp.size);
                return sp;
            }

            // The range r of a plane, its operands and dest at a, b and c.
            void multiply_range (
                const gemm_shape& g,
                const gemm_split& sp,
                long r,
                float alpha,
                const float* a,
                const float* b,
                float beta,
                float* c
            )
            {
                const long first = r * sp.size;
                if (sp.rows)
                    kernels::gemm(std::min(sp.size, g.m - first), g.n, g.k, alpha,
                        a + static_cast<long long>(first) * g.a_row, g.a_row, g.a_col, b, g.b_row, g.b_col, beta,
                        c + static_cast<long long>(first) * g.n, g.n, gemm_work());
                else
                    kernels::gemm(g.m, std::min(sp.size, g.n - first), g.k, alpha, a, g.a_row, g.a_col,
                        b + static_cast<long long>(first) * g.b_col, g.b_row, g.b_col, beta, c + first, g.n,
                        gemm_work());
            }
        }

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
        )
        {
            if (!is_available() || planes < 1 || lhs_rows < 0 || lhs_cols < 0 || rhs_rows < 0 || rhs_cols < 0)
                return false;
            gemm_shape g;
            g.m = trans_lhs ? lhs_cols : lhs_rows;
            g.k = trans_lhs ? lhs_rows : lhs_cols;
            g.n = trans_rhs ? rhs_rows : rhs_cols;
            if ((trans_rhs ? rhs_cols : rhs_rows) != g.k || dest_rows != g.m || dest_cols != g.n)
                return false;
            // A plane stored by rows read as it is, or as its transpose.
            g.a_row = trans_lhs ? 1 : lhs_cols;
            g.a_col = trans_lhs ? lhs_cols : 1;
            g.b_row = trans_rhs ? 1 : rhs_cols;
            g.b_col = trans_rhs ? rhs_cols : 1;
            if (g.m == 0 || g.n == 0)
                return true;
            // Planes of dest that overlap one another would be written by several threads at once.
            if (dest_step != 0 && dest_step < static_cast<size_t>(dest_rows) * static_cast<size_t>(dest_cols))
                return false;
            // The values each operand spans, as addresses: a dest that overlaps an operand is left to cpu_dlib.h.
            const auto span = [planes](const float* p, size_t step, long rows, long cols)
            {
                const uintptr_t first = reinterpret_cast<uintptr_t>(p);
                const size_t values = static_cast<size_t>(planes - 1) * step + static_cast<size_t>(rows) * cols;
                return std::make_pair(first, first + values * sizeof(float));
            };
            const auto d = span(dest, dest_step, dest_rows, dest_cols);
            const auto l = span(lhs, lhs_step, lhs_rows, lhs_cols);
            const auto r = span(rhs, rhs_step, rhs_rows, rhs_cols);
            if ((l.first < d.second && d.first < l.second && l.first != l.second) ||
                (r.first < d.second && d.first < r.second && r.first != r.second))
                return false;
            const gemm_split sp = split_of(g, dest_step == 0 ? 1 : planes);
            const auto part = [&](long t, long r)
            {
                multiply_range(g, sp, r, alpha, lhs + static_cast<size_t>(t) * lhs_step,
                    rhs + static_cast<size_t>(t) * rhs_step, beta, dest + static_cast<size_t>(t) * dest_step);
            };
            /*
                The ranges of the planes of their own in dest share the threads all together, each plane
                split for its share of the pool; the planes of a dest they all share, whose order matters,
                take the threads one after the other, their ranges together.  A product of about two million
                multiplications in all runs on the calling thread.
            */
            const double size = static_cast<double>(g.m) * static_cast<double>(g.n) * static_cast<double>(g.k);
            if (dest_step == 0 && planes > 1)
            {
                for (long t = 0; t < planes; ++t)
                {
                    if (sp.count == 1)
                        part(t, 0);
                    else
                        parallel_for(0, sp.count, [&](long r) { part(t, r); });
                }
                return true;
            }
            // A plane splits only when the threads are twice the planes or more: the tasks stay few.
            const long tasks = planes * sp.count;
            if (tasks == 1 || size * planes < 2097152.0)
            {
                for (long i = 0; i < tasks; ++i)
                    part(i / sp.count, i % sp.count);
            }
            else
            {
                parallel_for(0, tasks, [&](long i) { part(i / sp.count, i % sp.count); });
            }
            return true;
        }

    // -----------------------------------------------------------------------------------

    }
}

#ifdef NO_MAKEFILE
#include "avx2_kernels.cpp"
#endif

#endif // DLIB_DNN_AVX2_DLIB_CPP_
